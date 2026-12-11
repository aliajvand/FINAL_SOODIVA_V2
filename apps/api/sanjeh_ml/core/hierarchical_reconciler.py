"""Fast Matrix-Based Hierarchical Reconciliation: MinT-Shrinkage (Ledoit-Wolf / Diagonal) & Middle-Out."""
from __future__ import annotations

import time
from typing import Any, Literal, Sequence

import numpy as np
import polars as pl
from sklearn.covariance import LedoitWolf


def build_summing_matrix(
    hierarchy_df: pl.DataFrame,
    level_cols: Sequence[str],
    total_name: str = "NATIONAL",
) -> tuple[np.ndarray, list[str], dict[int, list[int]]]:
    """Construct binary summing matrix S and parent->children index map for National->...->Bottom hierarchy."""
    if len(level_cols) == 0:
        raise ValueError("level_cols must contain at least one hierarchy level column.")
    for c in level_cols:
        if c not in hierarchy_df.columns:
            raise KeyError(f"Missing hierarchy column: {c}")

    unique_rows = (
        hierarchy_df.select([pl.col(c).cast(pl.Utf8).alias(c) for c in level_cols])
        .unique()
        .sort(list(level_cols))
    )
    n_b = unique_rows.height
    if n_b == 0:
        raise ValueError("Hierarchy table contains zero rows.")

    rows_dicts = unique_rows.to_dicts()
    node_names: list[str] = [total_name]
    node_bottom_sets: list[list[int]] = [list(range(n_b))]
    parent_children_map: dict[int, list[int]] = {}

    # Track node index at each prefix depth so immediate parent->child links are exact
    depth_nodes: list[dict[tuple[str, ...], int]] = [{(): 0}]

    for depth in range(1, len(level_cols)):
        prefix_cols = list(level_cols[:depth])
        key_to_bottoms: dict[tuple[str, ...], list[int]] = {}
        for b_idx, row in enumerate(rows_dicts):
            key = tuple(str(row[c]) for c in prefix_cols)
            key_to_bottoms.setdefault(key, []).append(b_idx)

        curr_map: dict[tuple[str, ...], int] = {}
        for key in sorted(key_to_bottoms.keys()):
            node_idx = len(node_names)
            node_names.append(f"{prefix_cols[-1]}:{'|'.join(key)}")
            node_bottom_sets.append(key_to_bottoms[key])
            curr_map[key] = node_idx
            parent_key = key[:-1]
            parent_idx = depth_nodes[depth - 1][parent_key]
            parent_children_map.setdefault(parent_idx, []).append(node_idx)
        depth_nodes.append(curr_map)

    # Bottom nodes
    bottom_start = len(node_names)
    for b_idx, row in enumerate(rows_dicts):
        full_key = tuple(str(row[c]) for c in level_cols)
        node_idx = bottom_start + b_idx
        node_names.append(f"{level_cols[-1]}:{'|'.join(full_key)}")
        node_bottom_sets.append([b_idx])
        parent_key = full_key[:-1]
        parent_idx = depth_nodes[-1][parent_key]
        parent_children_map.setdefault(parent_idx, []).append(node_idx)

    n_nodes = len(node_names)
    S = np.zeros((n_nodes, n_b), dtype=np.float64)
    for node_idx, b_list in enumerate(node_bottom_sets):
        S[node_idx, b_list] = 1.0

    return S, node_names, parent_children_map


def mint_shrink_reconcile(
    base_forecasts: np.ndarray,
    residuals_hist: np.ndarray,
    S: np.ndarray,
    *,
    shrinkage_mode: Literal["ledoit_wolf", "diagonal", "ols"] = "ledoit_wolf",
    non_negative: bool = True,
    ridge_eps: float = 1e-6,
) -> dict[str, Any]:
    """Apply MinT-Shrinkage GLS reconciliation: y_tilde_b = (S^T W^-1 S)^-1 S^T W^-1 y_hat."""
    t0 = time.perf_counter()
    S_mat = np.asarray(S, dtype=np.float64)
    n_nodes, n_bottom = S_mat.shape

    bf = np.asarray(base_forecasts, dtype=np.float64)
    if bf.ndim == 1:
        bf = bf[None, :]
    if bf.shape[1] == n_bottom:
        y_hat_hier = bf @ S_mat.T
    elif bf.shape[1] == n_nodes:
        y_hat_hier = bf
    else:
        raise ValueError(f"base_forecasts width {bf.shape[1]} matches neither n_bottom={n_bottom} nor n_nodes={n_nodes}")

    res = np.asarray(residuals_hist, dtype=np.float64)
    if res.ndim == 1:
        res = res[None, :]
    if res.shape[1] == n_bottom:
        R_h = res @ S_mat.T
    elif res.shape[1] == n_nodes:
        R_h = res
    else:
        raise ValueError(f"residuals_hist width {res.shape[1]} matches neither n_bottom={n_bottom} nor n_nodes={n_nodes}")

    if shrinkage_mode == "ols" or R_h.shape[0] < 3:
        W_h = np.eye(n_nodes, dtype=np.float64)
        used_mode = "ols"
    elif shrinkage_mode == "diagonal" or n_nodes > 500:
        diag_var = np.mean(R_h**2, axis=0) if R_h.shape[0] > 0 else np.ones(n_nodes)
        diag_var = np.maximum(diag_var, float(ridge_eps))
        W_h = np.diag(diag_var)
        used_mode = "diagonal"
    else:
        lw = LedoitWolf(assume_centered=True).fit(R_h)
        mean_diag = max(1e-6, float(np.mean(np.diag(lw.covariance_))))
        W_h = lw.covariance_ + np.eye(n_nodes, dtype=np.float64) * (float(ridge_eps) * mean_diag)
        used_mode = "ledoit_wolf"

    # Fast solve via W_h \ S instead of explicit matrix inversion when possible
    if used_mode == "diagonal":
        inv_diag = 1.0 / np.diag(W_h)
        W_inv_S = S_mat * inv_diag[:, None]
        St_W_inv = W_inv_S.T
    else:
        try:
            W_inv_S = np.linalg.solve(W_h, S_mat)
        except np.linalg.LinAlgError:
            W_inv_S = np.linalg.pinv(W_h) @ S_mat
        St_W_inv = W_inv_S.T

    A = St_W_inv @ S_mat
    try:
        G = np.linalg.solve(A, St_W_inv)
    except np.linalg.LinAlgError:
        G = np.linalg.pinv(A) @ St_W_inv

    reconciled_bottom = y_hat_hier @ G.T
    if non_negative:
        reconciled_bottom = np.maximum(0.0, reconciled_bottom)
    reconciled_hier = reconciled_bottom @ S_mat.T

    coherence_err = float(np.max(np.abs(reconciled_hier - (reconciled_bottom @ S_mat.T)))) if reconciled_hier.size else 0.0
    return {
        "reconciled_bottom": reconciled_bottom,
        "reconciled_hier": reconciled_hier,
        "G": G,
        "max_coherence_error": coherence_err,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "method": f"mint_{used_mode}",
    }


def middle_out_reconcile(
    middle_forecasts: np.ndarray,
    bottom_hist_actuals: np.ndarray,
    S: np.ndarray,
    middle_to_bottom_map: dict[int, list[int]],
    *,
    non_negative: bool = True,
) -> dict[str, Any]:
    """Middle-Out reconciliation using strictly historical (t <= t_0) bottom-level proportions."""
    t0 = time.perf_counter()
    S_mat = np.asarray(S, dtype=np.float64)
    n_nodes, n_bottom = S_mat.shape
    mid_f = np.asarray(middle_forecasts, dtype=np.float64)
    if mid_f.ndim == 1:
        mid_f = mid_f[None, :]
    n_h = mid_f.shape[0]

    hist = np.asarray(bottom_hist_actuals, dtype=np.float64)
    if hist.ndim == 1:
        hist_totals = np.maximum(0.0, hist)
    else:
        hist_totals = np.maximum(0.0, np.sum(hist, axis=0))

    if hist_totals.shape[0] != n_bottom:
        raise ValueError(f"bottom_hist_actuals length {hist_totals.shape[0]} != n_bottom={n_bottom}")

    proportions = np.zeros(n_bottom, dtype=np.float64)
    reconciled_bottom = np.zeros((n_h, n_bottom), dtype=np.float64)

    for m_col_idx, (mid_node_idx, child_bottoms) in enumerate(sorted(middle_to_bottom_map.items())):
        if not child_bottoms:
            continue
        sub_hist = hist_totals[child_bottoms]
        denom = float(np.sum(sub_hist))
        if denom > 1e-9:
            p_vec = sub_hist / denom
        else:
            p_vec = np.full(len(child_bottoms), 1.0 / len(child_bottoms), dtype=np.float64)
        proportions[child_bottoms] = p_vec
        src_col = mid_f[:, mid_node_idx] if mid_f.shape[1] == n_nodes else mid_f[:, m_col_idx]
        reconciled_bottom[:, child_bottoms] = np.outer(src_col, p_vec)

    if non_negative:
        reconciled_bottom = np.maximum(0.0, reconciled_bottom)
    reconciled_hier = reconciled_bottom @ S_mat.T
    coherence_err = float(np.max(np.abs(reconciled_hier - (reconciled_bottom @ S_mat.T)))) if reconciled_hier.size else 0.0
    return {
        "reconciled_bottom": reconciled_bottom,
        "reconciled_hier": reconciled_hier,
        "proportions": proportions,
        "max_coherence_error": coherence_err,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "method": "middle_out",
    }


def verify_hierarchy_coherence(
    reconciled_hier: np.ndarray,
    S: np.ndarray,
    parent_children_map: dict[int, list[int]] | None = None,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify exact additive coherence (|sum(children) - parent| < tol) across all hierarchy levels."""
    hier = np.asarray(reconciled_hier, dtype=np.float64)
    S_mat = np.asarray(S, dtype=np.float64)
    n_nodes, n_bottom = S_mat.shape

    bottom_slice = hier[:, n_nodes - n_bottom :]
    implied_hier = bottom_slice @ S_mat.T
    max_err = float(np.max(np.abs(hier - implied_hier))) if hier.size else 0.0

    if parent_children_map:
        for parent_idx, child_idxs in parent_children_map.items():
            if child_idxs:
                diff = np.abs(hier[:, parent_idx] - np.sum(hier[:, child_idxs], axis=1))
                max_err = max(max_err, float(np.max(diff)))

    return {
        "coherent": bool(max_err < float(tol)),
        "max_abs_error": float(max_err),
        "tolerance": float(tol),
        "nodes_checked": int(n_nodes),
    }
