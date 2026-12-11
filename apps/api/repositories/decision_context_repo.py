"""Decision Context Graph Repository: Organizational Memory CRUD & 30/60-Day Realized Financial Feedback."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apps.api.core.config import get_settings

DEFAULT_ORG_ID = "00000000-0000-4000-8000-000000000001"


class DecisionContextRepository:
    """Tenant-isolated CRUD + 30/60-day realized financial feedback tracking for CFO/Sales decisions."""

    def __init__(self, store_path: Path | None = None) -> None:
        self.store_path = store_path or (get_settings().artifacts_dir / "decision_context_store.json")
        self._rows: list[dict[str, Any]] = []
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if self.store_path.exists():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    self._rows = data
                    return
            except Exception:
                pass
        self._rows = [
            {
                "decision_id": "DEC-1403-801",
                "org_id": DEFAULT_ORG_ID,
                "actor_user_id": "00000000-0000-4000-8000-000000000010",
                "actor_role": "cfo",
                "actor_label_fa": "مدیر مالی (CFO)",
                "source_module": "M8",
                "entity_type": "SKU",
                "entity_id": "SKU-4021",
                "entity_name_fa": "روغن سرخ‌کردنی آفتاب ۱.۸ لیتری",
                "scenario_id": None,
                "model_recommended_json": {"price_change_pct": 12.0, "min_margin_pct": 20.0},
                "human_decision_json": {"price_change_pct": 12.0, "locked": True},
                "model_recommended_fa": "رشد قیمت +12.0% با حفظ کف سود ۲۰٪",
                "human_decision_fa": "تایید کامل پیشنهاد M8 و قفل قیمت در سطح بهینه",
                "decision_action": "APPROVED",
                "why_tags": ["بهای جایگزینی ارز", "حفظ کف سود نقدی"],
                "rationale_fa": "با توجه به ثبات تقاضا در خوشه C0 و حاشیه بالای کالای لنگر، پیشنهاد M8 بدون تعدیل تایید شد.",
                "expected_margin_delta": 142_500_000.0,
                "expected_margin_delta_m": 142.5,
                "actual_margin_30d": 148_200_000.0,
                "actual_margin_30d_m": 148.2,
                "actual_margin_60d": 156_900_000.0,
                "actual_margin_60d_m": 156.9,
                "outcome_status": "EVALUATED_60D",
                "created_jalali": "1403/09/12",
                "created_at": "2024-12-02T09:00:00+00:00",
                "evaluated_at": "2025-01-31T09:00:00+00:00",
            },
            {
                "decision_id": "DEC-1403-802",
                "org_id": DEFAULT_ORG_ID,
                "actor_user_id": "00000000-0000-4000-8000-000000000011",
                "actor_role": "sales_manager",
                "actor_label_fa": "مدیر فروش مویرگی",
                "source_module": "M8",
                "entity_type": "SKU",
                "entity_id": "SKU-4022",
                "entity_name_fa": "روغن پخت‌وپز ذرت ۹۰۰ گرمی",
                "scenario_id": None,
                "model_recommended_json": {"bundle_discount_pct": 8.0},
                "human_decision_json": {"bundle_discount_pct": 5.0, "check_days": 45},
                "model_recommended_fa": "تخفیف باندل ۸٪ برای رفع رسوب",
                "human_decision_fa": "تعدیل دستی تخفیف از ۸٪ به ۵٪ همراه با چک ۴۵روزه",
                "decision_action": "MODIFIED",
                "why_tags": ["حساسیت مغازه‌دار", "محدودیت نقدینگی چک"],
                "rationale_fa": "در منطقه اصفهان رقابت قیمتی شدید بود؛ تخفیف با سررسید چک کوتاه‌تر جبران شد.",
                "expected_margin_delta": 84_000_000.0,
                "expected_margin_delta_m": 84.0,
                "actual_margin_30d": 79_400_000.0,
                "actual_margin_30d_m": 79.4,
                "actual_margin_60d": None,
                "actual_margin_60d_m": None,
                "outcome_status": "EVALUATED_30D",
                "created_jalali": "1403/10/03",
                "created_at": "2024-12-23T10:15:00+00:00",
                "evaluated_at": "2025-01-22T10:15:00+00:00",
            },
            {
                "decision_id": "DEC-1403-803",
                "org_id": DEFAULT_ORG_ID,
                "actor_user_id": "00000000-0000-4000-8000-000000000012",
                "actor_role": "category_manager",
                "actor_label_fa": "مدیر دسته‌کالا",
                "source_module": "M4",
                "entity_type": "NODE",
                "entity_id": "SHP-1872",
                "entity_name_fa": "هایپرپخش خراسان #972",
                "scenario_id": None,
                "model_recommended_json": {"offer": "cash_discount_5pct"},
                "human_decision_json": {"offer": "dairy_bundle"},
                "model_recommended_fa": "سرکشی فوری ویزیتور + آفر بازگشت M4",
                "human_decision_fa": "رد آفر تخفیف نقدی؛ جایگزینی با باندل لبنیات",
                "decision_action": "REJECTED",
                "why_tags": ["فشار رقابتی", "گارد ضدتخفیف هرز"],
                "rationale_fa": "علت وقفه خرید، تغییر چیدمان انبار مشتری بود و نیاز به تخفیف نقدی نداشت.",
                "expected_margin_delta": 31_200_000.0,
                "expected_margin_delta_m": 31.2,
                "actual_margin_30d": None,
                "actual_margin_30d_m": None,
                "actual_margin_60d": None,
                "actual_margin_60d_m": None,
                "outcome_status": "PENDING_30D",
                "created_jalali": "1403/10/18",
                "created_at": "2025-01-07T11:30:00+00:00",
                "evaluated_at": None,
            },
        ]
        self._persist()

    def _persist(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(json.dumps(self._rows, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _role_label_fa(role: str) -> str:
        return {
            "cfo": "مدیر مالی (CFO)",
            "sales_manager": "مدیر فروش مویرگی",
            "category_manager": "مدیر دسته‌کالا",
            "visitor": "ویزیتور میدانی",
            "admin": "مدیر سیستم",
        }.get(role, role)

    def create_decision(self, payload: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        exp_delta = float(payload.get("expected_margin_delta", 0.0))
        record = {
            "decision_id": payload.get("decision_id") or f"DEC-{uuid.uuid4().hex[:8].upper()}",
            "org_id": str(payload.get("org_id", DEFAULT_ORG_ID)),
            "actor_user_id": str(payload.get("actor_user_id", "00000000-0000-4000-8000-000000000010")),
            "actor_role": str(payload.get("actor_role", "cfo")),
            "actor_label_fa": self._role_label_fa(str(payload.get("actor_role", "cfo"))),
            "source_module": str(payload.get("source_module", "M8")),
            "entity_type": str(payload.get("entity_type", "SKU")),
            "entity_id": str(payload["entity_id"]),
            "entity_name_fa": str(payload.get("entity_name_fa") or payload["entity_id"]),
            "scenario_id": payload.get("scenario_id"),
            "model_recommended_json": payload.get("model_recommended_json", {}),
            "human_decision_json": payload.get("human_decision_json", {}),
            "model_recommended_fa": str(payload.get("model_recommended_fa", "")),
            "human_decision_fa": str(payload.get("human_decision_fa", "")),
            "decision_action": str(payload["decision_action"]),
            "why_tags": list(payload.get("why_tags", [])),
            "rationale_fa": str(payload["rationale_fa"]),
            "expected_margin_delta": exp_delta,
            "expected_margin_delta_m": round(exp_delta / 1e6, 2),
            "actual_margin_30d": None,
            "actual_margin_30d_m": None,
            "actual_margin_60d": None,
            "actual_margin_60d_m": None,
            "outcome_status": "PENDING_30D",
            "created_jalali": str(payload.get("created_jalali", "1403/11/12")),
            "created_at": now,
            "evaluated_at": None,
        }
        self._rows.insert(0, record)
        self._persist()
        return dict(record)

    def list_decisions(
        self,
        org_id: str = DEFAULT_ORG_ID,
        source_module: str | None = None,
        decision_action: str | None = None,
    ) -> list[dict[str, Any]]:
        res = [r for r in self._rows if r["org_id"] == org_id]
        if source_module:
            res = [r for r in res if r["source_module"] == source_module]
        if decision_action:
            res = [r for r in res if r["decision_action"] == decision_action]
        return [dict(r) for r in res]

    def get_decision(self, decision_id: str, org_id: str = DEFAULT_ORG_ID) -> dict[str, Any] | None:
        row = next((r for r in self._rows if r["decision_id"] == decision_id and r["org_id"] == org_id), None)
        return dict(row) if row is not None else None

    def update_decision(self, decision_id: str, org_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        idx = next((i for i, r in enumerate(self._rows) if r["decision_id"] == decision_id), None)
        if idx is None:
            raise KeyError(f"Decision not found: {decision_id}")
        if self._rows[idx]["org_id"] != org_id:
            raise PermissionError("Cross-tenant access denied")

        row = dict(self._rows[idx])
        for field in ("why_tags", "rationale_fa", "human_decision_json", "human_decision_fa", "decision_action"):
            if field in updates and updates[field] is not None:
                row[field] = updates[field]
        self._rows[idx] = row
        self._persist()
        return dict(row)

    def record_realized_outcome(
        self,
        decision_id: str,
        org_id: str,
        actual_margin_30d: float | None = None,
        actual_margin_60d: float | None = None,
    ) -> dict[str, Any]:
        """Record 30-day or 60-day realized financial margin feedback and compute realized delta."""
        idx = next((i for i, r in enumerate(self._rows) if r["decision_id"] == decision_id), None)
        if idx is None:
            raise KeyError(f"Decision not found: {decision_id}")
        if self._rows[idx]["org_id"] != org_id:
            raise PermissionError("Cross-tenant outcome update denied")

        row = dict(self._rows[idx])
        if actual_margin_30d is not None:
            row["actual_margin_30d"] = float(actual_margin_30d)
            row["actual_margin_30d_m"] = round(float(actual_margin_30d) / 1e6, 2)
            if row["outcome_status"] == "PENDING_30D":
                row["outcome_status"] = "EVALUATED_30D"
        if actual_margin_60d is not None:
            row["actual_margin_60d"] = float(actual_margin_60d)
            row["actual_margin_60d_m"] = round(float(actual_margin_60d) / 1e6, 2)
            row["outcome_status"] = "EVALUATED_60D"

        row["evaluated_at"] = datetime.now(timezone.utc).isoformat()
        latest_realized = row["actual_margin_60d"] if row["actual_margin_60d"] is not None else row["actual_margin_30d"]
        if latest_realized is not None:
            row["realized_vs_expected_delta"] = round(float(latest_realized) - float(row["expected_margin_delta"]), 2)
        self._rows[idx] = row
        self._persist()
        return dict(row)

    def delete_decision(self, decision_id: str, org_id: str) -> bool:
        idx = next((i for i, r in enumerate(self._rows) if r["decision_id"] == decision_id), None)
        if idx is None:
            return False
        if self._rows[idx]["org_id"] != org_id:
            raise PermissionError("Cross-tenant delete denied")
        self._rows.pop(idx)
        self._persist()
        return True

    def get_roi_summary(self, org_id: str = DEFAULT_ORG_ID) -> dict[str, Any]:
        """Aggregate closed-loop ROI summary mirroring public.v_decision_roi_summary."""
        org_rows = [r for r in self._rows if r["org_id"] == org_id]
        buckets: dict[tuple[str, str], dict[str, Any]] = {}
        for r in org_rows:
            key = (r["source_module"], r["decision_action"])
            b = buckets.setdefault(
                key,
                {
                    "org_id": org_id,
                    "source_module": r["source_module"],
                    "decision_action": r["decision_action"],
                    "total_decisions": 0,
                    "expected_margin_sum": 0.0,
                    "realized_30d_margin_sum": 0.0,
                    "realized_60d_margin_sum": 0.0,
                },
            )
            b["total_decisions"] += 1
            b["expected_margin_sum"] += float(r.get("expected_margin_delta") or 0.0)
            b["realized_30d_margin_sum"] += float(r.get("actual_margin_30d") or 0.0)
            b["realized_60d_margin_sum"] += float(r.get("actual_margin_60d") or 0.0)

        evaluated = [r for r in org_rows if r["outcome_status"] in {"EVALUATED_30D", "EVALUATED_60D"}]
        override_alpha = 0.0
        if evaluated:
            alphas = []
            for r in evaluated:
                realized = r["actual_margin_60d"] if r["actual_margin_60d"] is not None else r["actual_margin_30d"]
                if realized is not None and r["decision_action"] in {"MODIFIED", "REJECTED"}:
                    alphas.append(float(realized) - float(r["expected_margin_delta"]))
            if alphas:
                override_alpha = round(sum(alphas) / len(alphas), 2)

        return {
            "org_id": org_id,
            "total_decisions": len(org_rows),
            "evaluated_decisions": len(evaluated),
            "human_override_avg_alpha": override_alpha,
            "groups": list(buckets.values()),
        }


_DECISION_REPO: DecisionContextRepository | None = None


def get_decision_context_repo() -> DecisionContextRepository:
    global _DECISION_REPO
    if _DECISION_REPO is None:
        _DECISION_REPO = DecisionContextRepository()
    return _DECISION_REPO
