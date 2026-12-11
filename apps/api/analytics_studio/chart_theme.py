"""Bespoke Zero-Plotly-Look Layout & Palette Tokens for SANJEH Analytics Studio & Dash.

Delegates to ``apps.api.analytics_studio.plotly_theme`` so all legacy imports
automatically stay synchronized with ``apps/web/src/styles/tokens.css``.
"""
from __future__ import annotations

from typing import Any

from apps.api.analytics_studio.plotly_theme import (
    PLOTLY_BASE_LAYOUT,
    SANJEH_PALETTE,
    get_plotly_layout,
)


def bespoke_layout(
    theme: str = "dark",
    height: int = 320,
    margin: dict[str, int] | None = None,
    show_legend: bool = False,
    **overrides: Any,
) -> dict[str, Any]:
    """Generate clean, borderless, RTL Persian layout tokens."""
    resolved_theme = "light" if theme == "light" else "dark"
    return get_plotly_layout(
        theme=resolved_theme,
        height=height,
        margin=margin,
        show_legend=show_legend,
        **overrides,
    )


__all__ = ["SANJEH_PALETTE", "PLOTLY_BASE_LAYOUT", "bespoke_layout"]
