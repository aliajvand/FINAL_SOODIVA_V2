"""Unified SANJEH v6.3 Enterprise Fintech Plotly & Dash Theme.

Matches ``apps/web/src/styles/tokens.css`` pixel-for-pixel across Dark
(Obsidian Liquid Glass, default) and Light (Crisp Alabaster) modes in 100%
Persian RTL typography.
"""
from __future__ import annotations

from typing import Any, Literal

import plotly.graph_objects as go
import plotly.io as pio

ThemeMode = Literal["dark", "light"]

FONT_FAMILY_FA = "Dana, Vazirmatn, Inter, Tahoma, system-ui, sans-serif"
FONT_FAMILY_NUM = "Dana FaNum, Inter, Vazirmatn, ui-sans-serif, system-ui, sans-serif"

# Pixel-for-pixel Semantic Finance Palette matching tokens.css
FINANCE_PALETTE: dict[ThemeMode, dict[str, str]] = {
    "dark": {
        "profit": "#10B981",
        "leakage": "#F43F5E",
        "warning": "#F59E0B",
        "ai": "#38BDF8",
        "neutral": "#94A3B8",
        "accent": "#FF6B4A",
        "violet": "#818CF8",
    },
    "light": {
        "profit": "#047857",
        "leakage": "#BE123C",
        "warning": "#B45309",
        "ai": "#1D4ED8",
        "neutral": "#475569",
        "accent": "#D94420",
        "violet": "#4F46E5",
    },
}

WHY_ATTRIBUTION_COLORS: dict[str, str] = {
    "stockout_pct": FINANCE_PALETTE["dark"]["leakage"],
    "price_gap_pct": FINANCE_PALETTE["dark"]["warning"],
    "trend_campaign_pct": FINANCE_PALETTE["dark"]["ai"],
    "seasonality_pct": FINANCE_PALETTE["dark"]["profit"],
}

# Backward-compatible palette map for existing analytics_studio callers
SANJEH_PALETTE: dict[str, str] = {
    "coral": FINANCE_PALETTE["dark"]["accent"],
    "ember": FINANCE_PALETTE["light"]["accent"],
    "emerald": FINANCE_PALETTE["dark"]["profit"],
    "blue": FINANCE_PALETTE["dark"]["ai"],
    "amber": FINANCE_PALETTE["dark"]["warning"],
    "violet": FINANCE_PALETTE["dark"]["violet"],
    "rose": FINANCE_PALETTE["dark"]["leakage"],
    "slate": FINANCE_PALETTE["dark"]["neutral"],
}

COLORWAY_DARK = [
    FINANCE_PALETTE["dark"]["ai"],
    FINANCE_PALETTE["dark"]["profit"],
    FINANCE_PALETTE["dark"]["accent"],
    FINANCE_PALETTE["dark"]["warning"],
    FINANCE_PALETTE["dark"]["leakage"],
    FINANCE_PALETTE["dark"]["neutral"],
]

COLORWAY_LIGHT = [
    FINANCE_PALETTE["light"]["ai"],
    FINANCE_PALETTE["light"]["profit"],
    FINANCE_PALETTE["light"]["accent"],
    FINANCE_PALETTE["light"]["warning"],
    FINANCE_PALETTE["light"]["leakage"],
    FINANCE_PALETTE["light"]["neutral"],
]


def get_theme_tokens(theme: ThemeMode = "dark") -> dict[str, str]:
    """Return exact dark or light semantic color tokens aligned with ``tokens.css``."""
    is_dark = theme != "light"
    palette = FINANCE_PALETTE["dark" if is_dark else "light"]
    if is_dark:
        return {
            "theme": "dark",
            "bg_canvas": "#060911",
            "bg_surface": "rgba(12, 18, 32, 0.72)",
            "bg_surface_elevated": "rgba(17, 25, 44, 0.90)",
            "border_hairline": "rgba(255, 255, 255, 0.085)",
            "border_strong": "rgba(255, 255, 255, 0.16)",
            "text_primary": "#F8FAFC",
            "text_secondary": "#CBD5E1",
            "text_muted": "#8B9BB4",
            "grid_color": "rgba(148, 163, 184, 0.11)",
            "hover_bg": "rgba(12, 18, 32, 0.96)",
            "hover_border": "rgba(255, 255, 255, 0.16)",
            "hover_ink": "#F8FAFC",
            **palette,
        }
    return {
        "theme": "light",
        "bg_canvas": "#F4F6FA",
        "bg_surface": "rgba(255, 255, 255, 0.80)",
        "bg_surface_elevated": "rgba(255, 255, 255, 0.94)",
        "border_hairline": "rgba(15, 23, 42, 0.085)",
        "border_strong": "rgba(15, 23, 42, 0.15)",
        "text_primary": "#0B1220",
        "text_secondary": "#334155",
        "text_muted": "#52627A",
        "grid_color": "rgba(15, 23, 42, 0.075)",
        "hover_bg": "rgba(255, 255, 255, 0.97)",
        "hover_border": "rgba(15, 23, 42, 0.15)",
        "hover_ink": "#0B1220",
        **palette,
    }


def get_plotly_layout(
    theme: ThemeMode = "dark",
    height: int = 320,
    margin: dict[str, int] | None = None,
    show_legend: bool = False,
    rtl: bool = True,
    **overrides: Any,
) -> dict[str, Any]:
    """Generate transparent, hairline-grid, Persian RTL Plotly layout tokens."""
    t = get_theme_tokens(theme)
    colorway = COLORWAY_DARK if theme != "light" else COLORWAY_LIGHT
    fg = t["text_secondary"]
    grid = t["grid_color"]

    layout: dict[str, Any] = {
        "height": height,
        "autosize": True,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "colorway": colorway,
        "font": {"family": FONT_FAMILY_FA, "size": 11.5, "color": fg},
        "margin": margin or {"l": 46, "r": 20, "t": 22, "b": 38},
        "showlegend": show_legend,
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": t["hover_bg"],
            "bordercolor": t["hover_border"],
            "align": "right" if rtl else "left",
            "font": {"family": FONT_FAMILY_FA, "size": 11.5, "color": t["hover_ink"]},
        },
        "legend": {
            "font": {"family": FONT_FAMILY_FA, "size": 11, "color": fg},
            "bgcolor": "rgba(0,0,0,0)",
        },
        "xaxis": {
            "showgrid": False,
            "showline": False,
            "zeroline": False,
            "automargin": True,
            "tickfont": {"family": FONT_FAMILY_NUM, "size": 10.5, "color": fg},
        },
        "yaxis": {
            "showgrid": True,
            "gridcolor": grid,
            "griddash": "dot",
            "gridwidth": 1,
            "showline": False,
            "zeroline": False,
            "automargin": True,
            "tickfont": {"family": FONT_FAMILY_NUM, "size": 10.5, "color": fg},
        },
    }

    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(layout.get(k), dict):
            layout[k] = {**layout[k], **v}
        else:
            layout[k] = v
    return layout


def build_plotly_template(theme: ThemeMode = "dark") -> go.layout.Template:
    """Build a reusable Plotly ``go.layout.Template`` for Dark or Light mode."""
    base = get_plotly_layout(theme=theme, height=320, show_legend=True)
    base.pop("height", None)
    return go.layout.Template(layout=base)


def register_plotly_templates() -> tuple[str, str]:
    """Register ``sanjeh_dark`` and ``sanjeh_light`` in ``plotly.io.templates``."""
    pio.templates["sanjeh_dark"] = build_plotly_template("dark")
    pio.templates["sanjeh_light"] = build_plotly_template("light")
    return ("sanjeh_dark", "sanjeh_light")


def apply_sanjeh_theme(
    fig: go.Figure,
    theme: ThemeMode = "dark",
    height: int | None = None,
    show_legend: bool | None = None,
    **overrides: Any,
) -> go.Figure:
    """Apply SANJEH unified theme in-place to any ``go.Figure`` and return it."""
    register_plotly_templates()
    kwargs: dict[str, Any] = {**overrides}
    if height is not None:
        kwargs["height"] = height
    if show_legend is not None:
        kwargs["show_legend"] = show_legend
    layout_dict = get_plotly_layout(theme=theme, **kwargs)
    if height is None and fig.layout.height is not None:
        layout_dict["height"] = fig.layout.height
    fig.update_layout(template=f"sanjeh_{theme}", **layout_dict)
    return fig


PLOTLY_BASE_LAYOUT_DARK = get_plotly_layout(theme="dark", height=320, show_legend=False)
PLOTLY_BASE_LAYOUT_LIGHT = get_plotly_layout(theme="light", height=320, show_legend=False)
PLOTLY_BASE_LAYOUT = PLOTLY_BASE_LAYOUT_DARK
