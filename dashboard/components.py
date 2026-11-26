"""Reusable, styled UI building blocks (header, hero, KPI cards, pipeline, footer...).

All HTML here is built from fixed text and our own numbers - never from user
input - so it is safe to render with unsafe_allow_html.
The matching CSS is in dashboard/style.css.
"""

from html import escape
from pathlib import Path

import streamlit as st

from heart_disease.config import DISCLAIMER

STYLE_PATH = Path(__file__).with_name("style.css")
# Minimal stroke icons (24 x 24, Lucide style), used inside the HTML blocks.
ICONS = {
    "heart": '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 '
    '2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>'
    '<path d="M3.2 12h4.3l1.5-3 3 6 1.5-3h7.3"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "bulb": '<path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7V17h8v-2.3'
    'A7 7 0 0 0 12 2Z"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/>'
    '<path d="M3 12a9 3 0 0 0 18 0"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "home": '<path d="m3 10 9-7 9 7v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/><path d="M9 22V12h6v10"/>',
}


def svg(name: str, size: int = 22, color: str = "currentColor", width: float = 2) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}"'
        f' viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{width}"'
        f' stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
    )


def html(block: str) -> None:
    """Render a block of our own HTML."""
    st.markdown(block, unsafe_allow_html=True)


def inject_css() -> None:
    st.html(f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>")


def go_to(page: str) -> None:
    """Callback for buttons that switch page (sets the sidebar radio's state)."""
    st.session_state["page"] = page


# ------------------------------------------------------------------ layout ----
def page_header(title: str, subtitle: str, icon: str) -> None:
    html(
        f'<div class="hd-page-header"><div class="hd-page-icon">{svg(icon)}</div>'
        f'<div><div class="hd-page-title">{escape(title)}</div>'
        f'<div class="hd-page-sub">{escape(subtitle)}</div></div></div>'
    )


def section(title: str, subtitle: str = "") -> None:
    sub = f'<div class="hd-section-sub">{escape(subtitle)}</div>' if subtitle else ""
    html(f'<div class="hd-section">{escape(title)}</div>{sub}')


def hero(eyebrow: str, title: str, text: str, chips: list[str]) -> None:
    chip_html = "".join(f'<span class="hd-chip">{escape(c)}</span>' for c in chips)
    html(
        f'<div class="hd-hero"><div class="hd-hero-art">{svg("heart", 190, "#ffffff", 1.2)}</div>'
        f'<span class="hd-eyebrow">{escape(eyebrow)}</span><h1>{escape(title)}</h1>'
        f'<p>{escape(text)}</p><div class="hd-chips">{chip_html}</div></div>'
    )


def kpi_cards(items: list[tuple[str, str, str, str]]) -> None:
    """items: (label, value, note, accent colour)."""
    cards = "".join(
        f'<div class="hd-kpi" style="--accent:{accent}"><div class="hd-kpi-label">'
        f'{escape(label)}</div><div class="hd-kpi-value">{escape(value)}</div>'
        f'<div class="hd-kpi-note">{escape(note)}</div></div>'
        for label, value, note, accent in items
    )
    html(f'<div class="hd-kpis">{cards}</div>')


def pipeline_steps(steps: list[tuple[str, str]]) -> None:
    cards = "".join(
        f'<div class="hd-step"><div class="hd-step-num">{i}</div>'
        f'<div class="hd-step-title">{escape(title)}</div>'
        f'<div class="hd-step-text">{escape(text)}</div></div>'
        for i, (title, text) in enumerate(steps, start=1)
    )
    html(f'<div class="hd-steps">{cards}</div>')


def verdict(positive: bool, title: str, text: str) -> None:
    kind = "positive" if positive else "negative"
    html(
        f'<div class="hd-verdict {kind}"><div class="hd-verdict-title">{escape(title)}</div>'
        f'<div class="hd-verdict-text">{escape(text)}</div></div>'
    )


def gauge_value(probability: float, width: int) -> None:
    """Big number drawn over the gauge arc (theme-aware text colour via CSS)."""
    html(
        f'<div class="hd-gauge-value" style="width:{width}px"><b>{probability:.0%}</b>'
        "<span>model probability</span></div>"
    )


def placeholder(title: str, text: str) -> None:
    html(
        f'<div class="hd-placeholder">{svg("activity", 40, "#9fb3d1", 1.6)}'
        f"<p><b>{escape(title)}</b><br>{escape(text)}</p></div>"
    )


def footer() -> None:
    html(
        '<div class="hd-footer"><span>Heart Disease Prediction &amp; Explainable Risk '
        "Assessment · AI course project · Department of CSE, Metropolitan University, "
        "Sylhet</span><span>Educational use only — not a medical diagnosis</span></div>"
    )


# ----------------------------------------------------------------- sidebar ----
def sidebar_brand() -> None:
    html(
        f'<div class="hd-brand"><div class="hd-brand-logo">{svg("heart", 24, "#ffffff")}</div>'
        '<div><div class="hd-brand-name">Heart Risk AI</div>'
        '<div class="hd-brand-sub">Explainable risk assessment</div></div></div>'
    )


def sidebar_status(model: str, cv_f1: float | None, auc: float | None) -> None:
    rows = f'<div class="hd-side-row"><span>Model</span><b>{escape(model)}</b></div>'
    if cv_f1 is not None:
        rows += f'<div class="hd-side-row"><span>Nested-CV F1</span><b>{cv_f1:.3f}</b></div>'
    if auc is not None:
        rows += f'<div class="hd-side-row"><span>Test AUC</span><b>{auc:.3f}</b></div>'
    html(
        f'<div class="hd-side-card"><div class="hd-side-title"><span class="hd-dot"></span>'
        f"Model ready</div>{rows}</div>"
    )


def sidebar_disclaimer() -> None:
    html(f'<div class="hd-disclaimer"><b>⚠ Disclaimer</b><br>{escape(DISCLAIMER)}</div>')
