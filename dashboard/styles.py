"""Hover "lift" effect for cards, metric boxes, charts, forms and expanders.

When the mouse moves over one of these elements it rises a few pixels and its
shadow grows; when the mouse leaves it smoothly returns.

How it adapts to light AND dark themes
    The shadow colour is mixed from `currentColor` - the element's own text
    colour. In a light theme the text is dark, so the shadow is a soft dark
    shadow; in a dark theme the text is light, so the same rule gives a soft
    light glow, which is what is visible on a dark background. The dark navy
    sidebar gets the light glow automatically for the same reason.

Accessibility
    - Only applied on devices with a real mouse (@media (hover: hover)), so
      touch screens do not get "stuck" in the lifted state.
    - Movement is switched off for users who ask their system for reduced
      motion (prefers-reduced-motion); they still get the shadow change.

Call apply_hover_lift() once at the top of app.py.
"""

import streamlit as st

# Elements that lift. Containers created with key="card_..." get the CSS class
# "st-key-card_..." from Streamlit; .hd-* classes come from dashboard/components.py.
LIFT_TARGETS = ", ".join(
    [
        '[class*="st-key-card"]',  # bordered cards (st.container(border=True, key="card_..."))
        '[data-testid="stMetric"]',  # metric boxes
        '[data-testid="stVegaLiteChart"]',  # interactive Altair charts
        '[data-testid="stForm"]',  # forms
        '[data-testid="stExpander"]',  # expanders
        ".hd-kpi",  # KPI cards (Home)
        ".hd-step",  # pipeline step cards (Home)
        ".hd-side-card",  # model-status card (sidebar)
    ]
)

# An element inside a card should not lift on its own - the card already does.
NESTED = ", ".join(
    f"{parent} {child}"
    for parent in ['[class*="st-key-card"]', '[data-testid="stForm"]', '[data-testid="stExpander"]']
    for child in ['[data-testid="stVegaLiteChart"]', '[data-testid="stMetric"]']
)

HOVER_LIFT_CSS = f"""
<style id="hd-hover-lift">
/* This style block sits in an otherwise empty element; hide that element so it adds
   no gap at the top of the page (styles inside a hidden element still apply).
   Never write angle brackets inside this CSS: the HTML sanitiser would drop it. */
[data-testid="stElementContainer"]:has(#hd-hover-lift) {{ display: none; }}

{LIFT_TARGETS} {{
  transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
/* Charts and expanders have no rounded corners of their own; give the shadow some. */
[data-testid="stVegaLiteChart"], [data-testid="stExpander"] {{ border-radius: 0.7rem; }}

@media (hover: hover) {{
  :is({LIFT_TARGETS}):hover {{
    transform: translateY(-4px);
    /* Fallback for very old browsers without color-mix(). */
    box-shadow: 0 14px 30px -10px rgba(16, 35, 70, 0.28), 0 4px 10px -4px rgba(16, 35, 70, 0.16);
    /* Theme-aware shadow: derived from the text colour (dark shadow / light glow). */
    box-shadow:
      0 14px 30px -10px color-mix(in srgb, currentColor 30%, transparent),
      0 4px 10px -4px color-mix(in srgb, currentColor 18%, transparent);
  }}
  :is({NESTED}):hover {{
    transform: none;
    box-shadow: none;
  }}
}}

@media (prefers-reduced-motion: reduce) {{
  :is({LIFT_TARGETS}) {{ transition: box-shadow 0.25s ease; }}
  :is({LIFT_TARGETS}):hover {{ transform: none; }}
}}
</style>
"""


def apply_hover_lift() -> None:
    """Inject the hover-lift CSS into the page (call once, near the top of app.py)."""
    st.markdown(HOVER_LIFT_CSS, unsafe_allow_html=True)
