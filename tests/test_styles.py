"""Custom CSS checks.

Streamlit sanitises injected HTML. If the text inside a style block contains
anything that looks like a tag (an angle bracket), the WHOLE block is dropped
and the app silently loses its styling - no error, and the other tests still
pass. These tests catch that.
"""

from dashboard.components import STYLE_PATH
from dashboard.styles import HOVER_LIFT_CSS


def css_body(block: str) -> str:
    """The text between the opening and closing style tags."""
    return block.split(">", 1)[1].rsplit("</style>", 1)[0]


def test_stylesheet_has_no_angle_brackets():
    assert not set("<>") & set(STYLE_PATH.read_text(encoding="utf-8"))


def test_hover_css_has_no_angle_brackets():
    assert not set("<>") & set(css_body(HOVER_LIFT_CSS))


def test_hover_lift_settings():
    css = css_body(HOVER_LIFT_CSS)
    assert "transition: transform 0.25s ease, box-shadow 0.25s ease" in css
    assert "translateY(-4px)" in css
    for target in ["stMetric", "stVegaLiteChart", "stForm", "stExpander", "st-key-card"]:
        assert target in css, target
    assert "prefers-reduced-motion" in css and "(hover: hover)" in css
