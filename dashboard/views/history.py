"""History page: predictions made in this browser session."""

import pandas as pd
import streamlit as st

from dashboard import components


def clear_history() -> None:
    st.session_state.history = []
    st.session_state.last_result = None


def render() -> None:
    components.page_header("History", "Predictions made in this browser session", "clock")
    st.caption(
        "Kept only for this browser session; nothing is written to disk. "
        "Reloading the page erases it."
    )
    if not st.session_state.history:
        st.info("No predictions yet. Make one on the Predict page.")
        return
    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, width="stretch")
    st.button(
        "Clear history", key="clear_history", on_click=clear_history, icon=":material/delete:"
    )
