"""Health Awareness page: general WHO heart-health information (proposal 5.4).

All facts are taken from the WHO fact sheets listed in SOURCES, with their
publication dates. Nothing here is personal medical advice.
"""

import streamlit as st

from dashboard import components

SOURCES = [
    (
        "Cardiovascular diseases (CVDs) — fact sheet",
        "31 July 2025",
        "https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)",
    ),
    (
        "Physical activity — fact sheet",
        "4 November 2026",
        "https://www.who.int/news-room/fact-sheets/detail/physical-activity",
    ),
    (
        "Sodium reduction — fact sheet",
        "11 May 2026",
        "https://www.who.int/news-room/fact-sheets/detail/salt-reduction",
    ),
]

HEART_ATTACK_SIGNS = """**Heart attack**
- Pain or discomfort in the centre of the chest
- Pain or discomfort in the arms, the left shoulder, elbows, jaw or back
- Difficulty breathing or shortness of breath
- Nausea or vomiting; light-headedness or faintness
- A cold sweat; turning pale

Women are more likely than men to have shortness of breath, nausea, vomiting, and back or
jaw pain."""

STROKE_SIGNS = """**Stroke** (symptoms start suddenly)
- Weakness of the face, arm or leg, most often on one side of the body
- Numbness of the face, arm or leg, especially on one side
- Confusion, or difficulty speaking or understanding speech
- Difficulty seeing with one or both eyes
- Difficulty walking, dizziness, loss of balance or coordination
- Severe headache with no known cause; fainting or unconsciousness"""

TIPS = [
    (":material/smoke_free:", "Stop tobacco use", "Tobacco use is one of the main risk factors."),
    (
        ":material/restaurant:",
        "Eat less salt",
        "Adults: less than 5 g of salt a day (under 2000 mg sodium) — just under a teaspoon.",
    ),
    (":material/nutrition:", "More fruit and vegetables", "Part of a healthy diet."),
    (
        ":material/directions_walk:",
        "Be physically active",
        "At least 150 minutes of moderate-intensity activity a week. Any amount is better "
        "than none.",
    ),
    (
        ":material/no_drinks:",
        "Avoid harmful use of alcohol",
        "Harmful alcohol use raises the risk.",
    ),
    (
        ":material/stethoscope:",
        "Regular check-ups",
        "Know your blood pressure, cholesterol and blood sugar — ask a health worker.",
    ),
]


def render() -> None:
    components.page_header(
        "Health Awareness", "General heart-health information from the WHO", "shield"
    )
    st.warning(
        "General information from the World Health Organization (WHO), shown for awareness "
        "only. It is not personal medical advice. Talk to a qualified healthcare professional "
        "about your own health.",
        icon=":material/info:",
    )

    with st.container(border=True, key="card_warning_signs"):
        st.markdown("##### :material/emergency: Warning signs — seek medical care immediately")
        left, right = st.columns(2)
        left.markdown(HEART_ATTACK_SIGNS)
        right.markdown(STROKE_SIGNS)
        # Red text, not st.error(): st.error is reserved for real app errors.
        st.markdown(
            ":red[**:material/call: If you or someone near you has these symptoms, get "
            "emergency help now. In Bangladesh call 999 (national emergency service).**]"
        )

    st.subheader("Key facts")
    first, second, third = st.columns(3)
    first.metric("Deaths from cardiovascular disease (2022)", "19.8 million", border=True)
    second.metric("Share of all global deaths", "≈ 32%", border=True)
    third.metric("Of these, due to heart attack and stroke", "85%", border=True)
    st.caption(
        "Over three quarters of these deaths occur in low- and middle-income countries. Often "
        "there are no symptoms beforehand: a heart attack or stroke may be the first sign of "
        "disease."
    )

    st.subheader("What WHO says reduces the risk")
    st.markdown(
        "WHO names unhealthy diet, physical inactivity, tobacco use and harmful use of alcohol "
        "as the most important behavioural risk factors, and air pollution as an important "
        "environmental one. Most cardiovascular diseases can be prevented by addressing them."
    )
    columns = st.columns(3)
    for i, (icon, title, text) in enumerate(TIPS):
        with columns[i % 3].container(border=True, key=f"card_tip_{i}"):
            st.markdown(f"**{icon} {title}**")
            st.caption(text)
    st.caption(
        "The last tip (check-ups) is general advice from this project team, not a WHO quotation."
    )

    st.markdown("##### Sources")
    st.markdown("\n".join(f"- WHO, [{title}]({url}), {date}" for title, date, url in SOURCES))
    st.caption("This app does not recommend starting, stopping or changing any treatment.")
