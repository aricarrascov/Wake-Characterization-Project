import streamlit as st

st.set_page_config(page_title="MW–LMC & Satellite Explorer", layout="wide")

st.markdown(
    """
    <style>
    [data-stale="true"],
    [data-testid="stElementContainer"][data-stale="true"],
    .element-container[data-stale="true"] {
        opacity: 1 !important;
        transition: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

harmonics_page = st.Page(
    "views/harmonics.py",
    title="Harmonic Fields (Density & Acc.)",
    default=True,
)
orbits_page = st.Page(
    "views/satellite_orbits.py",
    title="Satellite Orbits",
)

pg = st.navigation([harmonics_page, orbits_page], position="sidebar")
pg.run()