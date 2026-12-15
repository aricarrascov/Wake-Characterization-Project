import importlib
import subprocess
import sys
import streamlit as st

st.set_page_config(page_title="MW–LMC & Satellite Explorer", layout="wide")


@st.cache_resource(show_spinner="First-time cloud setup: compiling Agama (~1–2 min)...")
def ensure_agama_installed() -> bool:
    try:
        import agama  # noqa: F401
        return True
    except ImportError:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-build-isolation", "agama"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stdout[-4000:])
        importlib.invalidate_caches()
        import agama  # noqa: F401
        return True


try:
    ensure_agama_installed()
except RuntimeError as err:
    st.error("Failed to compile Agama during cloud startup:")
    st.code(str(err))
    st.stop()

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