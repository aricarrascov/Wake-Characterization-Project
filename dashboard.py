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

import glob, importlib.util, os, subprocess

try:
    import agama  # noqa: F401
except Exception as e:
    spec = importlib.util.find_spec("agama")
    pkg_dir = os.path.dirname(spec.origin) if spec and spec.origin else ""
    st.error(f"Agama import failed: {e!r}")
    if pkg_dir:
        st.write("Files in agama package:", os.listdir(pkg_dir))
        for so in glob.glob(os.path.join(pkg_dir, "**", "*.so*"), recursive=True):
            ldd_out = subprocess.run(["ldd", so], capture_output=True, text=True).stdout
            st.code(f"=== ldd {so} ===\n{ldd_out}")
    st.stop()

pg.run()