import os
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import streamlit as st
import io
import base64
import json
import streamlit.components.v1 as components
import agama
from agama_BFEs import load_coef_from_h5, _materialize_to_shm_and_keep

agama.setUnits(mass=1, length=1, velocity=1)  # Msol, kpc, km/s
plt.style.use("dark_background")

st.set_page_config(page_title="MW-LMC Harmonic Explorer", layout="wide")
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
st.title("MW-LMC Basis Function Expansion")


ORBIT_FILE = "datos/MW_LMC_orbits_iso.txt"
SIM_ID = 223
LMAX_FILE = 6
GYR_TO_AGAMA = 1.0227

COMPONENTS = {
    "MW Halo":  (f"datos/MW.none_{LMAX_FILE}.coef_mult.h5",  "multipole", False),
    "MW Disk":  (f"datos/MW.none_{LMAX_FILE}.coef_cylsp.h5", "cylspline", False),
    "MW Bulge": (f"datos/MW.none_{LMAX_FILE}.coef_bulge.h5", "multipole", False),
    "LMC Halo": (f"datos/LMC.none_{LMAX_FILE}.coef_mult.h5", "multipole", True),
}

def truncate_multipole_coef(coef_string: str, lmax_new: int) -> str:
    """Keep spherical harmonics l = 0..lmax_new in an Agama Multipole text block."""
    n_cols = 1 + (lmax_new + 1) ** 2
    out_lines = []
    in_coefs = False

    for line in coef_string.splitlines():
        stripped = line.strip()
        if not in_coefs:
            if stripped.lower().startswith("lmax"):
                out_lines.append(f"lmax={lmax_new}")
            else:
                out_lines.append(line)
            if stripped == "Coefficients":
                in_coefs = True
        else:
            if stripped.startswith("#radius"):
                out_lines.append("\t".join(stripped.split()[:n_cols]))
            elif stripped == "" or stripped.startswith("#"):
                out_lines.append(line)
            else:
                out_lines.append("\t".join(stripped.split()[:n_cols]))

    return "\n".join(out_lines) + "\n"


def truncate_cylspline_coef(coef_string: str, mmax_new: int) -> str:
    """Keep azimuthal harmonics |m| <= mmax_new in an Agama CylSpline text block."""
    out_lines = []
    in_coefs = False
    keep_block = True

    for line in coef_string.splitlines():
        stripped = line.strip()
        if not in_coefs:
            if stripped.lower().startswith("mmax"):
                out_lines.append(f"mmax={mmax_new}")
            else:
                out_lines.append(line)
            if stripped == "Coefficients":
                in_coefs = True
        else:
            parts = stripped.split()
            if stripped == "" or stripped in ("#Phi", "#dPhi/dR", "#dPhi/dz"):
                keep_block = True
                out_lines.append(line)
            elif len(parts) == 2 and parts[1] == "#m":
                keep_block = abs(int(parts[0])) <= mmax_new
                if keep_block:
                    out_lines.append(line)
            elif keep_block:
                out_lines.append(line)

    return "\n".join(out_lines) + "\n"


# Cached data & potential loaders
@st.cache_data
def load_orbit_and_groups(orbit_file: str, sim_id: int, ref_h5: str):
    raw_data = np.loadtxt(orbit_file, skiprows=1)
    orbit_data = raw_data[raw_data[:, 0] == sim_id]

    time_gyr = orbit_data[:, 1]
    mw_pos = orbit_data[:, 6:9]
    lmc_pos = orbit_data[:, 12:15]

    lmc_rel = lmc_pos - mw_pos
    times_agama = time_gyr * GYR_TO_AGAMA
    lmc_traj = np.column_stack([times_agama, lmc_rel])  # [t, x_rel, y_rel, z_rel]

    with h5py.File(ref_h5, "r") as f:
        snap_groups = sorted(
            [k for k in f.keys() if isinstance(f[k], h5py.Group)],
            key=lambda s: int("".join(filter(str.isdigit, s))),
        )

    assert len(snap_groups) == len(times_agama), (
        f"Mismatch: {len(snap_groups)} HDF5 snapshots vs {len(times_agama)} orbit rows."
    )
    return time_gyr, times_agama, lmc_traj, snap_groups

@st.cache_data(show_spinner=False, max_entries=120)
def render_frame_png(
    selected_comps: tuple[str, ...],
    mode: str,
    l_val: int,
    snap_idx: int,
    plane: str,
    slice_offset: float,
    box_half: int,
    n_grid: int,
    show_orbit: bool,
    locked_limits,
) -> bytes:
    time_gyr, times_agama, lmc_traj, _ = load_orbit_and_groups(
        ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
    )
    xyz, grid, xlabel, ylabel, orb_u_col, orb_v_col = build_grid_and_plane(
        plane, slice_offset, box_half, n_grid
    )
    log_acc, den, mode_label, isolated_nonzero = evaluate_snapshot(
        list(selected_comps), mode, l_val, times_agama[snap_idx], xyz, n_grid
    )

    fig, ax = plt.subplots(
        1, 2, figsize=(11, 4.8), sharex=True, sharey=True, constrained_layout=True
    )
    extent = [grid[0], grid[-1], grid[0], grid[-1]]

    if locked_limits is not None:
        vmin_a, vmax_a, vmin_d, vmax_d = locked_limits
    else:
        vmin_a, vmax_a = np.nanpercentile(log_acc, [2, 99.5])
        if isolated_nonzero:
            vmax_d = float(np.nanpercentile(np.abs(den), 99.5)) or 1.0
            vmin_d = -vmax_d
        else:
            log_den_tmp = np.log10(np.where(den > 0, den, np.nan))
            vmin_d, vmax_d = np.nanpercentile(log_den_tmp, [2, 99.5])

    im0 = ax[0].imshow(
        log_acc, origin="lower", extent=extent, cmap="cubehelix", vmin=vmin_a, vmax=vmax_a
    )
    cb0 = fig.colorbar(im0, ax=ax[0], shrink=0.88, pad=0.02)
    cb0.set_label(r"$\log_{10}(|\mathbf{a}|)$ $[(\mathrm{km/s})^2\,\mathrm{kpc}^{-1}]$")
    ax[0].set_title(f"Acceleration | {mode_label}")

    if isolated_nonzero:
        norm_d = SymLogNorm(linthresh=vmax_d * 1e-3, vmin=vmin_d, vmax=vmax_d)
        im1 = ax[1].imshow(den, origin="lower", extent=extent, cmap="RdBu_r", norm=norm_d)
        cb1 = fig.colorbar(im1, ax=ax[1], shrink=0.88, pad=0.02)
        cb1.set_label(r"$\rho_l$ $[M_\odot\,\mathrm{kpc}^{-3}]$")
    else:
        log_den = np.log10(np.where(den > 0, den, np.nan))
        im1 = ax[1].imshow(
            log_den, origin="lower", extent=extent, cmap="cubehelix", vmin=vmin_d, vmax=vmax_d
        )
        cb1 = fig.colorbar(im1, ax=ax[1], shrink=0.88, pad=0.02)
        cb1.set_label(r"$\log_{10}(\rho)$ $[M_\odot\,\mathrm{kpc}^{-3}]$")

    ax[1].set_title(f"Density | {mode_label}")

    path = lmc_traj[: snap_idx + 1]
    for axis in ax:
        if show_orbit:
            axis.plot(path[:, orb_u_col], path[:, orb_v_col], "--", color="red", lw=1.0)
            axis.scatter(
                path[-1, orb_u_col],
                path[-1, orb_v_col],
                marker="*",
                s=130,
                facecolors="none",
                edgecolors="black",
                linewidths=0.9,
                zorder=5,
            )
        axis.text(
            0.04, 0.94, f"t = {time_gyr[snap_idx]:.2f} Gyr",
            transform=axis.transAxes, color="white", fontsize=10, fontweight="bold", va="top",
        )
        axis.set_xlim(grid[0], grid[-1])
        axis.set_ylim(grid[0], grid[-1])

    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()

@st.cache_data(show_spinner="Pre-rendering animation frames...", max_entries=8)
def precompute_frames(
    selected_comps: tuple[str, ...],
    mode: str,
    l_val: int,
    snap_step: int,
    plane: str,
    slice_offset: float,
    box_half: int,
    n_grid: int,
    show_orbit: bool,
    locked_limits,
) -> dict[int, bytes]:
    time_gyr, times_agama, lmc_traj, _ = load_orbit_and_groups(
        ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
    )
    xyz, grid, xlabel, ylabel, orb_u_col, orb_v_col = build_grid_and_plane(
        plane, slice_offset, box_half, n_grid
    )
    extent = [grid[0], grid[-1], grid[0], grid[-1]]
    indices = list(range(0, len(time_gyr), snap_step))

    log_acc0, den0, mode_label, isolated_nonzero = evaluate_snapshot(
        list(selected_comps), mode, l_val, times_agama[indices[0]], xyz, n_grid
    )

    if locked_limits is not None:
        vmin_a, vmax_a, vmin_d, vmax_d = locked_limits
    else:
        vmin_a, vmax_a = np.nanpercentile(log_acc0, [2, 99.5])
        if isolated_nonzero:
            vmax_d = float(np.nanpercentile(np.abs(den0), 99.5)) or 1.0
            vmin_d = -vmax_d
        else:
            log_den0_tmp = np.log10(np.where(den0 > 0, den0, np.nan))
            vmin_d, vmax_d = np.nanpercentile(log_den0_tmp, [2, 99.5])

    fig, ax = plt.subplots(
        1, 2, figsize=(11, 4.8), sharex=True, sharey=True, constrained_layout=True
    )

    im0 = ax[0].imshow(
        log_acc0, origin="lower", extent=extent, cmap="cubehelix", vmin=vmin_a, vmax=vmax_a
    )
    cb0 = fig.colorbar(im0, ax=ax[0], shrink=0.88, pad=0.02)
    cb0.set_label(r"$\log_{10}(|\mathbf{a}|)$ $[(\mathrm{km/s})^2\,\mathrm{kpc}^{-1}]$")
    ax[0].set_title(f"Acceleration | {mode_label}")

    if isolated_nonzero:
        norm_d = SymLogNorm(linthresh=vmax_d * 1e-3, vmin=vmin_d, vmax=vmax_d)
        im1 = ax[1].imshow(den0, origin="lower", extent=extent, cmap="RdBu_r", norm=norm_d)
        cb1 = fig.colorbar(im1, ax=ax[1], shrink=0.88, pad=0.02)
        cb1.set_label(r"$\rho_l$ $[M_\odot\,\mathrm{kpc}^{-3}]$")
    else:
        log_den0 = np.log10(np.where(den0 > 0, den0, np.nan))
        im1 = ax[1].imshow(
            log_den0, origin="lower", extent=extent, cmap="cubehelix", vmin=vmin_d, vmax=vmax_d
        )
        cb1 = fig.colorbar(im1, ax=ax[1], shrink=0.88, pad=0.02)
        cb1.set_label(r"$\log_{10}(\rho)$ $[M_\odot\,\mathrm{kpc}^{-3}]$")

    ax[1].set_title(f"Density | {mode_label}")

    trails, stars, texts = [], [], []
    for axis in ax:
        trail, = axis.plot([], [], "--", color="red", lw=1.0)
        star, = axis.plot(
            [], [], marker="*", markersize=11, ls="none",
            markerfacecolor="none", markeredgecolor="black",
            markeredgewidth=0.9, zorder=5,
        )
        txt = axis.text(
            0.04, 0.94, "", transform=axis.transAxes,
            color="white", fontsize=10, fontweight="bold", va="top",
        )
        axis.set_xlim(grid[0], grid[-1])
        axis.set_ylim(grid[0], grid[-1])
        trails.append(trail)
        stars.append(star)
        texts.append(txt)

    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)

    frames: dict[int, bytes] = {}
    for k, idx in enumerate(indices):
        if k == 0:
            log_acc, den = log_acc0, den0
        else:
            log_acc, den, _, _ = evaluate_snapshot(
                list(selected_comps), mode, l_val, times_agama[idx], xyz, n_grid
            )

        im0.set_data(log_acc)
        if isolated_nonzero:
            im1.set_data(den)
        else:
            im1.set_data(np.log10(np.where(den > 0, den, np.nan)))

        if locked_limits is None:
            va_lo, va_hi = np.nanpercentile(log_acc, [2, 99.5])
            im0.set_clim(va_lo, va_hi)
            if isolated_nonzero:
                vd_hi = float(np.nanpercentile(np.abs(den), 99.5)) or 1.0
                im1.set_norm(SymLogNorm(linthresh=vd_hi * 1e-3, vmin=-vd_hi, vmax=vd_hi))
            else:
                ld_tmp = np.log10(np.where(den > 0, den, np.nan))
                vd_lo, vd_hi = np.nanpercentile(ld_tmp, [2, 99.5])
                im1.set_clim(vd_lo, vd_hi)

        path = lmc_traj[: idx + 1]
        for trail, star, txt in zip(trails, stars, texts):
            if show_orbit:
                trail.set_data(path[:, orb_u_col], path[:, orb_v_col])
                star.set_data([path[-1, orb_u_col]], [path[-1, orb_v_col]])
            txt.set_text(f"t = {time_gyr[idx]:.2f} Gyr")

        buf = io.BytesIO()
        fig.savefig(
            buf,
            format="jpeg",
            dpi=90,
            facecolor=fig.get_facecolor(),
            pil_kwargs={"quality": 82},
        )
        frames[idx] = buf.getvalue()

    plt.close(fig)
    return frames


@st.cache_resource(show_spinner="Building truncated Agama potential...")
def get_component_potential(comp_name: str, order: int):
    """Build and cache a single evolving component truncated to `order`."""
    h5_path, kind, is_lmc = COMPONENTS[comp_name]
    _, times_agama, lmc_traj, snap_groups = load_orbit_and_groups(
        ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
    )

    trunc_fn = (
        truncate_multipole_coef if kind == "multipole" else truncate_cylspline_coef
    )
    ram_paths = []
    config_path = None

    try:
        for grp in snap_groups:
            raw_coef = load_coef_from_h5(h5_path, grp)
            trimmed = trunc_fn(raw_coef, order)
            ram_paths.append(_materialize_to_shm_and_keep(trimmed))

        timestamp_lines = [f"{t} {p}" for t, p in zip(times_agama, ram_paths)]
        config = (
            "[Potential]\n"
            "type = Evolving\n"
            "interpLinear = True\n"
            "Timestamps\n"
            + "\n".join(timestamp_lines)
        )
        config_path = _materialize_to_shm_and_keep(config)

        if is_lmc:
            return agama.Potential(file=config_path, center=lmc_traj)
        return agama.Potential(file=config_path)
    finally:
        for p in ram_paths:
            if os.path.exists(p):
                os.unlink(p)
        if config_path is not None and os.path.exists(config_path):
            os.unlink(config_path)


def build_combined_potential(selected_components: list[str], order: int):
    pots = [get_component_potential(name, order) for name in selected_components]
    return pots[0] if len(pots) == 1 else agama.Potential(*pots)


def build_grid_and_plane(plane: str, slice_offset: float, box_half: int, n_grid: int):
    grid = np.linspace(-box_half, box_half, n_grid)
    u = np.repeat(grid, n_grid)
    v = np.tile(grid, n_grid)
    s = np.full(n_grid**2, slice_offset)

    if plane.startswith("Y–Z"):
        return np.column_stack([s, u, v]), grid, "Y [kpc]", "Z [kpc]", 2, 3
    elif plane.startswith("X–Y"):
        return np.column_stack([u, v, s]), grid, "X [kpc]", "Y [kpc]", 1, 2
    else:
        return np.column_stack([u, s, v]), grid, "X [kpc]", "Z [kpc]", 1, 3


def evaluate_snapshot(
    selected_comps: list[str],
    mode: str,
    l_val: int,
    t_val: float,
    xyz: np.ndarray,
    n_grid: int,
):
    isolated_nonzero = (mode == "Isolated harmonic l") and (l_val >= 1)

    if not isolated_nonzero:
        pot = build_combined_potential(selected_comps, l_val)
        den = pot.density(xyz, t=t_val).reshape(n_grid, n_grid).T
        acc_vec = pot.force(xyz, t=t_val)
        mode_label = (
            f"l = 0..{l_val}" if mode == "Expansion up to l" else "Isolated l = 0 (monopole)"
        )
    else:
        pot_hi = build_combined_potential(selected_comps, l_val)
        pot_lo = build_combined_potential(selected_comps, l_val - 1)
        den = (
            pot_hi.density(xyz, t=t_val) - pot_lo.density(xyz, t=t_val)
        ).reshape(n_grid, n_grid).T
        acc_vec = pot_hi.force(xyz, t=t_val) - pot_lo.force(xyz, t=t_val)
        mode_label = f"Isolated l = {l_val}"

    acc_mag = np.linalg.norm(acc_vec, axis=1).reshape(n_grid, n_grid).T
    log_acc = np.log10(np.where(acc_mag > 0, acc_mag, np.nan))
    return log_acc, den, mode_label, isolated_nonzero


def render_harmonics_player(
    frames_bytes: list[bytes],
    times_gyr,
    height: int = 620,
    default_fps: int = 18,
    mime: str = "image/jpeg",
):
    """Play precomputed JPEG/PNG frames on an HTML5 canvas with zero flicker."""
    if not frames_bytes:
        return

    b64_frames = [
        base64.b64encode(f.getvalue() if hasattr(f, "getvalue") else f).decode("ascii")
        for f in frames_bytes
    ]
    time_labels = [f"{float(t):.2f}" for t in times_gyr]
    fps_options = sorted({8, 12, 18, 25, 35, int(default_fps)})
    options_html = "".join(
        f'<option value="{v}" {"selected" if v == int(default_fps) else ""}>{v} fps</option>'
        for v in fps_options
    )

    html = f"""
    <div style="background:#0e1117; color:#fafafa; font-family:sans-serif; padding:6px 4px;">
      <div style="display:flex; align-items:center; gap:12px; margin-bottom:10px; flex-wrap:wrap;">
        <button id="playBtn" style="background:#262730; color:white; border:1px solid #555;
          border-radius:6px; padding:6px 14px; cursor:pointer; font-size:13px;">
          ▶ Play
        </button>
        <input id="slider" type="range" min="0" max="{len(b64_frames) - 1}" value="0"
          style="flex:1; min-width:180px; accent-color:#ff4b4b; cursor:pointer;" />
        <span id="timeLabel" style="min-width:115px; font-size:13px; font-variant-numeric:tabular-nums;">
          Time: {time_labels[0]} Gyr
        </span>
        <select id="fpsSelect" style="background:#262730; color:white; border:1px solid #555;
          border-radius:6px; padding:5px 8px; font-size:13px;">
          {options_html}
        </select>
      </div>
      <canvas id="frameCanvas" style="max-width:100%; height:auto; display:block; margin:0 auto; background:#0e1117;"></canvas>
    </div>
    <script>
      const frames = {json.dumps(b64_frames)};
      const times = {json.dumps(time_labels)};
      const mime = {json.dumps(mime)};
      const canvas = document.getElementById("frameCanvas");
      const ctx = canvas.getContext("2d");
      const slider = document.getElementById("slider");
      const playBtn = document.getElementById("playBtn");
      const timeLabel = document.getElementById("timeLabel");
      const fpsSelect = document.getElementById("fpsSelect");

      let idx = 0;
      let playing = false;
      let rafId = null;
      let lastTick = 0;

      const imgs = frames.map((b64) => {{
        const im = new Image();
        im.src = "data:" + mime + ";base64," + b64;
        im.decode().catch(() => {{}});
        return im;
      }});

      function drawFrame(i) {{
        idx = i;
        slider.value = i;
        timeLabel.textContent = "Time: " + times[i] + " Gyr";
        const im = imgs[i];
        const paint = () => {{
          if (canvas.width !== im.naturalWidth || canvas.height !== im.naturalHeight) {{
            canvas.width = im.naturalWidth;
            canvas.height = im.naturalHeight;
          }}
          ctx.drawImage(im, 0, 0);
        }};
        if (im.complete && im.naturalWidth > 0) {{
          paint();
        }} else {{
          im.onload = () => {{
            if (idx === i) paint();
          }};
        }}
      }}

      function step(ts) {{
        if (!playing) return;
        const interval = 1000 / Number(fpsSelect.value);
        if (ts - lastTick >= interval) {{
          lastTick = ts - ((ts - lastTick) % interval);
          drawFrame((idx + 1) % imgs.length);
        }}
        rafId = requestAnimationFrame(step);
      }}

      function startPlay() {{
        if (playing) return;
        playing = true;
        lastTick = performance.now();
        playBtn.textContent = "⏸ Pause";
        rafId = requestAnimationFrame(step);
      }}

      function stopPlay() {{
        playing = false;
        if (rafId !== null) {{
          cancelAnimationFrame(rafId);
          rafId = null;
        }}
        playBtn.textContent = "▶ Play";
      }}

      playBtn.addEventListener("click", () => (playing ? stopPlay() : startPlay()));
      slider.addEventListener("input", (e) => {{
        stopPlay();
        drawFrame(Number(e.target.value));
      }});

      drawFrame(0);
    </script>
    """
    components.html(html, height=height)


@st.cache_data(show_spinner=False)
def get_locked_color_limits(
    selected_comps: tuple[str, ...],
    mode: str,
    l_val: int,
    plane: str,
    slice_offset: float,
    box_half: int,
    n_grid: int,
):
    """Sample start, midpoint, and end snapshots so colorbars stay fixed and don't saturate."""
    _, times_agama_arr, _, _ = load_orbit_and_groups(
        ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
    )
    xyz, _, _, _, _, _ = build_grid_and_plane(plane, slice_offset, box_half, n_grid)
    sample_idxs = sorted({0, len(times_agama_arr) // 2, len(times_agama_arr) - 1})

    acc_samples, den_samples = [], []
    isolated_nonzero = (mode == "Isolated harmonic l") and (l_val >= 1)

    for idx in sample_idxs:
        log_acc, den, _, _ = evaluate_snapshot(
            list(selected_comps), mode, l_val, times_agama_arr[idx], xyz, n_grid
        )
        acc_samples.append(log_acc)
        den_samples.append(den if isolated_nonzero else np.log10(np.where(den > 0, den, np.nan)))

    vmin_a, vmax_a = np.nanpercentile(np.concatenate(acc_samples), [2, 99.5])
    if isolated_nonzero:
        vmax_d = float(np.nanpercentile(np.abs(np.concatenate(den_samples)), 99.5))
        vmax_d = vmax_d if vmax_d > 0 else 1.0
        vmin_d = -vmax_d
    else:
        vmin_d, vmax_d = np.nanpercentile(np.concatenate(den_samples), [2, 99.5])

    return float(vmin_a), float(vmax_a), float(vmin_d), float(vmax_d)


time_gyr, times_agama, lmc_traj, snap_groups = load_orbit_and_groups(
    ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
)

if "playing" not in st.session_state:
    st.session_state.playing = False
if "snap_idx" not in st.session_state:
    st.session_state.snap_idx = 0


def start_playing():
    st.session_state.playing = True


def stop_playing():
    st.session_state.playing = False


def reset_playback():
    st.session_state.playing = False
    st.session_state.snap_idx = 0


# Sidebar controls
with st.sidebar:
    st.header("Playback")
    c1, c2, c3 = st.columns(3)
    c1.button("Play", on_click=start_playing, disabled=st.session_state.playing, width="stretch")
    c2.button("Pause", on_click=stop_playing, disabled=not st.session_state.playing, width="stretch")
    c3.button("Reset", on_click=reset_playback, width="stretch")

    frame_delay = st.slider("Seconds per frame", 0.2, 2.0, 0.35, step=0.05)
    snap_step = st.slider("Snapshot step", 1, 5, 1, step=1)
    lock_scale = st.checkbox("Lock color scale across time", value=True)

    st.header("Harmonic Controls")
    mode = st.radio("Display mode", ["Expansion up to l", "Isolated harmonic l"])
    l_val = st.slider(
        "Harmonic order l",
        min_value=0,
        max_value=LMAX_FILE,
        value=2 if mode == "Isolated harmonic l" else LMAX_FILE,
        step=1,
    )

    st.header("Components")
    selected_comps = st.multiselect(
        "Galactic components",
        options=list(COMPONENTS.keys()),
        default=["MW Halo", "MW Disk", "MW Bulge", "LMC Halo"],
    )

    st.header("Viewing Plane & Grid")
    plane = st.selectbox("Cross-section plane", ["Y–Z (edge-on)", "X–Y (face-on)", "X–Z (edge-on)"])
    slice_offset = st.slider("Slice offset [kpc]", -50.0, 50.0, 10.0, step=5.0)
    box_half = st.slider("Half-box size [kpc]", 50, 400, 400, step=50)
    n_grid = st.select_slider("Grid resolution", options=[101, 151, 201, 301], value=151)
    show_orbit = st.checkbox("Overlay LMC orbit", value=True)

if not selected_comps:
    st.warning("Select at least one galactic component in the sidebar.")
    st.stop()

if lock_scale:
    locked_limits = get_locked_color_limits(
        tuple(selected_comps), mode, l_val, plane, slice_offset, box_half, n_grid
    )
else:
    locked_limits = None


run_every = frame_delay if st.session_state.playing else None


@st.fragment(run_every=run_every)
def render_live_plots():
    if st.session_state.playing:
        frames = precompute_frames(
            tuple(selected_comps), mode, l_val, snap_step,
            plane, slice_offset, box_half, n_grid, show_orbit, locked_limits,
        )
        valid_indices = list(frames.keys())
        next_pos = next(
            (i for i, idx in enumerate(valid_indices) if idx > st.session_state.snap_idx),
            0,
        )
        st.session_state.snap_idx = valid_indices[next_pos]

    snap_idx = st.slider(
        "Snapshot",
        min_value=0,
        max_value=len(time_gyr) - 1,
        key="snap_idx",
        disabled=st.session_state.playing,
    )
    st.caption(f"Simulation time: **{time_gyr[snap_idx]:.2f} Gyr**")

    if st.session_state.playing:
        png_bytes = frames[snap_idx]
    else:
        png_bytes = render_frame_png(
            tuple(selected_comps), mode, l_val, snap_idx,
            plane, slice_offset, box_half, n_grid, show_orbit, locked_limits,
        )

    st.image(png_bytes, width="stretch")


render_live_plots()