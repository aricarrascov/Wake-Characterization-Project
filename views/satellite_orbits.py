from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

st.title("Milky Way Satellite Orbits")

ORBIT_FILE_LMC = "datos/MW_LMC_orbits_iso.txt"
SIM_ID = 223
SAT_ORBITS_DIR = Path("datos/satellite_orbits")


@st.cache_data
def load_all_satellite_orbits() -> dict[str, pd.DataFrame]:
    orbits: dict[str, pd.DataFrame] = {}

    if Path(ORBIT_FILE_LMC).exists():
        raw = np.loadtxt(ORBIT_FILE_LMC, skiprows=1)
        sub = raw[raw[:, 0] == SIM_ID]
        if len(sub) > 0:
            lmc_rel = sub[:, 12:15] - sub[:, 6:9]
            orbits["LMC"] = pd.DataFrame(
                {
                    "time_gyr": sub[:, 1],
                    "x": lmc_rel[:, 0],
                    "y": lmc_rel[:, 1],
                    "z": lmc_rel[:, 2],
                }
            )

    if SAT_ORBITS_DIR.exists():
        for path in sorted(SAT_ORBITS_DIR.glob("*.csv")):
            df = pd.read_csv(path)
            if {"time_gyr", "x", "y", "z"}.issubset(df.columns):
                sat_name = path.stem.replace("_", " ")
                orbits[sat_name] = df[["time_gyr", "x", "y", "z"]].copy()

    return orbits


def build_animation_controls(
    frame_names: list[str],
    frame_times: np.ndarray,
    frame_ms: int,
    controls_y: float = 1.02,
):
    """Build Play/Pause buttons and a synced snapshot slider above the plot."""
    updatemenus = [
        dict(
            type="buttons",
            direction="left",
            showactive=False,
            x=0.0,
            xanchor="left",
            y=controls_y,
            yanchor="bottom",
            pad=dict(r=10, b=16),
            bgcolor="#262730",
            bordercolor="#555555",
            font=dict(color="white", size=12),
            buttons=[
                dict(
                    label="▶ Play",
                    method="animate",
                    args=[
                        None,
                        {
                            "frame": {"duration": frame_ms, "redraw": True},
                            "fromcurrent": True,
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        },
                    ],
                ),
                dict(
                    label="⏸ Pause",
                    method="animate",
                    args=[
                        [None],
                        {
                            "frame": {"duration": 0, "redraw": False},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        },
                    ],
                ),
            ],
        )
    ]

    sliders = [
        dict(
            active=0,
            x=0.16,
            xanchor="left",
            y=controls_y,
            yanchor="bottom",
            len=0.82,
            pad=dict(b=8, t=0),
            font=dict(color="white"),
            currentvalue=dict(
                prefix="Time: ",
                suffix=" Gyr",
                visible=True,
                xanchor="left",
                font=dict(color="white", size=13),
            ),
            transition=dict(duration=0),
            steps=[
                dict(
                    method="animate",
                    label=f"{t:.2f}",
                    args=[
                        [fname],
                        {
                            "frame": {"duration": 0, "redraw": True},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        },
                    ],
                )
                for fname, t in zip(frame_names, frame_times)
            ],
        )
    ]
    return updatemenus, sliders


orbits = load_all_satellite_orbits()

if not orbits:
    st.warning(
        "No orbit files found. Check `datos/MW_LMC_orbits_iso.txt` or add "
        "satellite CSVs (`time_gyr, x, y, z`) to `datos/satellite_orbits/`."
    )
    st.stop()

sat_names = list(orbits.keys())

# Sidebar controls
DEFAULT_ON = {"LMC", "SMC", "Draco", "Fornax", "Sculptor", "Sagittarius"}

for name in sat_names:
    key = f"show_sat_{name}"
    if key not in st.session_state:
        st.session_state[key] = name in DEFAULT_ON


def set_all_satellites(state: bool):
    for name in sat_names:
        st.session_state[f"show_sat_{name}"] = state


with st.sidebar:
    st.header("Animation")
    frame_ms = st.slider("Frame duration [ms]", 20, 300, 50, step=10)
    snap_step = st.slider("Snapshot step", 1, 5, 1, step=1)
    show_full_guide = st.checkbox("Show faint full orbit paths", value=False)

    st.header("Display Options")
    view_type = st.radio(
        "Plot layout",
        ["3D Interactive Orbits", "2D Projections (X–Y, Y–Z, X–Z)", "Distance vs. Time"],
    )
    show_mw_disk = st.checkbox("Show MW disk reference (R = 15 kpc)", value=True)

    t_min = float(min(df["time_gyr"].min() for df in orbits.values()))
    t_max = float(max(df["time_gyr"].max() for df in orbits.values()))
    if t_max > t_min:
        t_range = st.slider(
            "Time window [Gyr]",
            min_value=t_min,
            max_value=t_max,
            value=(t_min, t_max),
            step=0.05,
        )
    else:
        t_range = (t_min, t_max)

    st.header("Visible Satellites")
    b1, b2 = st.columns(2)
    b1.button("Show all", on_click=set_all_satellites, args=(True,), width="stretch")
    b2.button("Hide all", on_click=set_all_satellites, args=(False,), width="stretch")

    visible_sats = [
        name for name in sat_names if st.checkbox(name, key=f"show_sat_{name}")
    ]

if not visible_sats:
    st.info("Turn on at least one satellite in the sidebar to display its orbit.")
    st.stop()

PALETTE = [
    "#ff6b6b", "#4ecdc4", "#ffe66d", "#a29bfe", "#ff9f43",
    "#54a0ff", "#1dd1a1", "#ff9ff3", "#feca57", "#48dbfb",
]
color_map = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(sat_names)}

sliced_orbits: dict[str, pd.DataFrame] = {}
for name in visible_sats:
    df = orbits[name]
    sub = df[(df["time_gyr"] >= t_range[0]) & (df["time_gyr"] <= t_range[1])].reset_index(drop=True)
    if not sub.empty:
        sliced_orbits[name] = sub

if not sliced_orbits:
    st.info("No orbit snapshots fall within the selected time window.")
    st.stop()

active_sats = list(sliced_orbits.keys())

ref_df = sliced_orbits["LMC"] if "LMC" in sliced_orbits else sliced_orbits[active_sats[0]]
all_times = np.sort(ref_df["time_gyr"].unique())
frame_times = all_times[::snap_step]
if frame_times[-1] != all_times[-1]:
    frame_times = np.append(frame_times, all_times[-1])
frame_names = [f"f_{k}" for k in range(len(frame_times))]

max_abs_coord = max(
    float(np.nanmax(np.abs(df[["x", "y", "z"]].to_numpy())))
    for df in sliced_orbits.values()
)
lim = max(25.0, max_abs_coord * 1.05)

controls_y = 1.12 if view_type.startswith("2D") else 1.02
updatemenus, sliders = build_animation_controls(frame_names, frame_times, frame_ms, controls_y)


def up_to_time(df: pd.DataFrame, t_now: float) -> pd.DataFrame:
    return df[df["time_gyr"] <= t_now + 1e-6]


# Animated 3D Interactive Orbits
if view_type == "3D Interactive Orbits":
    fig = go.Figure()

    fig.add_trace(
        go.Scatter3d(
            x=[0], y=[0], z=[0],
            mode="markers",
            name="MW Center",
            marker=dict(size=6, color="white", symbol="cross"),
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[-lim, lim],
            y=[-lim, lim],
            z=[-lim, lim],
            mode="markers",
            marker=dict(size=0.1, opacity=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    if show_mw_disk:
        theta = np.linspace(0, 2 * np.pi, 100)
        fig.add_trace(
            go.Scatter3d(
                x=15 * np.cos(theta),
                y=15 * np.sin(theta),
                z=np.zeros_like(theta),
                mode="lines",
                name="MW Disk (15 kpc)",
                line=dict(color="rgba(0, 210, 255, 0.7)", width=3),
            )
        )

    if show_full_guide:
        for name in active_sats:
            df = sliced_orbits[name]
            fig.add_trace(
                go.Scatter3d(
                    x=df["x"], y=df["y"], z=df["z"],
                    mode="lines",
                    legendgroup=name,
                    showlegend=False,
                    hoverinfo="skip",
                    opacity=0.22,
                    line=dict(color=color_map[name], width=1.5),
                )
            )

    anim_start = len(fig.data)
    t0 = frame_times[0]

    for name in active_sats:
        sub0 = up_to_time(sliced_orbits[name], t0)
        col = color_map[name]
        hx = [sub0["x"].iloc[-1]] if not sub0.empty else []
        hy = [sub0["y"].iloc[-1]] if not sub0.empty else []
        hz = [sub0["z"].iloc[-1]] if not sub0.empty else []
        ht = [sub0["time_gyr"].iloc[-1]] if not sub0.empty else []

        fig.add_trace(
            go.Scatter3d(
                x=sub0["x"], y=sub0["y"], z=sub0["z"],
                mode="lines",
                name=name,
                legendgroup=name,
                line=dict(color=col, width=3),
                customdata=sub0["time_gyr"],
                hovertemplate=(
                    f"<b>{name}</b><br>"
                    "t = %{customdata:.2f} Gyr<br>"
                    "X = %{x:.1f} kpc<br>Y = %{y:.1f} kpc<br>Z = %{z:.1f} kpc"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=hx, y=hy, z=hz,
                mode="markers",
                name=name,
                legendgroup=name,
                showlegend=False,
                customdata=ht,
                marker=dict(size=6, color=col, line=dict(color="white", width=1.5)),
                hovertemplate=(
                    f"<b>{name}</b><br>"
                    "t = %{customdata:.2f} Gyr<br>"
                    "X = %{x:.1f} kpc<br>Y = %{y:.1f} kpc<br>Z = %{z:.1f} kpc"
                    "<extra></extra>"
                ),
            )
        )

    anim_indices = list(range(anim_start, len(fig.data)))

    frames = []
    for fname, t_now in zip(frame_names, frame_times):
        frame_data = []
        for name in active_sats:
            sub = up_to_time(sliced_orbits[name], t_now)
            hx = [sub["x"].iloc[-1]] if not sub.empty else []
            hy = [sub["y"].iloc[-1]] if not sub.empty else []
            hz = [sub["z"].iloc[-1]] if not sub.empty else []
            ht = [sub["time_gyr"].iloc[-1]] if not sub.empty else []

            frame_data.append(
                go.Scatter3d(x=sub["x"], y=sub["y"], z=sub["z"], customdata=sub["time_gyr"])
            )
            frame_data.append(
                go.Scatter3d(x=hx, y=hy, z=hz, customdata=ht)
            )
        frames.append(go.Frame(data=frame_data, traces=anim_indices, name=fname))

    fig.frames = frames
    fig.update_layout(
        template="plotly_dark",
        height=560,
        margin=dict(l=0, r=0, t=95, b=10),
        uirevision="orbit_3d",
        updatemenus=updatemenus,
        sliders=sliders,
        scene=dict(
        xaxis=dict(title="X [kpc]", range=[-lim, lim], autorange=False),
        yaxis=dict(title="Y [kpc]", range=[-lim, lim], autorange=False),
        zaxis=dict(title="Z [kpc]", range=[-lim, lim], autorange=False),
        aspectmode="cube",
        uirevision="orbit_3d",
    ),
        legend=dict(title="Click legend to toggle"),
    )
    html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        auto_play=False,
        config={"responsive": True},
    )
    components.html(
        f"<div style='background-color:#111111;margin:0;padding:0;'>{html}</div>",
        height=580,
    )

# Animated 2D Projections (X–Y, Y–Z, X–Z)
elif view_type == "2D Projections (X–Y, Y–Z, X–Z)":
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("X–Y (face-on)", "Y–Z (edge-on)", "X–Z (edge-on)"),
    )
    pairs = [("x", "y"), ("y", "z"), ("x", "z")]

    for col_idx, (ax1, ax2) in enumerate(pairs, start=1):
        fig.add_trace(
            go.Scatter(
                x=[0], y=[0], mode="markers",
                marker=dict(color="white", symbol="cross", size=8),
                name="MW Center", showlegend=(col_idx == 1),
            ),
            row=1, col=col_idx,
        )
        if show_full_guide:
            for name in active_sats:
                df = sliced_orbits[name]
                fig.add_trace(
                    go.Scatter(
                        x=df[ax1], y=df[ax2], mode="lines",
                        legendgroup=name, showlegend=False,
                        hoverinfo="skip", opacity=0.22,
                        line=dict(color=color_map[name], width=1.2),
                    ),
                    row=1, col=col_idx,
                )

    anim_start = len(fig.data)
    t0 = frame_times[0]

    for col_idx, (ax1, ax2) in enumerate(pairs, start=1):
        for name in active_sats:
            sub0 = up_to_time(sliced_orbits[name], t0)
            col = color_map[name]
            h1 = [sub0[ax1].iloc[-1]] if not sub0.empty else []
            h2 = [sub0[ax2].iloc[-1]] if not sub0.empty else []

            fig.add_trace(
                go.Scatter(
                    x=sub0[ax1], y=sub0[ax2], mode="lines",
                    name=name, legendgroup=name, showlegend=(col_idx == 1),
                    line=dict(color=col, width=2),
                ),
                row=1, col=col_idx,
            )
            fig.add_trace(
                go.Scatter(
                    x=h1, y=h2, mode="markers",
                    legendgroup=name, showlegend=False,
                    marker=dict(color=col, size=8, line=dict(color="white", width=1.2)),
                ),
                row=1, col=col_idx,
            )

        fig.update_xaxes(
            title_text=f"{ax1.upper()} [kpc]", range=[-lim, lim], autorange=False, row=1, col=col_idx
        )
        fig.update_yaxes(
            title_text=f"{ax2.upper()} [kpc]",
            range=[-lim, lim],
            autorange=False,
            scaleanchor=f"x{col_idx if col_idx > 1 else ''}",
            scaleratio=1,
            row=1, col=col_idx,
        )

    anim_indices = list(range(anim_start, len(fig.data)))

    frames = []
    for fname, t_now in zip(frame_names, frame_times):
        frame_data = []
        for ax1, ax2 in pairs:
            for name in active_sats:
                sub = up_to_time(sliced_orbits[name], t_now)
                h1 = [sub[ax1].iloc[-1]] if not sub.empty else []
                h2 = [sub[ax2].iloc[-1]] if not sub.empty else []
                frame_data.append(go.Scatter(x=sub[ax1], y=sub[ax2]))
                frame_data.append(go.Scatter(x=h1, y=h2))
        frames.append(go.Frame(data=frame_data, traces=anim_indices, name=fname))

    fig.frames = frames
    fig.update_layout(
        template="plotly_dark",
        height=480,
        margin=dict(l=40, r=20, t=125, b=40),
        updatemenus=updatemenus,
        sliders=sliders,
    )
    st.plotly_chart(fig, width="stretch")

# Animated Distance vs. Time
else:
    fig = go.Figure()

    r_series = {
        name: np.sqrt(df["x"] ** 2 + df["y"] ** 2 + df["z"] ** 2)
        for name, df in sliced_orbits.items()
    }
    r_max = max(float(r.max()) for r in r_series.values())

    if show_full_guide:
        for name in active_sats:
            df = sliced_orbits[name]
            fig.add_trace(
                go.Scatter(
                    x=df["time_gyr"], y=r_series[name], mode="lines",
                    legendgroup=name, showlegend=False,
                    hoverinfo="skip", opacity=0.22,
                    line=dict(color=color_map[name], width=1.5),
                )
            )

    anim_start = len(fig.data)
    t0 = frame_times[0]

    for name in active_sats:
        df = sliced_orbits[name]
        mask0 = df["time_gyr"] <= t0 + 1e-6
        t_sub = df.loc[mask0, "time_gyr"]
        r_sub = r_series[name].loc[mask0]
        col = color_map[name]

        fig.add_trace(
            go.Scatter(
                x=t_sub, y=r_sub, mode="lines",
                name=name, legendgroup=name,
                line=dict(color=col, width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[t_sub.iloc[-1]] if len(t_sub) else [],
                y=[r_sub.iloc[-1]] if len(r_sub) else [],
                mode="markers",
                legendgroup=name, showlegend=False,
                marker=dict(color=col, size=8, line=dict(color="white", width=1.2)),
            )
        )

    anim_indices = list(range(anim_start, len(fig.data)))

    frames = []
    for fname, t_now in zip(frame_names, frame_times):
        frame_data = []
        for name in active_sats:
            df = sliced_orbits[name]
            mask = df["time_gyr"] <= t_now + 1e-6
            t_sub = df.loc[mask, "time_gyr"]
            r_sub = r_series[name].loc[mask]
            frame_data.append(go.Scatter(x=t_sub, y=r_sub))
            frame_data.append(
                go.Scatter(
                    x=[t_sub.iloc[-1]] if len(t_sub) else [],
                    y=[r_sub.iloc[-1]] if len(r_sub) else [],
                )
            )
        frames.append(go.Frame(data=frame_data, traces=anim_indices, name=fname))

    t_lo = float(frame_times[0])
    t_hi = float(frame_times[-1])
    if t_hi <= t_lo:
        t_hi = t_lo + 0.1

    fig.frames = frames
    fig.update_layout(
        template="plotly_dark",
        height=500,
        margin=dict(l=50, r=20, t=95, b=50),
        xaxis=dict(title="Time [Gyr]", range=[t_lo, t_hi], autorange=False),
        yaxis=dict(title="Galactocentric Distance r [kpc]", range=[0, r_max * 1.05], autorange=False),
        updatemenus=updatemenus,
        sliders=sliders,
    )
    st.plotly_chart(fig, width="stretch")