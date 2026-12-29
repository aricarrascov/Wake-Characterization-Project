import os
import re
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import streamlit as st
import io
import base64
import agama
from agama_BFEs import load_coef_from_h5, _materialize_to_shm_and_keep

agama.setUnits(mass=1, length=1, velocity=1)  # Msol, kpc, km/s
plt.style.use("dark_background")

st.title("MW-LMC Basis Function Expansion")

ORBIT_FILE = "datos/MW_LMC_orbits_iso.txt"
SIM_ID = 223
LMAX_FILE = 6
ALL_L = list(range(LMAX_FILE + 1))
GYR_TO_AGAMA = 1.0227

COMPONENTS = {
    "MW Halo":  (f"datos/MW.none_{LMAX_FILE}.coef_mult.h5",  "multipole", False),
    "MW Disk":  (f"datos/MW.none_{LMAX_FILE}.coef_cylsp.h5", "cylspline", False),
    "MW Bulge": (f"datos/MW.none_{LMAX_FILE}.coef_bulge.h5", "multipole", False),
    "LMC Halo": (f"datos/LMC.none_{LMAX_FILE}.coef_mult.h5", "multipole", True),
}

HARMONIC_COLORS = {
    0: "#e0e0e0",
    1: "#ff6b6b",
    2: "#4ecdc4",
    3: "#ffe66d",
    4: "#a29bfe",
    5: "#ff9f43",
    6: "#54a0ff",
}


def harmonic_cumulative_weights(selected_l: tuple[int, ...]) -> list[tuple[int, int]]:
    """Return minimal (order, sign) pairs such that sum_{l in S} f_l = sum sign * F_order."""
    s = set(selected_l)
    weights: list[tuple[int, int]] = []
    for k in range(max(s) + 1):
        w = (1 if k in s else 0) - (1 if (k + 1) in s else 0)
        if w != 0:
            weights.append((k, w))
    return weights


def is_contiguous(selected_l: tuple[int, ...]) -> bool:
    return len(selected_l) > 1 and selected_l == tuple(range(selected_l[0], selected_l[-1] + 1))


def format_l_selection(selected_l: tuple[int, ...]) -> str:
    if len(selected_l) == 1:
        return "l = 0 (monopole)" if selected_l[0] == 0 else f"Isolated l = {selected_l[0]}"
    if is_contiguous(selected_l):
        return f"l = {selected_l[0]}..{selected_l[-1]}"
    return "l = " + ", ".join(str(x) for x in selected_l)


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


def parse_multipole_phi_coefs(coef_string: str) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Parse the #Phi coefficient table from an Agama Multipole text block."""
    in_coefs = False
    col_l_indices: dict[int, list[int]] = {}
    radii: list[float] = []
    rows: list[list[float]] = []

    for line in coef_string.splitlines():
        stripped = line.strip()
        if not in_coefs:
            if stripped == "Coefficients":
                in_coefs = True
            continue

        if stripped.lower().startswith("#dphi"):
            break

        if stripped.startswith("#radius"):
            if rows:
                break
            headers = stripped.split()[1:]
            for idx, token in enumerate(headers):
                match = re.search(r"l=(\d+)", token)
                if match:
                    l_ord = int(match.group(1))
                    col_l_indices.setdefault(l_ord, []).append(idx)
            continue

        if stripped == "":
            if rows:
                break
            continue

        if stripped.startswith("#"):
            continue

        parts = stripped.split()
        radii.append(float(parts[0]))
        rows.append([float(x) for x in parts[1:]])

    radii_arr = np.asarray(radii, dtype=float)
    data = np.asarray(rows, dtype=float)
    if data.size == 0:
        return radii_arr, {}

    if not col_l_indices:
        n_cols = data.shape[1]
        l_ord = 0
        while l_ord * l_ord < n_cols:
            start = l_ord * l_ord
            end = min((l_ord + 1) ** 2, n_cols)
            col_l_indices[l_ord] = list(range(start, end))
            l_ord += 1

    coefs_by_l = {l_ord: data[:, idxs] for l_ord, idxs in col_l_indices.items()}
    return radii_arr, coefs_by_l


def parse_cylspline_phi_coefs(
    coef_string: str,
) -> tuple[np.ndarray, np.ndarray, dict[int, list[np.ndarray]]]:
    """Parse the #Phi coefficient blocks from an Agama CylSpline text block."""
    in_coefs = False
    current_m: int | None = None
    R_vals: list[float] = []
    z_vals_ref: list[float] = []
    current_z: list[float] = []
    current_rows: list[list[float]] = []
    blocks_by_abs_m: dict[int, list[np.ndarray]] = {}

    def flush_block():
        nonlocal current_m, current_z, current_rows, z_vals_ref
        if current_m is not None and current_rows:
            arr = np.asarray(current_rows, dtype=float)
            blocks_by_abs_m.setdefault(abs(current_m), []).append(arr)
            if not z_vals_ref:
                z_vals_ref = list(current_z)
        current_m = None
        current_z = []
        current_rows = []

    for line in coef_string.splitlines():
        stripped = line.strip()
        if not in_coefs:
            if stripped == "Coefficients":
                in_coefs = True
            continue

        if stripped.lower().startswith("#dphi"):
            flush_block()
            break

        if stripped == "":
            if current_rows:
                flush_block()
            continue

        parts = stripped.split()
        if len(parts) == 2 and parts[1] == "#m":
            flush_block()
            current_m = int(parts[0])
            continue

        if stripped.startswith("#"):
            if current_m is not None and not R_vals and len(parts) > 1:
                try:
                    R_vals = [float(x) for x in parts[1:]]
                except ValueError:
                    pass
            continue

        if current_m is not None:
            current_z.append(float(parts[0]))
            current_rows.append([float(x) for x in parts[1:]])

    flush_block()
    return (
        np.asarray(R_vals, dtype=float),
        np.asarray(z_vals_ref, dtype=float),
        blocks_by_abs_m,
    )


def density_colorbar_label(selected_l: tuple[int, ...]) -> str:
    if 0 in selected_l:
        return r"$\log_{10}(\rho)$ $[M_\odot\,\mathrm{kpc}^{-3}]$"
    if len(selected_l) == 1:
        return rf"$\rho_{{{selected_l[0]}}}$ $[M_\odot\,\mathrm{{kpc}}^{{-3}}]$"
    if is_contiguous(selected_l):
        return rf"$\sum_{{l={selected_l[0]}}}^{{{selected_l[-1]}}} \rho_l$ $[M_\odot\,\mathrm{{kpc}}^{{-3}}]$"
    if len(selected_l) <= 3:
        terms = " + ".join(rf"\rho_{{{x}}}" for x in selected_l)
        return rf"${terms}$ $[M_\odot\,\mathrm{{kpc}}^{{-3}}]$"
    joined = ",".join(str(x) for x in selected_l)
    return rf"$\sum_{{l={joined}}} \rho_l$ $[M_\odot\,\mathrm{{kpc}}^{{-3}}]$"


def amplitude_ylabel(
    quantity: str,
    normalize_by_l0: bool,
    is_cylspline_coef: bool = False,
) -> str:
    if quantity == "Coefficient Power":
        idx_sym = "|m|" if is_cylspline_coef else "l"
        if normalize_by_l0:
            return rf"$P_{{{idx_sym}}}^{{\mathrm{{coef}}}}\;/\;P_0^{{\mathrm{{coef}}}}$"
        return rf"$P_{{{idx_sym}}}^{{\mathrm{{coef}}}} = \sum c^2$ $[(\mathrm{{km/s}})^4]$"

    if normalize_by_l0:
        return {
            "Density": r"$P_l(\rho)\;/\;P_0(\rho)$",
            "Acceleration": r"$P_l(\mathbf{a})\;/\;P_0(\mathbf{a})$",
            "Potential": r"$P_l(\Phi)\;/\;P_0(\Phi)$",
        }[quantity]

    return {
        "Density": r"$P_l(\rho)$ $[M_\odot^2\,\mathrm{kpc}^{-6}]$",
        "Acceleration": r"$P_l(\mathbf{a})$ $[(\mathrm{km/s})^4\,\mathrm{kpc}^{-2}]$",
        "Potential": r"$P_l(\Phi)$ $[(\mathrm{km/s})^4]$",
    }[quantity]


def safe_abs_vmax(arr: np.ndarray) -> float:
    val = float(np.nanpercentile(np.abs(arr), 99.5))
    return val if (np.isfinite(val) and val > 0.0) else 1.0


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


@st.cache_data
def get_component_radial_bounds(comp_name: str) -> tuple[float, float]:
    """Return (r_min, r_max) [kpc] of the first snapshot's coefficient grid."""
    h5_path, kind, _ = COMPONENTS[comp_name]
    _, _, _, snap_groups = load_orbit_and_groups(
        ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
    )
    raw = load_coef_from_h5(h5_path, snap_groups[0])
    if kind == "multipole":
        radii, _ = parse_multipole_phi_coefs(raw)
        if radii.size > 0:
            return float(radii[0]), float(radii[-1])
    else:
        R_vals, _, _ = parse_cylspline_phi_coefs(raw)
        if R_vals.size > 0:
            return float(R_vals[0]), float(R_vals[-1])
    return 0.0, 500.0


@st.cache_data
def build_radial_sphere_quadrature(
    r_min: float,
    r_max: float,
    radial_weight: str,
    n_r: int = 16,
    n_theta: int = 14,
    n_phi: int = 28,
):
    """3-D quadrature nodes and normalized weights on a single shell (r_min == r_max)
    or spherical annulus [r_min, r_max] with volume (r^2 dr) or log-radial (d ln r) weighting.
    """
    mu, w_mu = np.polynomial.legendre.leggauss(n_theta)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - mu**2))
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)

    sin_th_2d, phi_2d = np.meshgrid(sin_theta, phi, indexing="ij")
    mu_2d = np.broadcast_to(mu[:, None], sin_th_2d.shape)

    unit_xyz = np.column_stack([
        (sin_th_2d * np.cos(phi_2d)).ravel(),
        (sin_th_2d * np.sin(phi_2d)).ravel(),
        mu_2d.ravel(),
    ])
    w_ang = np.repeat(w_mu / (2.0 * n_phi), n_phi)

    if r_max <= r_min:
        return r_min * unit_xyz, w_ang

    t_nodes, t_weights = np.polynomial.legendre.leggauss(n_r)
    u_lo, u_hi = np.log(r_min), np.log(r_max)
    u_nodes = 0.5 * (u_hi - u_lo) * t_nodes + 0.5 * (u_hi + u_lo)
    u_weights = 0.5 * (u_hi - u_lo) * t_weights
    radii = np.exp(u_nodes)

    if radial_weight.startswith("Volume"):
        r_weights = u_weights * (radii ** 3)
    else:
        r_weights = u_weights
    r_weights = r_weights / np.sum(r_weights)

    xyz = (radii[:, None, None] * unit_xyz[None, :, :]).reshape(-1, 3)
    weights = np.outer(r_weights, w_ang).ravel()
    return xyz, weights


def _eval_field(pot, xyz: np.ndarray, t_val: float, quantity: str) -> np.ndarray:
    if quantity == "Density":
        return pot.density(xyz, t=t_val)
    if quantity == "Acceleration":
        return pot.force(xyz, t=t_val)
    return pot.potential(xyz, t=t_val)


def _weighted_power(field: np.ndarray, weights: np.ndarray) -> float:
    sq = np.sum(field * field, axis=1) if field.ndim == 2 else (field * field)
    return float(max(0.0, float(np.dot(weights, sq))))


@st.cache_data(show_spinner="Computing harmonic power over time...", max_entries=24)
def compute_harmonic_power(
    selected_comps: tuple[str, ...],
    selected_l: tuple[int, ...],
    quantity: str,
    r_min: float,
    r_max: float,
    radial_weight: str,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Compute harmonic power P_l(t) for each l in `selected_l` plus monopole P_0(t)."""
    _, times_agama, _, _ = load_orbit_and_groups(
        ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
    )
    xyz, weights = build_radial_sphere_quadrature(r_min, r_max, radial_weight)

    needed_orders = {0}
    for l_ord in selected_l:
        needed_orders.add(l_ord)
        if l_ord > 0:
            needed_orders.add(l_ord - 1)
    needed_orders_sorted = sorted(needed_orders)

    pots = {
        ord_: build_combined_potential(list(selected_comps), ord_)
        for ord_ in needed_orders_sorted
    }

    n_snaps = len(times_agama)
    power = {l_ord: np.empty(n_snaps, dtype=float) for l_ord in selected_l}
    p0 = np.empty(n_snaps, dtype=float)

    for i, t_val in enumerate(times_agama):
        cum = {
            ord_: _eval_field(pots[ord_], xyz, t_val, quantity)
            for ord_ in needed_orders_sorted
        }
        p0[i] = _weighted_power(cum[0], weights)
        for l_ord in selected_l:
            if l_ord == 0:
                power[0][i] = p0[i]
            else:
                field_l = cum[l_ord] - cum[l_ord - 1]
                power[l_ord][i] = _weighted_power(field_l, weights)

    return power, p0


def _interp_multipole_row(radii: np.ndarray, cols: np.ndarray, radius_kpc: float) -> np.ndarray:
    """Interpolate Phi_{l,m}(r) along log(r) (or linear r if r=0 is in grid) at `radius_kpc`."""
    r_clamped = float(np.clip(radius_kpc, radii[0], radii[-1]))
    if radii[0] > 0.0 and r_clamped > 0.0:
        x_grid = np.log(radii)
        x_eval = np.log(r_clamped)
    else:
        x_grid = radii
        x_eval = r_clamped
    return np.array([np.interp(x_eval, x_grid, cols[:, j]) for j in range(cols.shape[1])])


@st.cache_data(show_spinner="Reading BFE coefficient power over time...", max_entries=24)
def compute_coefficient_power(
    comp_name: str,
    selected_l: tuple[int, ...],
    radial_mode: str,
    radius_kpc: float,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Compute raw BFE coefficient power P_l = sum c^2 directly from an HDF5 archive."""
    h5_path, kind, _ = COMPONENTS[comp_name]
    _, _, _, snap_groups = load_orbit_and_groups(
        ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
    )

    n_snaps = len(snap_groups)
    power = {ord_: np.zeros(n_snaps, dtype=float) for ord_ in selected_l}
    p0 = np.zeros(n_snaps, dtype=float)
    use_single_r = radial_mode == "Single shell radius"

    with h5py.File(h5_path, "r") as f:
        for i, grp in enumerate(snap_groups):
            raw = f[grp]["coefs"][()]
            coef_str = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)

            if kind == "multipole":
                radii, coefs_by_l = parse_multipole_phi_coefs(coef_str)
                if 0 in coefs_by_l and radii.size > 0:
                    c0 = (
                        _interp_multipole_row(radii, coefs_by_l[0], radius_kpc)
                        if use_single_r
                        else coefs_by_l[0]
                    )
                    p0[i] = float(np.sum(c0 * c0))

                for l_ord in selected_l:
                    if l_ord == 0:
                        power[0][i] = p0[i]
                    elif l_ord in coefs_by_l and radii.size > 0:
                        cl = (
                            _interp_multipole_row(radii, coefs_by_l[l_ord], radius_kpc)
                            if use_single_r
                            else coefs_by_l[l_ord]
                        )
                        power[l_ord][i] = float(np.sum(cl * cl))
            else:
                R_vals, z_vals, blocks_by_m = parse_cylspline_phi_coefs(coef_str)
                iz0 = int(np.argmin(np.abs(z_vals))) if z_vals.size > 0 else 0
                r_clamped = (
                    float(np.clip(radius_kpc, R_vals[0], R_vals[-1]))
                    if R_vals.size > 0
                    else 0.0
                )

                def _block_power(blocks: list[np.ndarray]) -> float:
                    total = 0.0
                    for arr in blocks:
                        if use_single_r and R_vals.size > 0:
                            val = float(np.interp(r_clamped, R_vals, arr[iz0, :]))
                            total += val * val
                        else:
                            total += float(np.sum(arr * arr))
                    return total

                if 0 in blocks_by_m:
                    p0[i] = _block_power(blocks_by_m[0])
                for m_ord in selected_l:
                    if m_ord == 0:
                        power[0][i] = p0[i]
                    elif m_ord in blocks_by_m:
                        power[m_ord][i] = _block_power(blocks_by_m[m_ord])

    return power, p0


def get_amplitude_series(
    selected_comps: tuple[str, ...],
    selected_l: tuple[int, ...],
    quantity: str,
    r_min: float,
    r_max: float,
    radial_weight: str,
    normalize_by_l0: bool,
    coef_comp: str,
    coef_radial_mode: str,
) -> dict[int, np.ndarray]:
    if quantity == "Coefficient Power":
        raw_power, p0 = compute_coefficient_power(
            coef_comp, selected_l, coef_radial_mode, r_min
        )
    else:
        raw_power, p0 = compute_harmonic_power(
            selected_comps, selected_l, quantity, r_min, r_max, radial_weight
        )
    if not normalize_by_l0:
        return raw_power
    safe_p0 = np.where(p0 > 0, p0, np.nan)
    return {l_ord: arr / safe_p0 for l_ord, arr in raw_power.items()}


def _init_amplitude_figure(
    time_gyr: np.ndarray,
    amp_series: dict[int, np.ndarray],
    quantity: str,
    r_min: float,
    r_max: float,
    radial_weight: str,
    normalize_by_l0: bool,
    log_y: bool,
    show_guide: bool,
    coef_comp: str,
    coef_radial_mode: str,
):
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)

    is_coef_mode = quantity == "Coefficient Power"
    is_cylspline_coef = is_coef_mode and (COMPONENTS[coef_comp][1] == "cylspline")
    order_prefix = "|m|" if is_cylspline_coef else "l"

    plot_series: dict[int, np.ndarray] = {}
    all_vals = []
    for l_ord, arr in amp_series.items():
        y = np.where(arr > 0, arr, np.nan) if log_y else arr
        plot_series[l_ord] = y
        finite = y[np.isfinite(y)]
        if finite.size > 0:
            all_vals.append(finite)

    use_log = log_y and len(all_vals) > 0

    lines, dots = [], []
    for l_ord, y in plot_series.items():
        col = HARMONIC_COLORS.get(l_ord, "#ffffff")
        if show_guide:
            ax.plot(time_gyr, y, color=col, lw=1.0, alpha=0.22, zorder=1)
        line, = ax.plot([], [], color=col, lw=2.0, label=f"{order_prefix} = {l_ord}", zorder=3)
        dot, = ax.plot(
            [], [], marker="o", markersize=6, ls="none",
            markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.9, zorder=4,
        )
        lines.append(line)
        dots.append(dot)

    cursor = ax.axvline(time_gyr[0], color="white", ls="--", lw=1.0, alpha=0.6, zorder=2)

    t_lo = float(time_gyr[0])
    t_hi = float(time_gyr[-1]) if time_gyr[-1] > time_gyr[0] else t_lo + 0.1
    ax.set_xlim(t_lo, t_hi)

    if len(all_vals) > 0:
        concat = np.concatenate(all_vals)
        y_min, y_max = float(np.min(concat)), float(np.max(concat))
        if use_log:
            ax.set_yscale("log")
            if y_min == y_max:
                ax.set_ylim(y_min * 0.5, y_max * 2.0)
            else:
                ax.set_ylim(y_min * 0.65, y_max * 1.55)
        else:
            if y_max <= 0:
                ax.set_ylim(0.0, 1.0)
            elif y_min == y_max:
                ax.set_ylim(0.0, y_max * 1.25)
            else:
                ax.set_ylim(0.0, y_max * 1.12)
    else:
        ax.set_ylim(0.0, 1.0)

    ax.grid(True, which="major", ls=":", alpha=0.25)
    ax.set_xlabel("Time [Gyr]")
    ax.set_ylabel(amplitude_ylabel(quantity, normalize_by_l0, is_cylspline_coef))

    idx_sym = "|m|" if is_cylspline_coef else "l"
    norm_tag = rf" (normalized to ${idx_sym} = 0$)" if normalize_by_l0 else ""

    if is_coef_mode:
        if coef_radial_mode == "Single shell radius":
            loc_tag = (
                f"at $R = {r_min:.0f}$ kpc, $z \\approx 0$"
                if is_cylspline_coef
                else f"at $r = {r_min:.0f}$ kpc"
            )
        else:
            loc_tag = "(summed over $R, z$ grid)" if is_cylspline_coef else "(summed over radial grid)"
        ax.set_title(f"{coef_comp} Coefficient Power $P_{{{idx_sym}}}$ {loc_tag}{norm_tag}")
    else:
        if r_max <= r_min:
            loc_tag = f"at $r = {r_min:.0f}$ kpc"
        else:
            w_tag = "volume-weighted" if radial_weight.startswith("Volume") else "log-radial"
            loc_tag = f"($r = {r_min:.0f}$–${r_max:.0f}$ kpc, {w_tag})"
        ax.set_title(f"Harmonic {quantity} Power $P_l$ {loc_tag}{norm_tag}")

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        fontsize=9,
    )
    return fig, plot_series, lines, dots, cursor


def _update_amplitude_artists(time_gyr, plot_series, lines, dots, cursor, idx: int):
    t_sub = time_gyr[: idx + 1]
    t_now = time_gyr[idx]
    for y_arr, line, dot in zip(plot_series.values(), lines, dots):
        line.set_data(t_sub, y_arr[: idx + 1])
        dot.set_data([t_now], [y_arr[idx]])
    cursor.set_xdata([t_now, t_now])


@st.cache_data(show_spinner=False, max_entries=120)
def render_amplitude_frame_png(
    selected_comps: tuple[str, ...],
    selected_l: tuple[int, ...],
    snap_idx: int,
    quantity: str,
    r_min: float,
    r_max: float,
    radial_weight: str,
    normalize_by_l0: bool,
    log_y: bool,
    show_guide: bool,
    coef_comp: str,
    coef_radial_mode: str,
) -> bytes:
    time_gyr, _, _, _ = load_orbit_and_groups(
        ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
    )
    amp_series = get_amplitude_series(
        selected_comps, selected_l, quantity, r_min, r_max, radial_weight,
        normalize_by_l0, coef_comp, coef_radial_mode,
    )
    fig, plot_series, lines, dots, cursor = _init_amplitude_figure(
        time_gyr, amp_series, quantity, r_min, r_max, radial_weight,
        normalize_by_l0, log_y, show_guide, coef_comp, coef_radial_mode,
    )
    _update_amplitude_artists(time_gyr, plot_series, lines, dots, cursor, snap_idx)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner="Pre-rendering amplitude frames...", max_entries=8)
def precompute_amplitude_frames(
    selected_comps: tuple[str, ...],
    selected_l: tuple[int, ...],
    snap_step: int,
    quantity: str,
    r_min: float,
    r_max: float,
    radial_weight: str,
    normalize_by_l0: bool,
    log_y: bool,
    show_guide: bool,
    coef_comp: str,
    coef_radial_mode: str,
) -> dict[int, bytes]:
    time_gyr, _, _, _ = load_orbit_and_groups(
        ORBIT_FILE, SIM_ID, COMPONENTS["MW Halo"][0]
    )
    amp_series = get_amplitude_series(
        selected_comps, selected_l, quantity, r_min, r_max, radial_weight,
        normalize_by_l0, coef_comp, coef_radial_mode,
    )
    fig, plot_series, lines, dots, cursor = _init_amplitude_figure(
        time_gyr, amp_series, quantity, r_min, r_max, radial_weight,
        normalize_by_l0, log_y, show_guide, coef_comp, coef_radial_mode,
    )

    indices = list(range(0, len(time_gyr), snap_step))
    frames: dict[int, bytes] = {}
    for idx in indices:
        _update_amplitude_artists(time_gyr, plot_series, lines, dots, cursor, idx)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor())
        frames[idx] = buf.getvalue()

    plt.close(fig)
    return frames


@st.cache_data(show_spinner=False, max_entries=120)
def render_frame_png(
    selected_comps: tuple[str, ...],
    selected_l: tuple[int, ...],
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
    log_acc, den, mode_label, is_signed = evaluate_snapshot(
        list(selected_comps), selected_l, times_agama[snap_idx], xyz, n_grid
    )

    fig, ax = plt.subplots(
        1, 2, figsize=(11, 4.8), sharex=True, sharey=True, constrained_layout=True
    )
    extent = [grid[0], grid[-1], grid[0], grid[-1]]

    if locked_limits is not None:
        vmin_a, vmax_a, vmin_d, vmax_d = locked_limits
    else:
        vmin_a, vmax_a = np.nanpercentile(log_acc, [2, 99.5])
        if is_signed:
            vmax_d = safe_abs_vmax(den)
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

    if is_signed:
        norm_d = SymLogNorm(linthresh=vmax_d * 1e-3, vmin=vmin_d, vmax=vmax_d)
        im1 = ax[1].imshow(den, origin="lower", extent=extent, cmap="RdBu_r", norm=norm_d)
    else:
        log_den = np.log10(np.where(den > 0, den, np.nan))
        im1 = ax[1].imshow(
            log_den, origin="lower", extent=extent, cmap="cubehelix", vmin=vmin_d, vmax=vmax_d
        )
    cb1 = fig.colorbar(im1, ax=ax[1], shrink=0.88, pad=0.02)
    cb1.set_label(density_colorbar_label(selected_l))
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
    selected_l: tuple[int, ...],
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

    log_acc0, den0, mode_label, is_signed = evaluate_snapshot(
        list(selected_comps), selected_l, times_agama[indices[0]], xyz, n_grid
    )

    if locked_limits is not None:
        vmin_a, vmax_a, vmin_d, vmax_d = locked_limits
    else:
        vmin_a, vmax_a = np.nanpercentile(log_acc0, [2, 99.5])
        if is_signed:
            vmax_d = safe_abs_vmax(den0)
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

    if is_signed:
        norm_d = SymLogNorm(linthresh=vmax_d * 1e-3, vmin=vmin_d, vmax=vmax_d)
        im1 = ax[1].imshow(den0, origin="lower", extent=extent, cmap="RdBu_r", norm=norm_d)
    else:
        log_den0 = np.log10(np.where(den0 > 0, den0, np.nan))
        im1 = ax[1].imshow(
            log_den0, origin="lower", extent=extent, cmap="cubehelix", vmin=vmin_d, vmax=vmax_d
        )
    cb1 = fig.colorbar(im1, ax=ax[1], shrink=0.88, pad=0.02)
    cb1.set_label(density_colorbar_label(selected_l))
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
                list(selected_comps), selected_l, times_agama[idx], xyz, n_grid
            )

        im0.set_data(log_acc)
        if is_signed:
            im1.set_data(den)
        else:
            im1.set_data(np.log10(np.where(den > 0, den, np.nan)))

        if locked_limits is None:
            va_lo, va_hi = np.nanpercentile(log_acc, [2, 99.5])
            im0.set_clim(va_lo, va_hi)
            if is_signed:
                vd_hi = safe_abs_vmax(den)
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
        fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor())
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
    selected_l: tuple[int, ...],
    t_val: float,
    xyz: np.ndarray,
    n_grid: int,
):
    is_signed = 0 not in selected_l
    den_flat = np.zeros(xyz.shape[0], dtype=float)
    acc_vec = np.zeros((xyz.shape[0], 3), dtype=float)

    for order, sign in harmonic_cumulative_weights(selected_l):
        pot = build_combined_potential(selected_comps, order)
        den_flat += sign * pot.density(xyz, t=t_val)
        acc_vec += sign * pot.force(xyz, t=t_val)

    den = den_flat.reshape(n_grid, n_grid).T
    mode_label = format_l_selection(selected_l)

    acc_mag = np.linalg.norm(acc_vec, axis=1).reshape(n_grid, n_grid).T
    log_acc = np.log10(np.where(acc_mag > 0, acc_mag, np.nan))
    return log_acc, den, mode_label, is_signed


@st.cache_data(show_spinner=False)
def get_locked_color_limits(
    selected_comps: tuple[str, ...],
    selected_l: tuple[int, ...],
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
    is_signed = 0 not in selected_l

    for idx in sample_idxs:
        log_acc, den, _, _ = evaluate_snapshot(
            list(selected_comps), selected_l, times_agama_arr[idx], xyz, n_grid
        )
        acc_samples.append(log_acc)
        den_samples.append(den if is_signed else np.log10(np.where(den > 0, den, np.nan)))

    vmin_a, vmax_a = np.nanpercentile(np.concatenate(acc_samples), [2, 99.5])
    if is_signed:
        vmax_d = safe_abs_vmax(np.concatenate(den_samples))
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
if "selected_l" not in st.session_state:
    st.session_state.selected_l = list(ALL_L)


def start_playing():
    st.session_state.playing = True


def stop_playing():
    st.session_state.playing = False


def reset_playback():
    st.session_state.playing = False
    st.session_state.snap_idx = 0


def set_selected_l(values: list[int]):
    st.session_state.selected_l = list(values)


# Sidebar controls
with st.sidebar:
    st.header("Playback")
    c1, c2, c3 = st.columns(3)
    c1.button("Play", on_click=start_playing, disabled=st.session_state.playing, width="stretch")
    c2.button("Pause", on_click=stop_playing, disabled=not st.session_state.playing, width="stretch")
    c3.button("Reset", on_click=reset_playback, width="stretch")

    frame_delay = st.slider("Seconds per frame", 0.2, 1.0, 0.35, step=0.05)
    snap_step = st.slider("Snapshot step", 1, 5, 1, step=1)
    lock_scale = st.checkbox("Lock color scale across time", value=True)

    st.header("Harmonic Controls")
    st.caption(r"Toggle any combination of spherical harmonics $l \in \{0, \dots, 6\}$.")
    selected_l_raw = st.pills(
        "Active harmonics l",
        options=ALL_L,
        selection_mode="multi",
        key="selected_l",
    )
    p1, p2, p3 = st.columns(3)
    p1.button("All", on_click=set_selected_l, args=(ALL_L,), width="stretch")
    p2.button("1–6", on_click=set_selected_l, args=(ALL_L[1:],), width="stretch")
    p3.button("Clear", on_click=set_selected_l, args=([],), width="stretch")

    selected_l = tuple(sorted(selected_l_raw or []))
    if not selected_l:
        st.caption("No harmonics selected.")
    elif len(selected_l) == 1:
        if selected_l[0] == 0:
            st.caption("Isolated harmonic **l = 0** (monopole).")
        else:
            st.caption(f"Isolated harmonic **l = {selected_l[0]}** (signed density scale).")
    elif 0 in selected_l:
        st.caption(f"Active harmonics: **{format_l_selection(selected_l)}**.")
    else:
        st.caption(
            f"Perturbation sum **{format_l_selection(selected_l)}** "
            "(monopole excluded; signed density scale)."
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

    st.header("Harmonic Amplitude Plot")
    show_amp_plot = st.checkbox("Show harmonic amplitude vs. time", value=True)
    if show_amp_plot:
        amp_quantity = st.selectbox(
            "Amplitude quantity",
            ["Coefficient Power", "Density", "Acceleration", "Potential"],
            index=0,
        )

        if amp_quantity == "Coefficient Power":
            amp_coef_comp = st.selectbox(
                "Coefficient component",
                options=list(COMPONENTS.keys()),
                index=0,
            )
            amp_coef_radial_mode = st.radio(
                "Radial aggregation",
                ["All radial nodes", "Single shell radius"],
                index=0,
            )
            amp_radial_weight = ""
            if amp_coef_radial_mode == "Single shell radius":
                amp_r_single = st.slider(
                    "Evaluation shell radius r [kpc]",
                    min_value=10,
                    max_value=300,
                    value=50,
                    step=10,
                )
                amp_r_min = float(amp_r_single)
                amp_r_max = float(amp_r_single)
                r_lo, r_hi = get_component_radial_bounds(amp_coef_comp)
                if amp_r_single < r_lo or amp_r_single > r_hi:
                    st.caption(
                        f"Note: {amp_coef_comp} grid spans {r_lo:.1f}–{r_hi:.1f} kpc; "
                        f"radius clamped to boundary."
                    )
            else:
                amp_r_min = 0.0
                amp_r_max = 0.0
        else:
            amp_coef_comp = ""
            amp_coef_radial_mode = ""
            r_min_sel, r_max_sel = st.slider(
                "Evaluation radius range r [kpc]",
                min_value=10,
                max_value=300,
                value=(30, 150),
                step=10,
                help="Drag both ends to the same value to evaluate on a single spherical shell.",
            )
            amp_r_min = float(r_min_sel)
            amp_r_max = float(r_max_sel)
            if r_min_sel == r_max_sel:
                st.caption(f"Single spherical shell at **r = {r_min_sel} kpc**.")
                amp_radial_weight = "Single shell"
            else:
                amp_radial_weight = st.radio(
                    "Radial weighting",
                    ["Volume-weighted (r² dr)", "Log-radial (d ln r)"],
                    index=0,
                )

        amp_normalize = st.checkbox(
            r"Normalize by monopole ($P_l / P_0$)",
            value=False,
            key="amp_normalize",
        )
        amp_log_y = st.checkbox("Logarithmic y-axis", value=True)
        amp_show_guide = st.checkbox("Show faint full trajectory", value=True)
    else:
        amp_quantity = "Coefficient Power"
        amp_r_min = 0.0
        amp_r_max = 0.0
        amp_radial_weight = ""
        amp_normalize = False
        amp_log_y = True
        amp_show_guide = True
        amp_coef_comp = "MW Halo"
        amp_coef_radial_mode = "All radial nodes"

if not selected_l:
    st.warning("Select at least one harmonic order l in the sidebar.")
    st.stop()

if not selected_comps:
    st.warning("Select at least one galactic component in the sidebar.")
    st.stop()

if lock_scale:
    locked_limits = get_locked_color_limits(
        tuple(selected_comps), selected_l, plane, slice_offset, box_half, n_grid
    )
else:
    locked_limits = None

run_every = frame_delay if st.session_state.playing else None


@st.fragment(run_every=run_every)
def render_live_plots():
    if st.session_state.playing:
        frames = precompute_frames(
            tuple(selected_comps), selected_l, snap_step,
            plane, slice_offset, box_half, n_grid, show_orbit, locked_limits,
        )
        if show_amp_plot:
            amp_frames = precompute_amplitude_frames(
                tuple(selected_comps), selected_l, snap_step,
                amp_quantity, amp_r_min, amp_r_max, amp_radial_weight,
                amp_normalize, amp_log_y, amp_show_guide,
                amp_coef_comp, amp_coef_radial_mode,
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
            tuple(selected_comps), selected_l, snap_idx,
            plane, slice_offset, box_half, n_grid, show_orbit, locked_limits,
        )

    b64 = base64.b64encode(png_bytes).decode("ascii")
    st.markdown(
        f'<img src="data:image/png;base64,{b64}" style="width:100%; display:block; background:#0e1117;" />',
        unsafe_allow_html=True,
    )

    if show_amp_plot:
        if st.session_state.playing:
            amp_png = amp_frames[snap_idx]
        else:
            amp_png = render_amplitude_frame_png(
                tuple(selected_comps), selected_l, snap_idx,
                amp_quantity, amp_r_min, amp_r_max, amp_radial_weight,
                amp_normalize, amp_log_y, amp_show_guide,
                amp_coef_comp, amp_coef_radial_mode,
            )
        amp_b64 = base64.b64encode(amp_png).decode("ascii")
        st.markdown(
            f'<img src="data:image/png;base64,{amp_b64}" style="width:100%; display:block; background:#0e1117; margin-top:8px;" />',
            unsafe_allow_html=True,
        )


render_live_plots()