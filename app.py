"""
Porosity & Permeability Virtual Core Lab
----------------------------------------
Applied Petroleum Engineering practical demonstration.

Module 1  Porosity (core-sample method)      Vb, Vg, Vp, total / effective porosity
Module 2  Permeability (Darcy's law)          liquid & gas, multi-rate test, Klinkenberg
Module 3  Reservoir quality                   k-phi cross-plot, Kozeny-Carman, RQI

Run:  streamlit run app.py
"""

import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from scipy.ndimage import gaussian_filter, label

# --------------------------------------------------------------------------- #
# Constants & palette
# --------------------------------------------------------------------------- #
DARCY_TO_CM2 = 9.869233e-9       # 1 darcy in cm^2
PSI_PER_ATM = 14.696

INK = "#16222B"        # core-barrel steel
SAND = "#C79B5A"       # sandstone grain
SAND_DARK = "#8F6A35"
PORE = "#1F7FA8"       # water-filled pore
ISOLATED = "#27404D"   # isolated (sealed) pore
OIL = "#B3472A"
MIST = "#EEF2F3"

st.set_page_config(
    page_title="Virtual Core Lab | Porosity & Permeability",
    page_icon="🪨",
    layout="wide",
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&family=Source+Serif+4:wght@400;600&display=swap');
    html, body, [class*="css"] {{ font-family: 'Source Serif 4', Georgia, serif; }}
    h1, h2, h3, h4, .stTabs [data-baseweb="tab"] {{ font-family: 'Sora', sans-serif !important; letter-spacing: -0.01em; }}
    .hero {{
        background: linear-gradient(90deg, {INK} 0%, {INK} 62%, #2a4a5a 100%);
        color: #fff; padding: 1.6rem 1.8rem; border-radius: 6px; margin-bottom: 1rem;
        border-left: 10px solid {SAND};
    }}
    .hero h1 {{ color: #fff; margin: 0 0 .3rem 0; font-size: 1.9rem; }}
    .hero p {{ margin: 0; color: #cfdbe0; max-width: 60rem; }}
    .result {{
        background: {MIST}; border-left: 6px solid {PORE}; padding: .8rem 1rem; border-radius: 4px;
    }}
    .result .big {{ font-family: 'Sora', sans-serif; font-size: 2.1rem; font-weight: 700; color: {INK}; line-height: 1.1; }}
    .result .lbl {{ color: #4b5d68; font-size: .9rem; }}
    .badge {{
        display: inline-block; padding: .25rem .7rem; border-radius: 3px; color: #fff;
        font-family: 'Sora', sans-serif; font-weight: 600; font-size: .9rem;
    }}
    .stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Engineering functions
# --------------------------------------------------------------------------- #
def bulk_volume(d_cm: float, l_cm: float) -> float:
    """Vb = pi * D^2 / 4 * L   (cm^3)"""
    return math.pi * d_cm ** 2 / 4.0 * l_cm


def area_cm2(d_cm: float) -> float:
    return math.pi * d_cm ** 2 / 4.0


def total_porosity(vp: float, vb: float) -> float:
    """phi = Vp / Vb * 100  (%)"""
    return vp / vb * 100.0


def grain_volume_from_pore(vb: float, vp: float) -> float:
    """Vg = Vb - Vp"""
    return vb - vp


def classify_porosity(phi_pct: float):
    if phi_pct < 10:
        return "Low", "#B3472A"
    if phi_pct < 15:
        return "Moderate", "#C98A1B"
    if phi_pct < 20:
        return "Good", "#3F8F5B"
    return "Excellent", "#1F7FA8"


def classify_permeability(k_md: float):
    if k_md < 1:
        return "Tight", "#B3472A"
    if k_md < 15:
        return "Poor to fair", "#C98A1B"
    if k_md < 50:
        return "Moderate", "#A8A32A"
    if k_md < 250:
        return "Good", "#3F8F5B"
    if k_md < 1000:
        return "Very good", "#2C7F8F"
    return "Excellent", "#1F7FA8"


def darcy_liquid(q, mu, length, area, dp_atm):
    """Linear incompressible flow.  k [darcy] = q mu L / (A dP)
    q cm3/s, mu cP, L cm, A cm2, dP atm."""
    return q * mu * length / (area * dp_atm)


def darcy_gas(q_b, p_b, mu, length, area, p1, p2):
    """Linear gas flow with q_b measured at base pressure p_b (atm).
    k [darcy] = 2 q_b p_b mu L / (A (p1^2 - p2^2))"""
    return 2.0 * q_b * p_b * mu * length / (area * (p1 ** 2 - p2 ** 2))


def rqi(k_md: float, phi_frac: float) -> float:
    """Reservoir Quality Index [micron] = 0.0314 sqrt(k/phi)  (k in mD)."""
    return 0.0314 * math.sqrt(k_md / phi_frac)


def kozeny_carman_darcy(phi_frac, grain_d_micron):
    """k = phi^3 d^2 / (180 (1-phi)^2), spherical grains. Returns darcy."""
    d_cm = grain_d_micron * 1e-4
    k_cm2 = phi_frac ** 3 * d_cm ** 2 / (180.0 * (1.0 - phi_frac) ** 2)
    return k_cm2 / DARCY_TO_CM2


# --------------------------------------------------------------------------- #
# Visualisation helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def rock_texture(phi_pct: float, isolated_share: float, seed: int = 7, n: int = 260):
    """Procedural thin-section.  A smoothed random field is thresholded at the
    porosity quantile, so the pore-area fraction equals the input porosity."""
    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.standard_normal((n, n)), sigma=4.2)
    thr = np.quantile(field, np.clip(phi_pct / 100.0, 0, 1))
    pore = field < thr

    # Colour the grains with a second, finer noise to suggest mineral texture.
    tex = gaussian_filter(rng.standard_normal((n, n)), sigma=1.2)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    img = np.zeros((n, n, 3))
    base = np.array(matplotlib_rgb(SAND))
    dark = np.array(matplotlib_rgb(SAND_DARK))
    img[:] = base * (1 - tex[..., None] * 0.55) + dark * (tex[..., None] * 0.55)

    labels, count = label(pore)
    iso_mask = np.zeros_like(pore)
    if count and isolated_share > 0:
        sizes = np.bincount(labels.ravel())[1:]
        order = np.random.default_rng(seed + 1).permutation(count)
        target = isolated_share * pore.sum()
        acc = 0
        for idx in order:
            if acc >= target:
                break
            iso_mask |= labels == (idx + 1)
            acc += sizes[idx]
    img[pore & ~iso_mask] = matplotlib_rgb(PORE)
    img[iso_mask] = matplotlib_rgb(ISOLATED)
    return img, float(pore.mean() * 100)


def matplotlib_rgb(hex_color: str):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def plot_rock(phi_pct, iso_share):
    img, realised = rock_texture(round(phi_pct, 2), round(iso_share, 3))
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(INK)
        s.set_linewidth(2)
    ax.set_title(f"Thin-section model  |  pore area {realised:.1f} %", fontsize=10, color=INK)
    from matplotlib.patches import Patch
    ax.legend(
        handles=[Patch(color=SAND, label="Solid grains"),
                 Patch(color=PORE, label="Connected pores"),
                 Patch(color=ISOLATED, label="Isolated pores")],
        loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=8,
    )
    fig.tight_layout()
    return fig


def porosity_gauge(phi_pct):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=phi_pct,
        number={"suffix": " %", "valueformat": ".2f"},
        gauge={
            "axis": {"range": [0, 40]},
            "bar": {"color": INK, "thickness": 0.25},
            "steps": [
                {"range": [0, 10], "color": "#E6B8A9"},
                {"range": [10, 15], "color": "#EBD29B"},
                {"range": [15, 20], "color": "#B9DCC4"},
                {"range": [20, 40], "color": "#A9D0E3"},
            ],
        },
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=10))
    return fig


def core_plug_figure(d_cm, l_cm, phi_pct):
    """Side view of the plug, shaded by porosity, with dimensions."""
    fig, ax = plt.subplots(figsize=(6, 2.6))
    shade = np.clip(phi_pct / 35.0, 0, 1)
    c0, c1 = np.array(matplotlib_rgb(SAND_DARK)), np.array(matplotlib_rgb(PORE))
    colour = c0 * (1 - shade) + c1 * shade * 0.8 + np.array(matplotlib_rgb(SAND)) * shade * 0.2
    ratio = l_cm / max(d_cm, 1e-6)
    h = 1.0
    w = min(max(ratio, 0.8), 4.5)
    ax.add_patch(plt.Rectangle((0, 0), w, h, fc=colour, ec=INK, lw=2))
    rng = np.random.default_rng(3)
    pts = int(phi_pct * 6)
    ax.scatter(rng.uniform(0.03, w - 0.03, pts), rng.uniform(0.04, h - 0.04, pts),
               s=6, c=PORE, alpha=0.9, linewidths=0)
    ax.annotate("", xy=(0, -0.18), xytext=(w, -0.18), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(w / 2, -0.38, f"L = {l_cm:.2f} cm", ha="center", color=INK, fontsize=9)
    ax.annotate("", xy=(w + 0.12, 0), xytext=(w + 0.12, h), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(w + 0.2, h / 2, f"D = {d_cm:.2f} cm", va="center", color=INK, fontsize=9)
    ax.set_xlim(-0.1, w + 1.2)
    ax.set_ylim(-0.6, h + 0.15)
    ax.axis("off")
    fig.tight_layout()
    return fig


def flow_schematic(p1, p2, q, kind):
    fig, ax = plt.subplots(figsize=(7, 2.3))
    ax.add_patch(plt.Rectangle((2, 0.2), 3, 1.0, fc=SAND, ec=INK, lw=2))
    ax.add_patch(plt.Rectangle((0.6, 0.45), 1.4, 0.5, fc="#cfd8dc", ec=INK))
    ax.add_patch(plt.Rectangle((5, 0.45), 1.4, 0.5, fc="#cfd8dc", ec=INK))
    ax.annotate("", xy=(2.9, 0.7), xytext=(2.1, 0.7), arrowprops=dict(arrowstyle="->", color=OIL, lw=2))
    ax.annotate("", xy=(4.9, 0.7), xytext=(4.1, 0.7), arrowprops=dict(arrowstyle="->", color=OIL, lw=2))
    ax.text(1.3, 1.1, f"P1 = {p1:.2f} atm", ha="center", color=INK, fontsize=9)
    ax.text(5.7, 1.1, f"P2 = {p2:.2f} atm", ha="center", color=INK, fontsize=9)
    ax.text(3.5, -0.1, f"{kind} flow, q = {q:g} cm³/s", ha="center", color=INK, fontsize=9)
    ax.set_xlim(0.4, 6.6)
    ax.set_ylim(-0.3, 1.5)
    ax.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Header + sidebar (shared core-plug dimensions)
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero">
      <h1>Virtual Core Lab: porosity and permeability</h1>
      <p>Measure a reservoir core plug the way a core-analysis laboratory does. Enter plug
      dimensions and measured volumes, run a Darcy flow test, then combine both results to judge reservoir quality.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Core plug")
    st.caption("Shared by all modules.")
    D = st.number_input("Diameter, D (cm)", min_value=0.5, max_value=15.0, value=3.81, step=0.01, format="%.2f")
    L = st.number_input("Length, L (cm)", min_value=0.5, max_value=30.0, value=7.00, step=0.01, format="%.2f")
    Vb = bulk_volume(D, L)
    A = area_cm2(D)
    st.metric("Bulk volume, Vb", f"{Vb:.2f} cm³")
    st.metric("Cross-section area, A", f"{A:.2f} cm²")
    st.divider()
    st.caption("1 darcy = 1000 mD = 9.869×10⁻⁹ cm². 1 atm = 14.696 psi.")

tab_theory, tab_phi, tab_k, tab_rq = st.tabs(
    ["Theory", "1. Porosity", "2. Permeability", "3. Reservoir quality"]
)

# --------------------------------------------------------------------------- #
# Theory
# --------------------------------------------------------------------------- #
with tab_theory:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Porosity")
        st.markdown("Porosity is the fraction of rock volume that can store fluid.")
        st.latex(r"V_b=\frac{\pi D^2}{4}L \qquad V_g=V_b-V_p")
        st.latex(r"\phi_{total}=\frac{V_p}{V_b}\times100 \qquad \phi_{eff}=\frac{V_{p,connected}}{V_b}\times100")
        st.markdown(
            "- **Total porosity** counts every pore.\n"
            "- **Effective porosity** counts only interconnected pores. It is the value that matters for recovery."
        )
    with c2:
        st.subheader("Permeability")
        st.markdown("Permeability is the ability of the rock to transmit fluid. Darcy's law for linear flow:")
        st.latex(r"q=\frac{kA}{\mu}\frac{\Delta P}{L}\;\Rightarrow\; k=\frac{q\,\mu\,L}{A\,\Delta P}")
        st.markdown("For gas, flow rate changes along the plug, so the pressure-squared form is used:")
        st.latex(r"k_g=\frac{2\,q_b\,P_b\,\mu\,L}{A\,(P_1^2-P_2^2)}")
        st.markdown("Gas slippage makes apparent permeability depend on pressure (Klinkenberg):")
        st.latex(r"k_g=k_\infty\left(1+\frac{b}{\bar P}\right)")
    st.info("Units in this app: q in cm³/s, μ in cP, L in cm, A in cm², pressure in atm, result in darcy. "
            "Darcy's law assumes steady, laminar, single-phase flow with no rock-fluid reaction.")

# --------------------------------------------------------------------------- #
# Module 1: Porosity
# --------------------------------------------------------------------------- #
with tab_phi:
    st.subheader("Module 1: porosity from core volumes")
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.markdown("**Laboratory measurements**")
        Vg_in = st.number_input("Grain volume, Vg (cm³)", min_value=0.1, value=65.70, step=0.1, format="%.2f",
                                help="Measured, for example by Boyle's-law helium porosimeter on the crushed or whole plug.")
        Vp_in = st.number_input("Pore volume, Vp (cm³)", min_value=0.0, value=14.00, step=0.1, format="%.2f",
                                help="Measured, for example by liquid saturation weight gain.")
        iso_vol = st.number_input("Isolated pore volume (cm³)", min_value=0.0, value=1.00, step=0.1, format="%.2f",
                                  help="Pore volume not connected to the plug surface. Set 0 if all pores are connected.")

        errors = []
        if Vp_in > Vb:
            errors.append(f"Pore volume ({Vp_in:.2f} cm³) is larger than the bulk volume ({Vb:.2f} cm³). Reduce Vp or enlarge the plug.")
        if Vg_in > Vb:
            errors.append(f"Grain volume ({Vg_in:.2f} cm³) is larger than the bulk volume ({Vb:.2f} cm³).")
        if iso_vol > Vp_in:
            errors.append("Isolated pore volume cannot exceed the total pore volume.")
        for e in errors:
            st.error(e)

    if errors:
        st.stop()

    Vg_calc = grain_volume_from_pore(Vb, Vp_in)
    phi_t = total_porosity(Vp_in, Vb)
    phi_from_grain = (Vb - Vg_in) / Vb * 100
    Vp_conn = Vp_in - iso_vol
    phi_e = total_porosity(Vp_conn, Vb)
    iso_share = iso_vol / Vp_in if Vp_in > 0 else 0.0
    label_cls, colour_cls = classify_porosity(phi_e)
    mismatch = abs(Vg_calc - Vg_in)

    with left:
        st.markdown(
            f"""
            <div class="result">
              <div class="lbl">Total porosity</div><div class="big">{phi_t:.2f} %</div>
              <div class="lbl" style="margin-top:.5rem">Effective porosity</div><div class="big">{phi_e:.2f} %</div>
              <div style="margin-top:.7rem"><span class="badge" style="background:{colour_cls}">{label_cls} reservoir porosity</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if mismatch > 0.05 * Vb:
            st.warning(f"Measured Vg ({Vg_in:.2f}) and Vb − Vp ({Vg_calc:.2f}) differ by {mismatch:.2f} cm³ "
                       "(more than 5 % of Vb). Re-check the measurements.")
        else:
            st.success(f"Volumes are consistent: Vb − Vp = {Vg_calc:.2f} cm³ against measured Vg = {Vg_in:.2f} cm³.")

    with right:
        st.pyplot(plot_rock(phi_e + iso_vol / Vb * 100, iso_share), width="content")

    st.markdown("---")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Bulk volume, Vb", f"{Vb:.2f} cm³")
    m2.metric("Grain volume, Vg", f"{Vg_calc:.2f} cm³")
    m3.metric("Pore volume, Vp", f"{Vp_in:.2f} cm³")
    m4.metric("Connected Vp", f"{Vp_conn:.2f} cm³")
    m5.metric("Check: Vg from (Vb − Vp)", f"{Vg_calc:.2f} cm³", delta=f"{Vg_calc - Vg_in:+.2f} vs measured")

    g1, g2, g3 = st.columns([1, 1, 1.1])
    with g1:
        st.plotly_chart(porosity_gauge(phi_t), width="stretch")
        st.caption("Gauge shows total porosity. Bands: low < 10 %, moderate 10–15 %, good 15–20 %, excellent > 20 %.")
    with g2:
        fig = go.Figure(go.Pie(
            labels=["Grains", "Connected pores", "Isolated pores"],
            values=[Vg_calc, Vp_conn, iso_vol], hole=0.55,
            marker=dict(colors=[SAND, PORE, ISOLATED]), sort=False,
        ))
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), title="Volume split of the plug")
        st.plotly_chart(fig, width="stretch")
    with g3:
        st.pyplot(core_plug_figure(D, L, phi_t))

    st.markdown("**Sensitivity: porosity against pore volume**")
    vp_range = np.linspace(0, 0.4 * Vb, 80)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=vp_range, y=vp_range / Vb * 100, mode="lines", line=dict(color=PORE, width=3), name="φ total"))
    fig.add_trace(go.Scatter(x=[Vp_in], y=[phi_t], mode="markers", marker=dict(size=13, color=OIL), name="This sample"))
    fig.update_layout(height=300, xaxis_title="Pore volume, Vp (cm³)", yaxis_title="Porosity (%)",
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    phi_table = pd.DataFrame({
        "Quantity": ["Diameter", "Length", "Bulk volume", "Grain volume (Vb − Vp)", "Pore volume",
                     "Isolated pore volume", "Total porosity", "Effective porosity", "Class"],
        "Value": [f"{x:.3f}" for x in (D, L, Vb, Vg_calc, Vp_in, iso_vol, phi_t, phi_e)] + [label_cls],
        "Unit": ["cm", "cm", "cm³", "cm³", "cm³", "cm³", "%", "%", ""],
    })
    st.dataframe(phi_table, hide_index=True, width="stretch")
    st.download_button("Download porosity results (CSV)", phi_table.to_csv(index=False), "porosity_results.csv", "text/csv")

# --------------------------------------------------------------------------- #
# Module 2: Permeability
# --------------------------------------------------------------------------- #
with tab_k:
    st.subheader("Module 2: permeability from Darcy's law")
    t_single, t_multi, t_klink = st.tabs(["Single-point test", "Multi-rate test", "Klinkenberg correction"])

    # ---- Single point ---------------------------------------------------- #
    with t_single:
        c1, c2 = st.columns([1, 1.2], gap="large")
        with c1:
            fluid = st.radio("Test fluid", ["Liquid (brine / oil)", "Gas (air / nitrogen)"], horizontal=True)
            if fluid.startswith("Liquid"):
                mu = st.number_input("Viscosity, μ (cP)", min_value=0.001, value=1.00, step=0.05, format="%.3f")
                q = st.number_input("Flow rate, q (cm³/s)", min_value=0.0001, value=0.050, step=0.005, format="%.4f")
                dp = st.number_input("Pressure drop, ΔP (atm)", min_value=0.001, value=1.00, step=0.05, format="%.3f")
                k_d = darcy_liquid(q, mu, L, A, dp)
                p1_show, p2_show = dp + 1.0, 1.0
                kind = "Liquid"
            else:
                mu = st.number_input("Gas viscosity, μ (cP)", min_value=0.001, value=0.018, step=0.001, format="%.4f")
                p1 = st.number_input("Inlet pressure, P1 (atm abs)", min_value=1.01, value=2.00, step=0.05, format="%.2f")
                p2 = st.number_input("Outlet pressure, P2 (atm abs)", min_value=0.5, value=1.00, step=0.05, format="%.2f")
                pb = st.number_input("Base pressure for q, Pb (atm abs)", min_value=0.5, value=1.00, step=0.05, format="%.2f")
                q = st.number_input("Gas rate at Pb, q (cm³/s)", min_value=0.0001, value=1.00, step=0.05, format="%.4f")
                if p1 <= p2:
                    st.error("Inlet pressure P1 must be greater than outlet pressure P2.")
                    st.stop()
                k_d = darcy_gas(q, pb, mu, L, A, p1, p2)
                p1_show, p2_show = p1, p2
                kind = "Gas"
            k_md = k_d * 1000
            cls_k, col_k = classify_permeability(k_md)

        with c2:
            st.markdown(
                f"""
                <div class="result">
                  <div class="lbl">Permeability</div>
                  <div class="big">{k_md:,.2f} mD</div>
                  <div class="lbl">{k_d:.4f} darcy  |  {k_d * DARCY_TO_CM2:.3e} cm²</div>
                  <div style="margin-top:.7rem"><span class="badge" style="background:{col_k}">{cls_k}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.pyplot(flow_schematic(p1_show, p2_show, q, kind))
            st.caption("Gas permeability measured at a single mean pressure overstates the true (liquid) permeability. "
                       "Use the Klinkenberg tab to correct it.")

        st.session_state["k_md"] = k_md

    # ---- Multi-rate ------------------------------------------------------ #
    with t_multi:
        st.markdown("A multi-rate test checks that Darcy's law holds: flow rate must be a straight line against ΔP "
                    "through the origin. The slope gives permeability.")
        a, b, c, d_ = st.columns(4)
        k_true = a.number_input("True k for simulation (mD)", min_value=0.1, value=120.0, step=10.0)
        mu_m = b.number_input("Liquid viscosity (cP)", min_value=0.01, value=1.0, step=0.1, key="mu_multi")
        noise = c.slider("Measurement noise (%)", 0.0, 10.0, 2.0, 0.5)
        inertial = d_.slider("Turbulence / inertial effect (%)", 0, 40, 0, 5,
                             help="Reduces flow at high ΔP to mimic non-Darcy (Forchheimer) behaviour.")
        rng = np.random.default_rng(11)
        dp_pts = np.linspace(0.2, 2.0, 8)
        q_ideal = (k_true / 1000) * A * dp_pts / (mu_m * L)
        q_obs = q_ideal * (1 - inertial / 100 * (dp_pts / dp_pts.max()) ** 2) * (1 + rng.normal(0, noise / 100, dp_pts.size))
        df = pd.DataFrame({"ΔP (atm)": dp_pts.round(3), "q (cm³/s)": q_obs.round(5)})
        st.caption("Edit the table to enter your own laboratory readings.")
        df = st.data_editor(df, num_rows="dynamic", width="stretch", key=f"multi_{k_true}_{noise}_{inertial}_{mu_m}")
        df = df.dropna()
        if len(df) >= 3 and df["ΔP (atm)"].nunique() >= 2:
            fit = stats.linregress(df["ΔP (atm)"], df["q (cm³/s)"])
            k_fit_md = fit.slope * mu_m * L / A * 1000
            xs = np.linspace(0, df["ΔP (atm)"].max() * 1.05, 50)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["ΔP (atm)"], y=df["q (cm³/s)"], mode="markers",
                                     marker=dict(size=11, color=OIL), name="Measured"))
            fig.add_trace(go.Scatter(x=xs, y=fit.slope * xs + fit.intercept, mode="lines",
                                     line=dict(color=PORE, width=3), name="Linear fit"))
            fig.update_layout(height=330, xaxis_title="ΔP (atm)", yaxis_title="q (cm³/s)", margin=dict(l=10, r=10, t=10, b=10))
            r1, r2 = st.columns([1.7, 1])
            r1.plotly_chart(fig, width="stretch")
            with r2:
                st.metric("Permeability from slope", f"{k_fit_md:,.1f} mD")
                st.metric("R²", f"{fit.rvalue ** 2:.4f}")
                st.metric("Std. error of slope", f"{fit.stderr / fit.slope * 100:.2f} %")
                if fit.rvalue ** 2 < 0.99 or abs(fit.intercept) > 0.05 * df["q (cm³/s)"].max():
                    st.warning("The data deviate from a straight line through the origin. "
                               "Flow may be non-Darcy; use the lower-rate points.")
                else:
                    st.success("Linear. Darcy's law is valid for this test.")
            st.session_state["k_md"] = k_fit_md
        else:
            st.info("Enter at least three points with different ΔP values.")

    # ---- Klinkenberg ----------------------------------------------------- #
    with t_klink:
        st.markdown("Gas apparent permeability plotted against 1/P̄ gives a straight line. "
                    "The intercept at 1/P̄ = 0 (infinite pressure) is the Klinkenberg-corrected permeability, k∞.")
        a, b, c = st.columns(3)
        kinf_sim = a.number_input("True k∞ for simulation (mD)", min_value=0.1, value=45.0, step=5.0)
        b_sim = b.number_input("Slip factor b (atm)", min_value=0.01, value=0.60, step=0.05)
        noise_k = c.slider("Noise (%)", 0.0, 5.0, 1.0, 0.5, key="noise_k")
        rng = np.random.default_rng(5)
        pm = np.array([1.2, 1.8, 2.5, 3.5, 5.0, 7.0])
        kapp = kinf_sim * (1 + b_sim / pm) * (1 + rng.normal(0, noise_k / 100, pm.size))
        dfk = pd.DataFrame({"Mean pressure (atm)": pm, "k apparent (mD)": kapp.round(2)})
        dfk = st.data_editor(dfk, num_rows="dynamic", width="stretch", key=f"kl_{kinf_sim}_{b_sim}_{noise_k}").dropna()
        if len(dfk) >= 3 and dfk["Mean pressure (atm)"].nunique() >= 2:
            inv = 1.0 / dfk["Mean pressure (atm)"]
            fit = stats.linregress(inv, dfk["k apparent (mD)"])
            k_inf, b_fit = fit.intercept, fit.slope / fit.intercept
            xs = np.linspace(0, inv.max() * 1.05, 40)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=inv, y=dfk["k apparent (mD)"], mode="markers", marker=dict(size=11, color=OIL), name="Gas data"))
            fig.add_trace(go.Scatter(x=xs, y=fit.slope * xs + fit.intercept, mode="lines", line=dict(color=PORE, width=3), name="Fit"))
            fig.add_trace(go.Scatter(x=[0], y=[k_inf], mode="markers", marker=dict(size=14, color=INK, symbol="diamond"), name="k∞"))
            fig.update_layout(height=330, xaxis_title="1 / mean pressure (1/atm)", yaxis_title="Apparent permeability (mD)",
                              margin=dict(l=10, r=10, t=10, b=10))
            r1, r2 = st.columns([1.7, 1])
            r1.plotly_chart(fig, width="stretch")
            with r2:
                st.metric("Corrected k∞", f"{k_inf:,.2f} mD")
                st.metric("Slip factor b", f"{b_fit:.3f} atm")
                st.metric("R²", f"{fit.rvalue ** 2:.4f}")
                st.metric("Highest-pressure k over k∞", f"{dfk['k apparent (mD)'].iloc[-1] / k_inf:.2f}×")
            st.session_state["k_md"] = k_inf

# --------------------------------------------------------------------------- #
# Module 3: Reservoir quality
# --------------------------------------------------------------------------- #
with tab_rq:
    st.subheader("Module 3: combine porosity and permeability")
    k_use = st.session_state.get("k_md", 100.0)
    c1, c2, c3 = st.columns(3)
    k_use = c1.number_input("Permeability to use (mD)", min_value=0.001, value=float(round(k_use, 2)), step=1.0,
                            help="Pre-filled from the last result in Module 2.")
    phi_use = c2.number_input("Effective porosity (%)", min_value=0.5, max_value=45.0,
                              value=float(round(phi_e, 2)), step=0.5)
    gd = c3.number_input("Mean grain diameter (µm)", min_value=5.0, value=150.0, step=10.0)

    phi_f = phi_use / 100
    rqi_val = rqi(k_use, phi_f)
    phi_z = phi_f / (1 - phi_f)
    fzi = rqi_val / phi_z
    k_kc = kozeny_carman_darcy(phi_f, gd) * 1000

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RQI", f"{rqi_val:.3f} µm")
    m2.metric("Flow zone indicator", f"{fzi:.2f} µm")
    m3.metric("Kozeny-Carman k", f"{k_kc:,.0f} mD")
    m4.metric("Measured / K-C", f"{k_use / k_kc:.2f}")

    phis = np.linspace(0.05, 0.35, 60)
    fig = go.Figure()
    for d_um, dash in [(50, "dot"), (150, "solid"), (400, "dash")]:
        fig.add_trace(go.Scatter(x=phis * 100, y=[kozeny_carman_darcy(p, d_um) * 1000 for p in phis],
                                 mode="lines", name=f"K-C, d = {d_um} µm",
                                 line=dict(width=2, dash=dash, color=SAND_DARK)))
    fig.add_trace(go.Scatter(x=[phi_use], y=[k_use], mode="markers", name="This sample",
                             marker=dict(size=15, color=OIL, line=dict(width=2, color="#fff"))))
    fig.update_layout(height=420, yaxis_type="log", xaxis_title="Effective porosity (%)",
                      yaxis_title="Permeability (mD)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    cls_p, _ = classify_porosity(phi_use)
    cls_k2, _ = classify_permeability(k_use)
    st.markdown(
        f"**Interpretation.** Porosity is **{cls_p.lower()}** ({phi_use:.1f} %) and permeability is "
        f"**{cls_k2.lower()}** ({k_use:,.1f} mD). A point above the Kozeny-Carman curve for its grain size suggests "
        "better pore connectivity than a simple packing of spheres; a point below suggests clay, cement, or poor sorting "
        "restricting the pore throats."
    )
    summary = pd.DataFrame({
        "Parameter": ["Bulk volume (cm³)", "Total porosity (%)", "Effective porosity (%)", "Permeability (mD)", "RQI (µm)", "FZI (µm)"],
        "Value": [round(Vb, 3), round(phi_t, 3), round(phi_use, 3), round(k_use, 3), round(rqi_val, 4), round(fzi, 4)],
    })
    st.dataframe(summary, hide_index=True, width="stretch")
    st.download_button("Download summary (CSV)", summary.to_csv(index=False), "reservoir_quality_summary.csv", "text/csv")

st.caption("Educational simulator. Correlations and class limits are typical textbook values; calibrate against your laboratory standards.")
