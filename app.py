import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import joblib
from sklearn.ensemble import GradientBoostingRegressor  # noqa: F401 (needed to unpickle the model)

MODEL_PATH = "medical_cost_predictor"

# ---------------------------------------------------------------------------
# Encoding maps -- must match exactly what the model was trained on.
#
# From the notebook: sex -> {'male': 0, 'female': 1}, smoker -> {'no': 0,
# 'yes': 1}, region -> pd.get_dummies(..., drop_first=True), which (alphabetical
# order: northeast, northwest, southeast, southwest) drops "northeast" and
# keeps region_northwest / region_southeast / region_southwest. So "Northeast"
# is the implicit baseline: all three region dummies are 0.
#
# Note: the notebook's own test cell scales age/bmi/children with a RobustScaler
# before predicting, but the model that got saved (gbr_final) was fit on the
# *unscaled* X, y. Feeding scaled numbers into a model trained on raw numbers
# is why that test cell produced identical predictions for very different
# people. This app feeds the model raw values, exactly as it was trained.
# ---------------------------------------------------------------------------
SEX_MAP = {"Male": 0, "Female": 1}
SMOKER_MAP = {"No": 0, "Yes": 1}
REGION_OPTIONS = ["Northeast", "Northwest", "Southeast", "Southwest"]

FEATURE_ORDER = [
    "age", "sex", "bmi", "children", "smoker",
    "region_northwest", "region_southeast", "region_southwest",
]

DISPLAY_LABEL = {
    "age": "Age", "sex": "Sex", "bmi": "BMI",
    "children": "Children", "smoker": "Smoker", "region": "Region",
}

DRIVER_ICON = {
    "age": "\U0001F382", "sex": "\U0001F6BB", "bmi": "\u2696\uFE0F",
    "children": "\U0001F476", "smoker": "\U0001F6AC", "region": "\U0001F4CD",
}

# A fixed "healthy non-smoker" profile used only as a comparison point, so the
# result can say "X% above/below a healthy baseline". It's scored against the
# live model on every run rather than hardcoded, so it always matches whatever
# model actually gets loaded.
BASELINE_PROFILE = {
    "age": 30, "sex": 0, "bmi": 24.0, "children": 0, "smoker": 0,
    "region_northwest": 0, "region_southeast": 0, "region_southwest": 0,
}

# ---------------------------------------------------------------------------
# Palette -- calm clinical teal instead of a hospital-white/blue cliche, with
# a warm red reserved specifically for "this raises your cost" signals.
# Unchanged from the original build -- every new element below is derived
# from these same eight colors, nothing new was introduced.
# ---------------------------------------------------------------------------
BG = "#F2F8F7"
CARD = "#FFFFFF"
BORDER = "#D9EBE8"
TEXT = "#17302E"
MUTED = "#5F7C79"
TEAL = "#0E7C86"
TEAL_DARK = "#0A5F67"
TEAL_LIGHT = "#E3F2F0"
RISK = "#D9564C"
RISK_LIGHT = "#FBEAE8"
GOOD = "#1F9E76"
GOOD_LIGHT = "#E3F5EE"
DIM = "#E1EEEC"

st.set_page_config(page_title="Vitals - Medical Cost Estimator", page_icon="\U0001FA7A", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()


def build_row(profile):
    return pd.DataFrame([profile])[FEATURE_ORDER]


baseline_prediction = model.predict(build_row(BASELINE_PROFILE))[0]


def encode_region(region_label):
    d = {"region_northwest": 0, "region_southeast": 0, "region_southwest": 0}
    key = f"region_{region_label.lower()}"
    if key in d:
        d[key] = 1
    return d


# ---------------------------------------------------------------------------
# Chart helpers -- shared styling so native widgets and Plotly charts read as
# one interface. A gentle transition is added so Streamlit's in-place Plotly
# updates ease between values instead of popping.
# ---------------------------------------------------------------------------
def _style(fig, height, show_xaxis):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT, size=12),
        margin=dict(l=0, r=10, t=10, b=32 if show_xaxis else 10),
        height=height,
        showlegend=False,
        transition=dict(duration=400, easing="cubic-in-out"),
        hoverlabel=dict(
            bgcolor=CARD, bordercolor=TEAL,
            font=dict(family="Inter, sans-serif", color=TEXT, size=12),
        ),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, visible=show_xaxis, color=MUTED)
    fig.update_yaxes(showgrid=False, zeroline=False, visible=False)
    return fig


def smoker_chart(profile, current_label):
    names = list(SMOKER_MAP.keys())
    preds = []
    for name, val in SMOKER_MAP.items():
        trial = dict(profile)
        trial["smoker"] = val
        preds.append(model.predict(build_row(trial))[0])
    colors = [TEAL if n == current_label else DIM for n in names]
    fig = go.Figure(go.Bar(
        x=names, y=preds, marker=dict(color=colors),
        text=[f"${v:,.0f}" for v in preds], textposition="outside",
        textfont=dict(color=TEXT, family="Inter, sans-serif", size=11),
        hovertemplate="%{x}: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_xaxes(tickfont=dict(size=12))
    fig.update_yaxes(range=[0, max(preds) * 1.25])
    return _style(fig, height=220, show_xaxis=True)


def bmi_chart(profile, current_bmi, current_pred):
    bmi_range = sorted(set(range(15, 56, 2)) | {int(round(current_bmi))})
    preds = [model.predict(build_row({**profile, "bmi": float(b)}))[0] for b in bmi_range]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bmi_range, y=preds, mode="lines", line=dict(color=TEAL, width=2.5),
        fill="tozeroy", fillcolor="rgba(14,124,134,0.08)",
        hovertemplate="BMI %{x}: $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[current_bmi], y=[current_pred], mode="markers",
        marker=dict(color=RISK, size=11, line=dict(color="#FFFFFF", width=2)),
        hovertemplate="You: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_xaxes(title=None, tickfont=dict(size=12))
    fig.update_yaxes(range=[0, max(preds) * 1.15])
    return _style(fig, height=220, show_xaxis=True)


def age_chart(profile, current_age, current_pred):
    age_range = sorted(set(range(18, 65, 4)) | {int(round(current_age))})
    preds = [model.predict(build_row({**profile, "age": float(a)}))[0] for a in age_range]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=age_range, y=preds, mode="lines", line=dict(color=TEAL, width=2.5),
        fill="tozeroy", fillcolor="rgba(14,124,134,0.08)",
        hovertemplate="Age %{x}: $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[current_age], y=[current_pred], mode="markers",
        marker=dict(color=RISK, size=11, line=dict(color="#FFFFFF", width=2)),
        hovertemplate="You: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_xaxes(title=None, tickfont=dict(size=12))
    fig.update_yaxes(range=[0, max(preds) * 1.15])
    return _style(fig, height=220, show_xaxis=True)


# ---------------------------------------------------------------------------
# Small HTML/JS component: the headline dollar figure counts from its last
# shown value up (or down) to the new one instead of just popping to a new
# number, so the "live" feeling in the badge next to it is backed by motion.
# Falls back to an instant, unanimated swap for prefers-reduced-motion users.
# ---------------------------------------------------------------------------
def animated_dollar(value, state_key, suffix=""):
    prev = st.session_state.get(state_key, 0.0)
    st.session_state[state_key] = value
    html = f"""
    <html><head><style>
      @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700&display=swap');
      html, body {{ margin:0; padding:0; background:transparent; overflow:hidden; }}
      .vp-num {{
        font-family:'Fraunces', serif; font-weight:700;
        font-size: clamp(32px, 6.4vw, 50px);
        color:#17302E; line-height:1.05; white-space:nowrap;
      }}
      .vp-suf {{ font-size:0.36em; font-weight:600; color:#5F7C79; margin-left:6px; }}
    </style></head>
    <body>
      <div class="vp-num" id="vpnum">$0<span class="vp-suf">{suffix}</span></div>
      <script>
        (function() {{
          const start = {prev};
          const end = {value};
          const el = document.getElementById('vpnum');
          const suf = {suffix!r};
          function fmt(v) {{
            return '$' + Math.round(v).toLocaleString('en-US');
          }}
          const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
          if (reduceMotion || start === end) {{
            el.innerHTML = fmt(end) + '<span class="vp-suf">' + suf + '</span>';
            return;
          }}
          const dur = 850;
          const t0 = performance.now();
          function tick(t) {{
            let p = Math.min(1, (t - t0) / dur);
            p = 1 - Math.pow(1 - p, 3);
            const v = start + (end - start) * p;
            el.innerHTML = fmt(v) + '<span class="vp-suf">' + suf + '</span>';
            if (p < 1) requestAnimationFrame(tick);
          }}
          requestAnimationFrame(tick);
        }})();
      </script>
    </body></html>
    """
    st.iframe(html, height=64)


def render_meter(delta_pct):
    range_min, range_max = -50.0, 250.0
    clamped = max(range_min, min(range_max, delta_pct))
    pos = (clamped - range_min) / (range_max - range_min) * 100
    baseline_pos = (0.0 - range_min) / (range_max - range_min) * 100
    st.markdown(f"""
    <div class="vp-meter">
      <div class="vp-meter-track"></div>
      <div class="vp-meter-baseline" style="left:{baseline_pos:.1f}%;"></div>
      <div class="vp-meter-pointer" style="--pos:{pos:.1f}%;"></div>
    </div>
    <div class="vp-meter-labels">
      <span>Lower cost</span><span>Healthy baseline</span><span>Higher cost</span>
    </div>
    """, unsafe_allow_html=True)


def render_driver_bars(pairs):
    rows = []
    for i, (name, val) in enumerate(pairs):
        pct = val * 100
        icon = DRIVER_ICON.get(name, "\u2022")
        label = DISPLAY_LABEL.get(name, name.title())
        rows.append(f"""
        <div class="vp-progress-row" style="--w:{pct:.1f}%; --pdelay:{i * 80}ms;">
          <div class="vp-progress-label"><span>{icon} {label}</span><span>{pct:.1f}%</span></div>
          <div class="vp-progress-track"><div class="vp-progress-fill"></div></div>
        </div>
        """)
    st.markdown("".join(rows), unsafe_allow_html=True)


def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    [data-testid="stApp"] {
        background: linear-gradient(180deg, #F2F8F7 0%, #EAF4F2 100%);
        color: #17302E;
    }
    .block-container { max-width: 1080px; padding-top: 2.2rem; padding-bottom: 4rem; }

    /* Native Streamlit text (widget labels, help captions, expander body) picks up
       the viewer's active theme by default -- force a readable, high-contrast
       colour so it never washes out against the custom background above. */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] p,
    label, .stSlider label {
        color: #17302E !important;
        font-weight: 600 !important;
    }
    [data-testid="stExpander"] summary { font-weight: 700 !important; }

    /* ---------------------------------------------------------------- */
    /* Hero -- ambient, slow-drifting blobs behind the wordmark. Purely  */
    /* decorative, kept low-opacity so copy stays high-contrast.        */
    /* ---------------------------------------------------------------- */
    .vp-hero { position: relative; overflow: hidden; padding: 4px 0 2px 0; }
    .vp-hero-content { position: relative; z-index: 1; }
    .vp-blob {
        position: absolute; border-radius: 50%; filter: blur(70px);
        opacity: 0.32; z-index: 0; will-change: transform; pointer-events: none;
    }
    .vp-blob-1 { width: 280px; height: 280px; background: #1F9E76; top: -130px; left: -70px; animation: vp-drift1 17s ease-in-out infinite; }
    .vp-blob-2 { width: 230px; height: 230px; background: #0E7C86; top: -90px; right: 6%; animation: vp-drift2 21s ease-in-out infinite; }
    @keyframes vp-drift1 { 0%, 100% { transform: translate(0,0); } 50% { transform: translate(36px, 26px); } }
    @keyframes vp-drift2 { 0%, 100% { transform: translate(0,0); } 50% { transform: translate(-28px, 22px); } }

    .vp-chip {
        display: inline-flex; align-items: center; gap: 6px;
        background: #E3F2F0; color: #0A5F67 !important; font-weight: 600; font-size: 12.5px;
        padding: 6px 14px; border-radius: 999px; margin-bottom: 16px;
    }
    .vp-title {
        font-family: 'Fraunces', serif; font-weight: 700;
        font-size: clamp(36px, 5.2vw, 52px);
        margin: 0 0 12px 0; line-height: 1.1;
        background: linear-gradient(90deg, #073F45 10%, #0E7C86 55%, #1F9E76 100%);
        -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    .vp-subhead { color: #375957 !important; font-weight: 500 !important; font-size: 15.5px; line-height: 1.55; max-width: 640px; margin: 0; }
    .vp-rule { border: none; border-top: 1px solid #D9EBE8; margin: 1.6rem 0; }

    .vp-section-head {
        display: flex; align-items: center; gap: 10px;
        font-weight: 700; font-size: 15px; color: #073F45 !important; margin-bottom: 1rem;
    }
    .vp-num-badge {
        display: inline-flex; align-items: center; justify-content: center;
        width: 22px; height: 22px; border-radius: 50%;
        background: #0E7C86; color: #FFFFFF; font-size: 12px; font-weight: 700;
    }
    .vp-section-note { color: #375957 !important; font-weight: 500 !important; font-size: 13.5px; margin: -6px 0 14px 0; }

    /* ---------------------------------------------------------------- */
    /* Entrance animation + hover-lift, applied via container keys below */
    /* ---------------------------------------------------------------- */
    @keyframes vp-fade-up { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }

    .st-key-input-panel, .st-key-result-hero, .st-key-drivers {
        background: #FFFFFF; border: 1px solid #D9EBE8; border-radius: 16px;
        padding: 22px 24px 20px 24px;
        animation: vp-fade-up 550ms ease-out both;
        transition: transform 220ms ease, box-shadow 220ms ease;
    }
    .st-key-input-panel:hover, .st-key-result-hero:hover, .st-key-drivers:hover {
        transform: translateY(-3px);
        box-shadow: 0 14px 28px rgba(10, 95, 103, 0.10);
    }
    .st-key-input-panel { animation-delay: 0ms; position: sticky; top: 20px; align-self: flex-start; }
    .st-key-result-hero { animation-delay: 90ms; margin-bottom: 20px; }
    .st-key-drivers { animation-delay: 180ms; }

    .vp-panel-head {
        font-family: 'Fraunces', serif; font-weight: 700; font-size: 19px;
        color: #073F45 !important; margin-bottom: 4px;
    }

    .vp-result-label {
        display: flex; align-items: center; gap: 8px;
        color: #5F7C79; font-size: 13px; font-weight: 600; letter-spacing: 0.2px;
        padding-top: 6px;
    }
    .vp-live-dot {
        width: 8px; height: 8px; border-radius: 50%; background: #1F9E76;
        animation: vp-pulse 1.6s ease-in-out infinite;
    }
    @keyframes vp-pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }

    .vp-result-delta {
        display: inline-block; font-size: 13px; font-weight: 600; margin: 6px 0 4px 0;
        padding: 6px 14px; border-radius: 999px;
    }
    .vp-result-delta.risk { background: #FBEAE8; color: #B23A30; }
    .vp-result-delta.good { background: #E3F5EE; color: #147A5A; }
    .vp-result-delta.neutral { background: #E1EEEC; color: #4A6461; }

    /* Cost meter -- the one "signature" visual: a gradient dial from a       */
    /* healthier-than-baseline green through to a costlier-than-baseline red, */
    /* with a pointer that glides to position on every rerun.                 */
    .vp-meter { position: relative; height: 14px; margin: 18px 0 6px 0; }
    .vp-meter-track {
        position: absolute; inset: 0; top: 2px; height: 10px; border-radius: 999px;
        background: linear-gradient(90deg, #1F9E76 0%, #E1EEEC 45%, #E1EEEC 55%, #D9564C 100%);
    }
    .vp-meter-baseline { position: absolute; top: -3px; width: 2px; height: 16px; background: #17302E; opacity: 0.32; }
    .vp-meter-pointer {
        position: absolute; top: -4px; width: 18px; height: 18px; margin-left: -9px;
        background: #FFFFFF; border: 3px solid #073F45; border-radius: 50%;
        box-shadow: 0 2px 6px rgba(7, 63, 69, 0.30);
        animation: vp-meter-slide 900ms cubic-bezier(.22,.9,.32,1) both;
    }
    @keyframes vp-meter-slide {
        from { left: 50%; opacity: 0; transform: scale(0.5); }
        to { left: var(--pos); opacity: 1; transform: scale(1); }
    }
    .vp-meter-labels {
        display: flex; justify-content: space-between;
        font-size: 11px; font-weight: 600; color: #5F7C79 !important; margin-bottom: 4px;
    }

    .vp-chips { margin-top: 14px; }
    .vp-chip-sm {
        display: inline-block; background: #E3F2F0; color: #0A5F67; font-size: 12px;
        font-weight: 600; padding: 5px 12px; border-radius: 999px; margin: 4px 6px 0 0;
    }

    .vp-drivers-label {
        font-weight: 700; font-size: 13px; color: #17302E; margin-bottom: 16px;
    }

    /* Animated importance bars -- fill in from zero on every rerun using a   */
    /* CSS custom property so no JavaScript is needed for the motion.        */
    .vp-progress-row { margin-bottom: 13px; }
    .vp-progress-row:last-child { margin-bottom: 2px; }
    .vp-progress-label {
        display: flex; justify-content: space-between; font-size: 13px;
        font-weight: 600; color: #17302E; margin-bottom: 6px;
    }
    .vp-progress-track { height: 9px; border-radius: 999px; background: #E1EEEC; overflow: hidden; }
    .vp-progress-fill {
        height: 100%; border-radius: 999px; width: var(--w);
        background: linear-gradient(90deg, #0E7C86, #1F9E76);
        animation: vp-bar-fill 800ms cubic-bezier(.22,.9,.32,1) both;
        animation-delay: var(--pdelay);
    }
    @keyframes vp-bar-fill { from { width: 0; } to { width: var(--w); } }

    /* Segmented control (Annual / Monthly) restyled to match the pill chips */
    [data-testid="stSegmentedControl"] label { font-weight: 600 !important; }
    [data-testid="stSegmentedControl"] button[aria-checked="true"] {
        background-color: #0E7C86 !important; color: #FFFFFF !important;
    }

    /* Tabs (Explore section) */
    [data-testid="stTabs"] button[role="tab"] { font-weight: 600; color: #5F7C79 !important; }
    [data-testid="stTabs"] button[role="tab"] p { color: inherit !important; font-weight: inherit !important; }
    [data-testid="stTabs"] button[aria-selected="true"] { color: #0A5F67 !important; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color: #0E7C86 !important; }
    [data-testid="stTabs"] [data-baseweb="tab-border"] { background-color: #D9EBE8 !important; }

    [data-testid="stPlotlyChart"] {
        background-color: #FFFFFF; border: 1px solid #D9EBE8;
        border-radius: 12px; padding: 4px 18px 8px 18px;
        transition: transform 220ms ease, box-shadow 220ms ease;
    }
    [data-testid="stPlotlyChart"]:hover { transform: translateY(-2px); box-shadow: 0 10px 22px rgba(10,95,103,0.10); }
    .vp-chart-title {
        font-size: 12.5px; font-weight: 700; letter-spacing: 0.3px; color: #073F45 !important; margin: 6px 0 6px 2px;
    }

    [data-testid="stExpander"] {
        background-color: #FFFFFF; border: 1px solid #D9EBE8 !important; border-radius: 12px;
        transition: transform 220ms ease, box-shadow 220ms ease;
    }
    [data-testid="stExpander"]:hover { transform: translateY(-2px); box-shadow: 0 10px 22px rgba(10,95,103,0.08); }

    .vp-fact-chips { margin: 10px 0 14px 0; }
    .vp-fact-chip {
        display: inline-block; background: #E3F2F0; color: #0A5F67; font-size: 12.5px;
        font-weight: 700; padding: 6px 13px; border-radius: 999px; margin: 4px 8px 4px 0;
    }

    .vp-footer {
        margin-top: 3rem; padding-top: 1.5rem; border-top: 1px solid #D9EBE8;
        font-size: 12.5px; color: #5F7C79;
    }
    .vp-footer a { color: #0A5F67; text-decoration: none; font-weight: 600; }
    .vp-footer a:hover { text-decoration: underline; }

    @media (max-width: 900px) {
        .st-key-input-panel { position: static; }
    }
    @media (max-width: 640px) {
        .vp-title { font-size: 34px; }
    }
    @media (prefers-reduced-motion: reduce) {
        .vp-live-dot, .vp-blob, .vp-meter-pointer, .vp-progress-fill,
        .st-key-input-panel, .st-key-result-hero, .st-key-drivers { animation: none !important; }
        .st-key-input-panel:hover, .st-key-result-hero:hover, .st-key-drivers:hover,
        [data-testid="stPlotlyChart"]:hover, [data-testid="stExpander"]:hover { transform: none !important; }
    }
    </style>
    """, unsafe_allow_html=True)


inject_css()

st.markdown("""
<div class="vp-hero">
  <div class="vp-blob vp-blob-1"></div>
  <div class="vp-blob vp-blob-2"></div>
  <div class="vp-hero-content">
    <div class="vp-chip">\U0001FA7A Gradient boosting &middot; insurance cost model</div>
    <h1 class="vp-title">Vitals</h1>
    <p class="vp-subhead">Fill in a few health and demographic details and watch the estimated annual
    medical insurance cost update instantly &mdash; alongside what's actually driving the number.</p>
  </div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([0.42, 0.58], gap="large")

# ---------------------------------------------------------------------------
# LEFT -- all inputs live in one sticky panel so they stay in view as the
# result and charts on the right update underneath them.
# ---------------------------------------------------------------------------
with left:
    with st.container(key="input-panel"):
        st.markdown('<div class="vp-section-head"><span class="vp-num-badge">1</span>About you</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", min_value=18, max_value=64, value=30, step=1)
        sex_label = c2.selectbox("Sex", list(SEX_MAP.keys()), index=0)
        region_label = st.selectbox("Region (US)", REGION_OPTIONS, index=0)

        st.markdown('<hr class="vp-rule">', unsafe_allow_html=True)

        st.markdown('<div class="vp-section-head"><span class="vp-num-badge">2</span>Health profile</div>', unsafe_allow_html=True)

        if "bmi_val" not in st.session_state:
            st.session_state.bmi_val = 24.0

        with st.expander("Don't know your BMI? Calculate it from height & weight"):
            hc1, hc2 = st.columns(2)
            height_cm = hc1.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0, step=1.0)
            weight_kg = hc2.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0, step=1.0)
            computed_bmi = weight_kg / ((height_cm / 100) ** 2)
            st.markdown(
                f"<div style='padding-top:0.4rem;font-weight:700;color:{TEAL};font-size:15px;'>BMI: {computed_bmi:.1f}</div>",
                unsafe_allow_html=True,
            )
            if st.button("Use this BMI", width="stretch"):
                st.session_state.bmi_val = round(computed_bmi, 1)
                st.rerun()

        bmi = st.number_input("BMI", min_value=15.0, max_value=55.0, step=0.1, key="bmi_val")
        c3, c4 = st.columns(2)
        children = c3.slider("Children / dependents", 0, 5, 0, step=1)
        smoker_label = c4.selectbox("Smoker", list(SMOKER_MAP.keys()), index=0)

# ---------------------------------------------------------------------------
# Live prediction -- recomputed on every rerun, i.e. every time any input
# above changes. Logic is untouched from the original build.
# ---------------------------------------------------------------------------
profile = {
    "age": age, "sex": SEX_MAP[sex_label], "bmi": bmi, "children": children,
    "smoker": SMOKER_MAP[smoker_label], **encode_region(region_label),
}
row = build_row(profile)
prediction = model.predict(row)[0]
delta_pct = (prediction - baseline_prediction) / baseline_prediction * 100 if baseline_prediction else 0.0

if abs(delta_pct) < 2:
    delta_text = "\u2248 in line with a healthy, non-smoking baseline"
    delta_class = "neutral"
elif delta_pct > 0:
    delta_text = f"\u2191 {delta_pct:.0f}% higher than a healthy, non-smoking baseline"
    delta_class = "risk"
else:
    delta_text = f"\u2193 {abs(delta_pct):.0f}% lower than a healthy, non-smoking baseline"
    delta_class = "good"

raw_importance = model.feature_importances_
grouped_importance = {
    "age": raw_importance[0], "sex": raw_importance[1], "bmi": raw_importance[2],
    "children": raw_importance[3], "smoker": raw_importance[4],
    "region": raw_importance[5] + raw_importance[6] + raw_importance[7],
}
pairs = sorted(grouped_importance.items(), key=lambda p: -p[1])

# ---------------------------------------------------------------------------
# RIGHT -- the headline number, the cost meter, and the driver bars.
# ---------------------------------------------------------------------------
with right:
    with st.container(key="result-hero"):
        lbl_col, toggle_col = st.columns([3, 2])
        with lbl_col:
            st.markdown(
                '<div class="vp-result-label"><span class="vp-live-dot"></span>Estimated medical cost</div>',
                unsafe_allow_html=True,
            )
        with toggle_col:
            period = st.segmented_control(
                "Billing period", options=["Annual", "Monthly"], default="Annual",
                label_visibility="collapsed", key="period",
            )
        period = period or "Annual"
        display_value = prediction if period == "Annual" else prediction / 12
        suffix = " /yr" if period == "Annual" else " /mo"

        animated_dollar(display_value, "prev_display_value", suffix=suffix)
        st.markdown(f'<div class="vp-result-delta {delta_class}">{delta_text}</div>', unsafe_allow_html=True)

        render_meter(delta_pct)

        st.markdown(f"""
        <div class="vp-chips">
            <span class="vp-chip-sm">\U0001F382 {age} yrs</span>
            <span class="vp-chip-sm">\u2696\uFE0F BMI {bmi:.1f}</span>
            <span class="vp-chip-sm">{"\U0001F6AC" if smoker_label == "Yes" else "\U0001F6AD"} {smoker_label} smoker</span>
            <span class="vp-chip-sm">\U0001F4CD {region_label}</span>
        </div>
        """, unsafe_allow_html=True)

    with st.container(key="drivers"):
        st.markdown('<div class="vp-drivers-label">What\'s driving this number</div>', unsafe_allow_html=True)
        render_driver_bars(pairs)

# ---------------------------------------------------------------------------
# Section 03 -- Explore. Three live "what if" tabs: smoking status alone
# accounts for the large majority of the model's decision, BMI is the
# next-largest factor, and age is included as a third familiar lever.
# ---------------------------------------------------------------------------
st.markdown('<div class="vp-section-head" style="margin-top: 0.5rem;"><span class="vp-num-badge">3</span>Explore</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="vp-section-note">Same profile as above, one factor varied at a time. '
    "Hover a point for the exact number.</div>",
    unsafe_allow_html=True,
)

tab_smoke, tab_bmi, tab_age = st.tabs(["\U0001F6AC Smoking status", "\u2696\uFE0F BMI", "\U0001F382 Age"])
with tab_smoke:
    st.plotly_chart(smoker_chart(profile, smoker_label), width="stretch", theme=None, config={"displayModeBar": False})
with tab_bmi:
    st.plotly_chart(bmi_chart(profile, bmi, prediction), width="stretch", theme=None, config={"displayModeBar": False})
with tab_age:
    st.plotly_chart(age_chart(profile, age, prediction), width="stretch", theme=None, config={"displayModeBar": False})

with st.expander("How this model works"):
    st.markdown("""
    <div class="vp-fact-chips">
        <span class="vp-fact-chip">R\u00b2 \u2248 0.90</span>
        <span class="vp-fact-chip">1,338 records</span>
        <span class="vp-fact-chip">Top driver: smoking</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(
        "This estimate comes from a **Gradient Boosting Regressor** trained on the classic "
        "1,338-record medical insurance charges dataset (age, sex, BMI, children, smoker, "
        "US region). On held-out data it reaches an R\u00b2 of roughly **0.90**. Smoking status alone "
        "accounts for the large majority of the model's decision, with BMI and age as the "
        "next-biggest factors -- which lines up with how health insurers actually price risk.\n\n"
        "This is a portfolio / educational project, not medical or insurance advice \u2014 treat the "
        "number as a data-driven estimate, not a quote."
    )

st.markdown("""
<div class="vp-footer">
Built by Vaibhav &middot;
<a href="https://github.com/vaibhav-mi" target="_blank">View more on GitHub</a>
</div>
""", unsafe_allow_html=True)