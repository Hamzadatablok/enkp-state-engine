"""
ENKP State Engine — interactive dashboard (SIMULATED data only).

Run from the repository root:
    pip install -e ".[app]"
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from enkp_state import (
    PHASES,
    check_quality,
    generate_hand_logged,
    StateEstimationPipeline,
    SubjectProfile,
    generate_subject,
    interval_coverage,
    phase_agreement,
)

PHASE_COLORS = ["#2dd4bf", "#7dd3fc", "#e0b64a", "#f87171"]

st.set_page_config(page_title="ENKP State Engine", layout="wide")
st.title("ENKP State Engine")
st.caption(
    "Hidden-state estimation from wearable-style signals: personal baselines, "
    "a from-scratch Hidden Markov Model and a Bayesian recovery score with uncertainty."
)
st.warning(
    "All data on this page is **simulated**. This is an early-stage research "
    "prototype, not a medical device, and it makes no clinical or diagnostic claims.",
    icon="⚠️",
)

# ------------------------------------------------------------------ controls #
with st.sidebar:
    st.header("Simulated subject")
    seed = st.number_input("Random seed", 0, 9999, 7, step=1)
    n_days = st.slider("Days", 60, 365, 120, step=10)
    stickiness = st.slider("How long phases last (stickiness)", 0.60, 0.95, 0.86, 0.01)
    noise_x = st.slider("Sensor noise (× normal)", 0.5, 3.0, 1.0, 0.1)
    missing = st.slider("Days with device off", 0.0, 0.30, 0.06, 0.01)
    st.header("Model")
    mode_label = st.radio(
        "Personal baseline",
        ["Live — past days only (rolling 28 d)", "Review — whole record"],
        help="Live can run day by day on a device. Review uses future days to "
             "set the baseline, so it is only for looking back.",
    )
    normalization = "rolling" if mode_label.startswith("Live") else "history"


@st.cache_data(show_spinner="Fitting the model…")
def run(seed, n_days, stickiness, noise_x, missing, normalization):
    base = SubjectProfile()
    prof = SubjectProfile(noise={k: v * noise_x for k, v in base.noise.items()})
    signals, truth = generate_subject(
        n_days=n_days, profile=prof, stickiness=stickiness,
        missing_rate=missing, seed=int(seed),
    )
    pipe = StateEstimationPipeline(normalization=normalization).fit(signals)
    est = pipe.estimate()
    proba = np.array([[e.phase_probs[p] for p in PHASES] for e in est])
    live = np.array([[e.phase_probs_live[p] for p in PHASES] for e in est])
    pred = np.array([PHASES.index(e.most_likely_phase) for e in est])
    mean = np.array([e.recovery_mean for e in est])
    lo = np.array([e.recovery_lo for e in est])
    hi = np.array([e.recovery_hi for e in est])
    return dict(
        signals=signals, truth=truth, proba=proba, live=live, pred=pred,
        mean=mean, lo=lo, hi=hi, target=pipe.recovery_target_,
        agree=phase_agreement(truth, pred)[0],
        live_agree=phase_agreement(truth, live.argmax(1))[0],
        conf=phase_agreement(truth, pred)[1],
        coverage=interval_coverage(pipe.recovery_target_, lo, hi),
        ll=pipe.hmm.log_likelihood_,
    )


r = run(seed, n_days, stickiness, noise_x, missing, normalization)
days = np.arange(n_days)

# ------------------------------------------------------------- headline row #
t = n_days - 1
live_phase = int(r["live"][t].argmax())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Today (live)", PHASES[live_phase], f"{r['live'][t, live_phase]*100:.0f}% probability",
          delta_color="off")
c2.metric("Recovery today", f"{r['mean'][t]:.0f} / 100",
          f"95% interval {r['lo'][t]:.0f}–{r['hi'][t]:.0f}", delta_color="off")
c3.metric("Phase agreement vs simulated truth", f"{r['agree']*100:.0f}%",
          "chance = 25%", delta_color="off")
c4.metric("95% interval coverage", f"{r['coverage']*100:.0f}%",
          "target ≈ 95%", delta_color="off")

# ------------------------------------------------------------- main figure #
fig = make_subplots(
    rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
    row_heights=[0.28, 0.26, 0.12, 0.34],
    subplot_titles=(
        "1 · Observed signals (simulated, with gaps)",
        "2 · Hidden-phase probabilities  P(phase | data)",
        "3 · Simulated truth (top) vs inferred phase (bottom)",
        "4 · Recovery score with 95% credible interval",
    ),
)
fig.add_trace(go.Scatter(x=days, y=r["signals"]["hrv"], name="HRV (ms)",
                         line=dict(color="#2dd4bf")), row=1, col=1)
fig.add_trace(go.Scatter(x=days, y=r["signals"]["rhr"], name="Resting HR (bpm)",
                         line=dict(color="#e0b64a")), row=1, col=1)
for s, p in enumerate(PHASES):
    fig.add_trace(go.Bar(x=days, y=r["proba"][:, s], name=p, marker_color=PHASE_COLORS[s],
                         marker_line_width=0, legendgroup="phase"), row=2, col=1)
fig.add_trace(go.Heatmap(
    z=np.vstack([r["pred"], r["truth"]]), x=days, y=["inferred", "truth"],
    colorscale=[[i / 3, c] for i, c in enumerate(PHASE_COLORS)], zmin=0, zmax=3,
    showscale=False, hovertemplate="day %{x}<extra></extra>"), row=3, col=1)
fig.add_trace(go.Scatter(x=days, y=r["hi"], line=dict(width=0), showlegend=False,
                         hoverinfo="skip"), row=4, col=1)
fig.add_trace(go.Scatter(x=days, y=r["lo"], fill="tonexty", line=dict(width=0),
                         fillcolor="rgba(45,212,191,0.22)", name="95% interval"), row=4, col=1)
fig.add_trace(go.Scatter(x=days, y=r["mean"], name="Recovery estimate",
                         line=dict(color="#2dd4bf", width=2)), row=4, col=1)
fig.add_trace(go.Scatter(x=days, y=r["target"], mode="markers", name="Simulated target",
                         marker=dict(size=4, color="#94a3b8")), row=4, col=1)
fig.update_layout(barmode="stack", bargap=0, height=860, template="plotly_dark",
                  margin=dict(l=10, r=10, t=40, b=10),
                  legend=dict(orientation="h", y=-0.05))
fig.update_yaxes(range=[0, 1], row=2, col=1)
fig.update_yaxes(range=[0, 100], row=4, col=1)
fig.update_xaxes(title_text="Day", row=4, col=1)
st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------ day inspector #
st.subheader("Inspect one day")
d = st.slider("Day", 0, n_days - 1, n_days - 1)
left, right = st.columns([2, 1])
with left:
    bar = go.Figure()
    bar.add_trace(go.Bar(name="Live (days ≤ d)", x=PHASES, y=r["live"][d], marker_color="#7dd3fc"))
    bar.add_trace(go.Bar(name="Reviewed (all days)", x=PHASES, y=r["proba"][d], marker_color="#2dd4bf"))
    bar.update_layout(barmode="group", height=300, template="plotly_dark",
                      yaxis=dict(range=[0, 1], title="probability"),
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(bar, width="stretch")
with right:
    st.markdown(f"**Simulated true phase:** {PHASES[r['truth'][d]]}")
    st.markdown(f"**Inferred (reviewed):** {PHASES[r['pred'][d]]}")
    st.markdown(f"**Recovery:** {r['mean'][d]:.1f}  (95%: {r['lo'][d]:.0f}–{r['hi'][d]:.0f})")

with st.expander("Model diagnostics"):
    a, b = st.columns(2)
    a.markdown("**Confusion matrix** (rows = simulated truth, columns = inferred)")
    a.dataframe({p: r["conf"][:, j] for j, p in enumerate(PHASES)} | {"truth": PHASES},
                hide_index=True)
    ll = go.Figure(go.Scatter(y=r["ll"], mode="lines+markers"))
    ll.update_layout(height=260, template="plotly_dark", title="EM log-likelihood per iteration",
                     margin=dict(l=10, r=10, t=40, b=10))
    b.plotly_chart(ll, width="stretch")
    st.markdown(
        f"Live agreement (past days only): **{r['live_agree']*100:.0f}%**. "
        "Results vary by seed; on some simulated subjects EM settles on a poor "
        "solution and agreement drops — that is shown, not hidden."
    )


# --------------------------------------------------------- data-quality gate #
st.subheader("Data-quality gate")
st.caption(
    "Before the HMM runs, the gate checks whether the log can carry hidden states at all. "
    "Both inputs below are simulated."
)
import datetime as _dt  # noqa: E402

choice = st.radio("Input", ["Simulated wearable signals", "Simulated hand-written diary"],
                  horizontal=True, key="gate_input")
if choice.startswith("Simulated wearable"):
    q = check_quality(r["signals"], dates=[_dt.date(2026, 1, 1) + _dt.timedelta(days=i)
                                           for i in range(n_days)])
else:
    cols, qdates = generate_hand_logged(n_days=240, seed=int(seed))
    q = check_quality(cols, dates=qdates)
box = {"ok": st.success, "warn": st.warning, "fail": st.error}[q.verdict]
box(f"Verdict: {q.verdict.upper()} — " + " ".join(q.reasons))
st.dataframe(
    [{"column": c.name, "flags": "; ".join(c.flags) or "—",
      "most common value": c.top_value, "share of days": f"{c.top_share*100:.0f}%",
      "missing": f"{c.missing_share*100:.0f}%"} for c in q.columns],
    hide_index=True, width="stretch",
)
