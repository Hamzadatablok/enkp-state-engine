# ENKP State Engine

**Probabilistic hidden-state estimation for wearable biosignals** — Hidden Markov phase tracking, Bayesian recovery scoring with calibrated uncertainty, and personal-baseline normalization, implemented from scratch in NumPy/SciPy.

Part of the **ENKP / NCWP** research programme (Neuro-Cognitive Predictive Framework).

---

## Why this exists

Consumer health wearables (Oura, Whoop, Apple Health, Fitbit) do **not** measure hormones, recovery, or "readiness" directly — a ring cannot draw blood. They *infer a hidden biological state from noisy proxy signals*:

> `f( skin-temp, HRV, resting-HR, respiration, sleep )  →  hidden physiological state`

The mathematics is identical whether the hidden state is a **menstrual-cycle phase** (Menstrual → Follicular → Ovulatory → Luteal) or an **athletic recovery phase** (Recovered → Loading → Peaked-Strain → Fatigued). One state-estimation engine serves both problems. This repository is a compact, transparent implementation of that engine.

It is built to demonstrate three things a serious biosignal ML role requires:

1. **Personal-baseline normalization** — never feed a model a raw `HRV = 45 ms`. What carries signal is the deviation from *this person's own* recent baseline.
2. **Hidden-state modelling** — the true state is latent; observations are noisy. A Hidden Markov Model formalises exactly that.
3. **Calibrated uncertainty** — biology is noisy, so the model outputs a *credible interval* (`recovery 63 ± 11`), never false precision.

---

## What it produces

![demo overview](assets/demo_overview.png)

*Top:* raw proxy signals (noisy, with device-off gaps). *Middle:* HMM posterior probability over the hidden phase for every day — a probabilistic answer, e.g. "72% Peaked-Strain". *Bottom:* Bayesian recovery/readiness score with a 95% credible band that widens where the model is less certain.

A per-day "wearable card":

```
Day 119 | phase: Recovered (100%) | recovery: 78.3  [63 – 94]
```

---

## The methodology

### 1. Personal-baseline normalization (`normalization.py`)
Causal (past-only) rolling / EWMA baseline per user, then delta-from-baseline and personal z-scores. A value of `+1.5` means *"1.5 personal standard deviations above this user's own recent norm"* — directly comparable across users and features, and safe to run online on-device.

### 2. Gaussian Hidden Markov Model — from scratch (`hmm.py`)
No `hmmlearn` dependency, on purpose:
- **log-space Forward–Backward** → posterior `P(phase | data)` for every day
- **Viterbi** → most likely phase *path*
- **Baum–Welch (EM)** → unsupervised parameter learning, with k-means++ initialisation and Dirichlet-smoothed transitions to avoid collapsed states

### 3. Bayesian recovery model (`bayesian_recovery.py`)
Conjugate Bayesian linear regression giving a full predictive distribution `y* ~ N(μ(x*), σ²(x*))`. The predictive variance grows where data is sparse, so the confidence band widens automatically when the model extrapolates — the same principle behind Bayesian Neural Networks and Gaussian Processes, kept transparent.

### 4. Synthetic data (`signals.py`)
Physiologically plausible synthetic biosignals driven by a known latent phase, so the public repo exposes **no real subject's private physiology**. The engine is the artefact, not the data.

---

## Quickstart

```bash
git clone https://github.com/hamzadatablock/enkp-state-engine.git
cd enkp-state-engine
pip install -e ".[demo]"
python examples/demo.py            # writes assets/demo_overview.png
pytest -q                          # 12 tests
```

```python
from enkp_state import StateEstimationPipeline, generate_subject

signals, _ = generate_subject(n_days=120, seed=7)   # or your own dict of arrays
pipe = StateEstimationPipeline().fit(signals)

for day in pipe.estimate()[-3:]:
    print(day.day, day.most_likely_phase, round(day.recovery_mean, 1),
          (round(day.recovery_lo), round(day.recovery_hi)))
```

Bring your own data by passing a dict of daily arrays:
`{"hrv": [...], "rhr": [...], "skin_temp": [...], "resp_rate": [...], "sleep_quality": [...]}`.

---

## Project structure

```
enkp-state-engine/
├── src/enkp_state/
│   ├── normalization.py     # personal baselines, z-scores, delta-from-baseline
│   ├── signals.py           # synthetic biosignal generator + preprocessing
│   ├── hmm.py               # Gaussian HMM: forward-backward, Viterbi, Baum-Welch
│   ├── bayesian_recovery.py # conjugate Bayesian regression w/ predictive variance
│   └── pipeline.py          # end-to-end state-estimation pipeline
├── examples/demo.py         # runnable demo + visualization
├── tests/test_engine.py     # 12 pytest cases
└── assets/demo_overview.png
```

---

## Relationship to the ENKP / NCWP research

**NCWP** (Neuro-Cognitive Workload/Wellness Profile) describes the *present* instantaneous neuromuscular-cognitive state; **ENKP** *anticipates* the future via a longitudinal predictive protocol. This engine is the probabilistic state-estimation layer of that programme: it turns raw longitudinal biosignals into (a) a hidden-state posterior and (b) an uncertainty-aware readiness forecast. The same machinery generalises directly to women's-health cycle tracking, which is why it doubles as a portfolio piece for wearable / digital-health roles.

---

## Roadmap

- [ ] Swap the demo recovery target for labelled athlete outcomes (session RPE, performance)
- [ ] Add a Kalman / state-space smoother as an alternative to the HMM
- [ ] Global-then-personal transfer learning (fit on a cohort, fine-tune per user over the first 2–3 cycles)
- [ ] Streamlit dashboard for the daily cards

---

## License

MIT © Hamza El Ouahdani — see [LICENSE](LICENSE).

> Data-science × health/sports-science. AI engineer building at the intersection of physiology and machine learning.
