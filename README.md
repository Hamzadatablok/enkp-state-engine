# ENKP State Engine

[![tests](https://github.com/Hamzadatablok/enkp-state-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/Hamzadatablok/enkp-state-engine/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Probabilistic hidden-state estimation for wearable-style biosignals.** Personal-baseline normalization, a Hidden Markov Model written from scratch (forward–backward, Viterbi, Baum–Welch), and a Bayesian recovery score that reports its own uncertainty. NumPy + SciPy only.

Part of the **ENKP / NCWP** research programme.

> **Scope.** Early-stage research prototype. Every number below comes from **simulated** data. It is not a medical device and makes no clinical or diagnostic claims.

---

## Run it in one command

```bash
git clone https://github.com/Hamzadatablok/enkp-state-engine.git
cd enkp-state-engine
pip install -e ".[dev,app]"

enkp-demo                           # figure + daily cards in the terminal
streamlit run app/streamlit_app.py  # interactive dashboard
pytest -q                           # 26 tests
python examples/benchmark.py        # reproduces the numbers below
```

`enkp-demo` prints cards like these, each next to the simulated truth so you can see where the model is right and where it misses:

```
Day 118 | live: Peaked-Strain   98% | recovery  50.4 [  43–  57] | truth: Peaked-Strain ok
Day 119 | live: Peaked-Strain  100% | recovery  58.3 [  51–  65] | truth: Peaked-Strain ok

Phase agreement with simulated truth: 78% reviewed, 80% live (chance = 25%). 95% interval coverage: 98%.
```

---

## What it produces

![demo overview](assets/demo_overview.png)

1. **Observed signals:** noisy, with days where the device was off.
2. **Hidden-phase probabilities:** for every day, `P(phase | data)`, a probability for each phase instead of a single label.
3. **Inferred vs simulated truth:** the simulator knows the real phase, so the model can be checked honestly.
4. **Recovery score with a 95% credible interval:** the band says how sure the model is.

The **dashboard** (`streamlit run app/streamlit_app.py`) lets you change the simulated person (seed, length, phase duration, sensor noise, missing days) and the baseline mode, then shows today's card, agreement with the truth, interval coverage, a day-by-day inspector (live vs reviewed probabilities), the confusion matrix and the EM log-likelihood curve.

---

## How it works

```
raw daily signals ─► impute gaps ─► personal baseline z-scores ─► Gaussian HMM ─► phase probabilities
  (HRV, resting HR,                     (this person's own norm)      │                (reviewed + live)
   skin temp, resp,                                                   └─► Bayesian ─► recovery ± interval
   sleep quality)                                                         regression
```

| Module | What it does |
|---|---|
| `normalization.py` | Causal (past-only) rolling / EWMA baselines and personal z-scores. `+1.5` means "1.5 of this person's own standard deviations above their recent norm". |
| `hmm.py` | Gaussian HMM from scratch: log-space forward–backward (vectorized), Viterbi, Baum–Welch with k-means++ starts, several EM restarts (`n_init`), full or diagonal covariance, and `filter_proba` for live, past-only answers. |
| `bayesian_recovery.py` | Conjugate Bayesian linear regression. Predictive variance = noise + weight uncertainty, so the band widens where data is thin. |
| `pipeline.py` | End to end. Two baseline modes: **rolling** (past days only, safe for day-by-day use) and **history** (whole record, for looking back). |
| `metrics.py` | Phase agreement + confusion matrix, and interval coverage. Simulated data only. |
| `signals.py` | Simulator: a hidden phase drives five signals around a personal baseline, plus sensor noise and missing days. No real person's data is in this repo. |
| `demo.py`, `app/` | The `enkp-demo` command and the Streamlit dashboard. |

**Reviewed vs live.** The reviewed posterior `P(phase_t | all days)` also looks at days after `t`, which is ideal for looking back. On the morning of day `t` those days do not exist yet, so every estimate also carries `phase_probs_live = P(phase_t | days ≤ t)`, the answer a device could honestly show that day.

---

## Results on simulated data

25 simulated subjects × 120 days, seeds 0–24 (`python examples/benchmark.py`). Chance agreement is 25%.

| | Phase agreement (mean) | Median | Worst subject | Latest day right | 95% interval coverage |
|---|---|---|---|---|---|
| v0.1 | 47% | 47% | — | 2 / 25 | — |
| v0.2, rolling baseline (live-safe) | 66% | 69% | 46% | 14 / 25 | 97% |
| v0.2, whole-record baseline (review) | 92% | 98% | 27% | 24 / 25 | 96% |

What the table does **not** show: the data is simulated, so these numbers say the maths works when its assumptions hold, not that it works on real people. On 2 of the 25 subjects EM settles on a poor solution (one near-empty phase) and agreement drops to about 27%. The phase probabilities are often close to 100% even on days that are wrong, so they are more confident than they should be; calibrating them is on the roadmap.

---

## What changed in v0.2

- **Fixed: the latest day was wrong.** Smoothing used zero-padded convolution, which pulled the first and the last day about one third toward zero. The last day is the one a wearable reports as "today": in v0.1 it was right for only 2 of 25 simulated subjects. Smoothing is now edge-aware and ignores gaps, with a regression test.
- **Better defaults, measured:** 28-day baseline (a 14-day window is about one phase cycle long and absorbed the shifts we want to detect), no pre-smoothing before the HMM (its transition matrix already smooths over time), diagonal covariance and 5 EM restarts.
- **New:** live (filtered) probabilities, a whole-record review mode, evaluation metrics, the `enkp-demo` command, the Streamlit dashboard, a benchmark script and CI.
- **Faster:** forward–backward, Viterbi and the EM transition step are vectorized (about 4× faster, same results to floating-point precision, checked by a test against the loop version).
- Fixed: re-fitting an HMM no longer mixes two log-likelihood histories; the clone URL in the README.

---

## Use your own data

```python
from enkp_state import StateEstimationPipeline

signals = {"hrv": [...], "rhr": [...], "skin_temp": [...],
           "resp_rate": [...], "sleep_quality": [...]}      # one value per day, NaN for gaps
pipe = StateEstimationPipeline(normalization="rolling").fit(signals)

today = pipe.estimate()[-1]
print(today.phase_probs_live, today.recovery_mean, (today.recovery_lo, today.recovery_hi))
```

Phase names come from ordering the learned states by mean HRV. Without a labelled recovery target the score is trained on a synthetic target (see `pipeline._synthetic_recovery`); on real data pass your own, for example session RPE or performance.

---

## Relationship to the ENKP / NCWP research

**NCWP** (Neuro-Cognitive Workload/Wellness Profile) describes the *present* instantaneous neuromuscular-cognitive state; **ENKP** *anticipates* the future via a longitudinal predictive protocol. This engine is the probabilistic state-estimation layer of that programme: it turns longitudinal biosignals into (a) a hidden-state posterior and (b) an uncertainty-aware readiness estimate. The same machinery applies to other hidden-cycle problems, such as menstrual-cycle phase tracking.

---

## Roadmap

- [ ] Calibrate the phase probabilities (temperature scaling, or a sticky / semi-Markov HMM)
- [ ] Guard against near-empty states in EM (minimum occupancy, or a prior on state size)
- [ ] Replace the synthetic recovery target with labelled outcomes (session RPE, performance)
- [ ] Kalman / state-space smoother as an alternative to the HMM
- [ ] Fit on a cohort, then adapt per person over the first weeks
- [x] Streamlit dashboard for the daily cards

---

## License

MIT © Hamza El Ouahdani — see [LICENSE](LICENSE).
