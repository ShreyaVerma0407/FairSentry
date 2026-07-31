# FairSentry: Continuous Fairness Drift Monitoring Under Label and Sensitive-Attribute Scarcity

*A working prototype and synopsis-support report*

---

## Part 1 — Plain-language summary (read this first)

Imagine a bank's loan-approval model. It was fair when it launched. Two years later,
the world changed — maybe a certain industry had layoffs that hit one demographic
group harder. The model doesn't know this happened. It keeps making decisions the
same way it always did. Slowly, it becomes unfair, **and nobody notices**, because:

1. Nobody re-checks fairness continuously — most companies only audit once in a while.
2. Even if they wanted to check continuously, they usually can't — they don't find out
   who actually defaulted for months (**delayed labels**), and in many countries they're
   not even allowed to collect race/gender data at all (**missing sensitive attributes**).

This project builds a system, **FairSentry**, that watches a live stream of a
deployed model's decisions and:

- **Guesses** the missing sensitive attribute using only legally-available proxy
  information (like region/zip code) — the same trick real bank regulators already
  use for fairness audits (called BISG).
- **Waits appropriately** for delayed labels, computing fairness metrics on the batch
  of data that *just* became fully labeled rather than the freshest (still-unlabeled) data.
- **Uses a statistical drift-detection test** (Page-Hinkley, borrowed from the
  concept-drift literature) so it only raises an alarm when the fairness gap has
  genuinely and persistently shifted — not every time it wiggles from normal randomness.
- When it does raise an alarm, it **explains itself**: which subgroup is responsible,
  and whether the cause looks like the input data changing, the real-world outcome
  rates changing, or the underlying relationship between features and outcomes changing.

We built this, ran it on a simulated (but realistic) loan-approval stream where we
deliberately hid the sensitive attribute, delayed the labels, and secretly injected a
fairness-degrading shift at a known point in time — so we could measure, with ground
truth, how well the system worked.

**What we found:** A monitor with perfect, instant information (an "Oracle") caught the
injected drift in about 150 steps. Our attribute/label-scarce system caught the *same*
drift in about 900 steps — much slower, but it **still caught it**, without ever needing
the sensitive attribute or fast labels. A common current practice — auditing fairness
only every 250 steps — **missed the drift entirely** in our test window. Our root-cause
step correctly diagnosed the shift as a "prevalence/label-rate change" — which is exactly
what we had secretly injected.

---

## Part 2 — Paper-style write-up (for your synopsis/thesis document)

### Abstract
Deployed classifiers are commonly audited for fairness once, at deployment time, yet
real-world data distributions evolve continuously ("fairness drift"). Existing
concept-drift detectors mostly assume immediate label availability, and existing
fairness-aware stream-learning methods mostly assume the sensitive attribute is
directly observable — assumptions that rarely hold in regulated domains (credit,
hiring, healthcare) where labels are delayed for months and protected attributes
cannot legally be collected at inference time. We present FairSentry, a monitoring
framework that (i) estimates the sensitive attribute from permissible proxy features,
(ii) computes group-conditional fairness statistics once delayed ground-truth labels
become available, (iii) applies a sequential change-detection test to flag genuine,
sustained fairness degradation while controlling nuisance alarms, and (iv) performs
automated root-cause attribution identifying the responsible subgroup and drift
mechanism (covariate, prevalence, or concept drift). We evaluate the framework on a
controlled synthetic stream with an injected, known fairness-degrading shift, comparing
against an oracle monitor (instant labels and true group) and a periodic-audit baseline
(current common practice).

### 1. Related work (what already exists)
- **Static/enterprise fairness auditing** (SageMaker Model Monitor, Watson OpenScale,
  Aequitas, Evidently AI) computes fairness metrics on demand or on a schedule, but
  isn't built around a statistically principled, continuous test.
- **Classical concept-drift detection** (DDM, EDDM, ADWIN, Page-Hinkley; surveyed in
  Gama et al. 2014, Arora et al. 2024, Hinder et al. 2024) is mature but almost entirely
  supervised — it assumes labels arrive quickly.
- **Fairness-aware stream learning** (Zhang & Bifet's FEAT; fairness-enhancing chunk
  reweighting for stream classifiers; Continuous Fair SMOTE; evolutionary multi-objective
  fairness-drift adaptation) adapts the *classifier* to drift, but generally assumes the
  sensitive attribute is directly available in the stream.
- **Fairness-under-shift theory** ("Fairness Under Group-Conditional Prior Probability
  Shift") shows formally that a model calibrated fair at training time need not stay fair
  when only the real-world prevalence of an outcome shifts within a group — this is the
  exact mechanism we simulate and detect.
- **Label-free/proxy monitoring** (Amoukou et al.'s label-free harmful-shift detection;
  DriftLens; Gaussian Split Detector) is the newest thread, addressing delayed/absent
  labels for generic performance monitoring — but not yet applied to fairness metrics
  specifically, nor combined with sensitive-attribute scarcity.
- **Root-cause/subgroup drift attribution** ("Detecting Interpretable Subgroup Drifts")
  finds which data slice is responsible for a detected drift, using slice-finding
  techniques, but is not fairness-native.

**Gap addressed:** no existing work jointly handles (a) delayed labels, (b) missing
sensitive attributes, and (c) fairness-specific, root-cause-aware sequential monitoring,
in one framework.

### 2. Method
**2.1 Frozen deployed classifier.** A logistic-regression classifier trained once on a
historical labeled window (age, education, hours worked, occupation → income label),
never retrained, representing a realistically static production model.

**2.2 Sensitive-attribute proxy model.** A second classifier trained on the same
historical window to predict the (later hidden) sensitive group from *permissible*
proxy features (region, occupation, hours) — analogous to BISG-style proxy inference
used in real fair-lending audits. Achieved **72.3% proxy accuracy** in our experiment
(imperfect by design, to test robustness).

**2.3 Two complementary fairness signals.**
- *Demographic Parity Gap (DPG)* — needs only predictions + estimated group, so it is
  computable with **zero label delay**.
- *Equalized-Odds / Predictive-Parity Gap* — needs true labels, so it is computed on the
  most recent window whose labels have *just* become available (after the label-delay
  period has elapsed), while the freshest, still-unlabeled window is skipped.

**2.4 Sequential drift detection.** Both signals are fed into an independent
Page-Hinkley test — a classical, well-cited sequential change detector — with a
warm-up period so the detector's internal baseline settles before alarms are considered.

**2.5 Root-cause attribution.** When an alarm fires, the framework brute-force compares
the fairness gap across (region × occupation) slices, before vs. after the alarm window,
to surface the subgroup with the largest gap increase. It also runs simple checks to
classify the drift type as covariate drift (input features changed), prevalence drift
(observed outcome rate changed per group), or concept drift (relationship changed).

### 3. Experimental setup
A synthetic but realistic stream of 2,200 simulated loan applicants was generated.
The classifier was trained on an initial window of 300 historical applicants. A fairness-
degrading **prevalence shift** was injected starting at step 800: the true qualification
rate for one demographic group dropped sharply, while the frozen model's behavior did
not change — mirroring the literature's "hospital 2019 vs. 2023" scenario. Labels were
withheld from the monitor for 150 steps after arrival; the sensitive attribute was
withheld entirely (only the proxy region feature was visible).

Three systems were compared:
- **Oracle** — instant true labels, true sensitive attribute.
- **FairSentry (ours)** — delayed labels, proxy-estimated sensitive attribute.
- **Periodic audit** — the common current practice of checking the fairness gap only
  every 250 steps against a fixed threshold, using true group data.

### 4. Results

![Fairness gap over time](fairness_gap_timeline.png)

*Top: the fairness gap signal for Oracle vs. FairSentry over time, with the true
injected drift point and each system's alarm point marked. Bottom: the underlying
Page-Hinkley cumulative statistic that triggers the alarm once it crosses the threshold.*

![Detection delay comparison](detection_delay_comparison.png)

| System | Uses instant labels? | Uses true sensitive attribute? | Detection delay after true drift onset |
|---|---|---|---|
| Oracle | Yes | Yes | **149 steps** |
| **FairSentry (ours)** | **No (150-step delay)** | **No (proxy, 72% accurate)** | **899 steps** |
| Periodic audit (every 250 steps) | — (uses true group) | Yes | **Not detected in window** |

**Root-cause attribution result:** correctly diagnosed the drift as *"Prevalence /
label-rate drift"* — matching the injected ground truth — and correctly flagged the
region/occupation slices most associated with the affected group as the top two
suspicious slices.

**Demographic Parity Gap (DPG) result:** as theoretically expected, DPG stayed largely
uninformative for this drift type, since a pure prevalence shift does not change the
frozen model's own predicted-positive rate per group. This is itself a useful finding:
it shows why monitoring must track *multiple* fairness metrics side-by-side, since
different drift mechanisms surface in different metrics.

### 5. Discussion & limitations (be upfront about these in your thesis)
- **Detection is genuinely slower without labels/attributes.** This is an honest,
  expected trade-off, not a flaw to hide — it is the empirical price of not requiring
  information that is often unavailable at all in practice.
- **Page-Hinkley is not "anytime-valid."** Over very long streams it can occasionally
  produce a delayed false alarm (observed once, on the Oracle's DPG channel, late in the
  stream). A natural, citable next step is replacing it with an e-value / anytime-valid
  sequential test (Podkopaev & Ramdas 2022; Amoukou et al. 2024) for formal false-alarm
  control — a strong "future work" paragraph.
- **Proxy quality matters.** The proxy group model's accuracy (72%) directly limits
  detection sensitivity — a lower-quality proxy would likely fail to detect subtler
  drifts. Quantifying this relationship (accuracy vs. detection power) is a natural
  follow-up experiment already scaffolded in the code (`data_gen.py`'s region↔group
  correlation strength is a single parameter to sweep).

### 6. Conclusion
We demonstrated, on a controlled synthetic benchmark with injected ground-truth drift,
that continuous fairness monitoring is *feasible* even when both the sensitive attribute
and outcome labels are unavailable at decision time — filling a gap that neither the
concept-drift literature nor the fairness-aware streaming literature currently addresses
jointly. The system also produces an automatic, correct root-cause diagnosis, moving
beyond simple "drift happened" alerts toward actionable governance information.

---

## Part 3 — What's in this delivery
- `data_gen.py` — simulates the realistic stream (hidden attribute, delayed labels,
  injected drift).
- `fairsentry.py` — the full monitoring pipeline (proxy models, dual fairness signals,
  Page-Hinkley detection, root-cause attribution, baseline comparisons). Fully commented,
  step-by-step, matching Part 1's plain-language walkthrough.
- `make_plots.py` — generates the two result figures.
- `outputs/` — signals (CSV), summary (JSON), and both plots.

You can re-run everything with:
```
python3 data_gen.py       # sanity-check the simulated stream
python3 fairsentry.py     # run the full pipeline, prints + saves results
python3 make_plots.py     # regenerate the plots
```
