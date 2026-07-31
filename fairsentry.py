"""
fairsentry.py
-------------
The full prototype pipeline. Plain-language summary of every step is in the
comments so this doubles as a walkthrough of the method.

STEP 1: Train the frozen deployed classifier (the thing being monitored).
STEP 2: Train the two "helper/proxy" models used once the classifier is live:
          - group_proxy_model : guesses the hidden sensitive attribute (GROUP)
            from features that ARE visible (region, occupation, hours).
          - (labels for the delayed-EOG monitor come from the real label once
            it finally arrives after LABEL_DELAY steps - no proxy needed for
            that part, delay is simulated directly)
STEP 3: Walk through the live stream window-by-window (window = 50 arrivals).
          For every window compute:
            - Demographic Parity Gap (DPG) using PREDICTIONS + PROXY group
              (available immediately, no label needed)
            - Equal Opportunity Gap (EOG) using DELAYED TRUE labels + PROXY group
              (only computable once labels for that window have arrived)
STEP 4: Feed both signals into a Page-Hinkley change detector (a well
          established, simple sequential drift-detection test) to flag the
          moment the gap has genuinely shifted, not just noise.
STEP 5: When a flag fires, run root-cause attribution: brute-force check
          slices (region x occupation-bucket) to find which slice's fairness
          gap moved the most, and check whether the shift looks like covariate
          drift, prevalence drift, or concept drift.
STEP 6: Compare against 3 baselines: an "oracle" monitor (has real labels/
          group instantly), a "periodic audit" monitor (checks fairness only
          every 250 steps, common current practice), and "no monitoring".
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import json

from data_gen import make_datasets, DRIFT_POINT, LABEL_DELAY

WINDOW = 50        # how often we re-check (a new "reading" every 50 arrivals)
ROLL = 300         # how much history each reading is averaged over (reduces noise)
PH_DELTA = 0.015   # Page-Hinkley sensitivity (small = more sensitive)
PH_LAMBDA = 0.30   # Page-Hinkley alarm threshold
WARMUP_WINDOWS = 8  # ignore alarms in the first N windows while PH's running mean settles


# ---------------------------------------------------------------------------
# STEP 1 & 2: train the frozen classifier + the proxy group-guesser
# ---------------------------------------------------------------------------
def train_models(train_df):
    feat_cols = ["age", "education_years", "hours_per_week", "occupation"]
    X = train_df[feat_cols].values
    y = train_df["y_true"].values

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)

    # Proxy group model: predicts hidden GROUP using only features that remain
    # visible at deployment time (region + occupation + hours). This mimics
    # real proxy techniques (e.g. BISG used by regulators for fair-lending audits).
    proxy_feat_cols = ["region", "occupation", "hours_per_week"]
    Xp = train_df[proxy_feat_cols].values
    yp = train_df["group"].values
    group_proxy = LogisticRegression(max_iter=1000)
    group_proxy.fit(Xp, yp)

    return clf, group_proxy, feat_cols, proxy_feat_cols


# ---------------------------------------------------------------------------
# Page-Hinkley sequential drift detector (classic, simple, well-cited method)
# ---------------------------------------------------------------------------
class PageHinkley:
    def __init__(self, delta=PH_DELTA, lam=PH_LAMBDA):
        self.delta = delta
        self.lam = lam
        self.reset()

    def reset(self):
        self.mean = 0.0
        self.n = 0
        self.sum_ph = 0.0
        self.min_ph = 0.0

    def update(self, x):
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.sum_ph += x - self.mean - self.delta
        self.min_ph = min(self.min_ph, self.sum_ph)
        ph_value = self.sum_ph - self.min_ph
        alarm = ph_value > self.lam
        return alarm, ph_value


# ---------------------------------------------------------------------------
# STEP 3 + 4: run the monitor over the stream
# ---------------------------------------------------------------------------
def run_monitor(stream_df, clf, group_proxy, feat_cols, proxy_feat_cols,
                 use_true_group=False, use_true_label_instantly=False):
    """
    Returns a per-window DataFrame of fairness-gap signals and drift alarms.
    use_true_group=True + use_true_label_instantly=True  -> ORACLE monitor
    both False                                           -> FAIRSENTRY (ours)
    """
    n = len(stream_df)
    preds = clf.predict(stream_df[feat_cols].values)

    if use_true_group:
        group_est = stream_df["group"].values
    else:
        group_est = group_proxy.predict(stream_df[proxy_feat_cols].values)

    ph_dpg = PageHinkley()
    ph_eog = PageHinkley()

    rows = []
    dpg_alarm_step, eog_alarm_step = None, None

    for w_i, start in enumerate(range(0, n, WINDOW)):
        end = min(start + WINDOW, n)
        step_now = end - 1  # "current time" = last arrival in this window

        if w_i == WARMUP_WINDOWS:
            # official monitoring starts fresh here - don't let warmup-period
            # noise pollute the cumulative statistic used for real detection
            ph_dpg.reset()
            ph_eog.reset()

        # DPG uses a ROLLING window of recent predictions (larger sample -> smoother, less noisy signal)
        dpg_start = max(0, end - ROLL)
        idx = np.arange(dpg_start, end)

        w_preds = preds[idx]
        w_group = group_est[idx]

        # --- Demographic Parity Gap: needs predictions + group only, no labels ---
        rate_a = w_preds[w_group == 0].mean() if (w_group == 0).any() else np.nan
        rate_b = w_preds[w_group == 1].mean() if (w_group == 1).any() else np.nan
        dpg = abs(rate_a - rate_b) if not (np.isnan(rate_a) or np.isnan(rate_b)) else 0.0

        # --- Equal Opportunity Gap: needs TRUE labels -> only usable once they arrive ---
        # By the time "step_now" is reached, labels have only arrived for an
        # OLDER rolling window (the most recent LABEL_DELAY steps are too
        # fresh - their labels haven't shown up yet).
        if use_true_label_instantly:
            eog_idx = idx
        else:
            delayed_end = end - LABEL_DELAY
            delayed_start = max(0, delayed_end - ROLL)
            if delayed_end <= 0:
                eog_idx = np.array([], dtype=int)
            else:
                eog_idx = np.arange(delayed_start, delayed_end)

        eog = np.nan
        if len(eog_idx) > 20:
            v_preds = preds[eog_idx]
            v_group = group_est[eog_idx]
            v_true = stream_df["y_true"].values[eog_idx]

            def rate(g, label_val):
                mask = (v_group == g) & (v_true == label_val)
                if mask.sum() == 0:
                    return np.nan
                return v_preds[mask].mean()

            tpr_a, tpr_b = rate(0, 1), rate(1, 1)   # true positive rate per group
            fpr_a, fpr_b = rate(0, 0), rate(1, 0)   # false positive rate per group

            def ppv(g):  # Predictive Parity: of those PREDICTED positive, how many really are?
                mask = (v_group == g) & (v_preds == 1)
                if mask.sum() == 0:
                    return np.nan
                return v_true[mask].mean()
            ppv_a, ppv_b = ppv(0), ppv(1)

            gaps = []
            if not (np.isnan(tpr_a) or np.isnan(tpr_b)):
                gaps.append(abs(tpr_a - tpr_b))
            if not (np.isnan(fpr_a) or np.isnan(fpr_b)):
                gaps.append(abs(fpr_a - fpr_b))
            # Predictive Parity gap is theoretically the one that reacts to a
            # pure prevalence shift (see Fairness Under Group-Conditional
            # Prior Probability Shift literature): equalized odds can stay
            # roughly invariant while PPV moves, because fewer real positives
            # in Group B means a smaller share of the model's "yes" decisions
            # for Group B are actually correct.
            if not (np.isnan(ppv_a) or np.isnan(ppv_b)):
                gaps.append(abs(ppv_a - ppv_b))
            if gaps:
                eog = max(gaps)

        dpg_alarm, dpg_val = ph_dpg.update(dpg)
        eog_alarm, eog_val = (False, np.nan)
        if not np.isnan(eog):
            eog_alarm, eog_val = ph_eog.update(eog)

        # ignore alarms while the detector's running baseline is still settling
        if w_i < WARMUP_WINDOWS:
            dpg_alarm, eog_alarm = False, False

        if dpg_alarm and dpg_alarm_step is None:
            dpg_alarm_step = step_now
        if eog_alarm and eog_alarm_step is None:
            eog_alarm_step = step_now

        rows.append(dict(step=step_now, dpg=dpg, eog=eog,
                          dpg_ph=dpg_val, eog_ph=eog_val,
                          dpg_alarm=dpg_alarm, eog_alarm=eog_alarm))

    return pd.DataFrame(rows), dpg_alarm_step, eog_alarm_step


# ---------------------------------------------------------------------------
# STEP 5: root-cause attribution once a drift alarm has fired
# ---------------------------------------------------------------------------
def root_cause_analysis(stream_df, clf, group_proxy, feat_cols, proxy_feat_cols,
                         alarm_step, pre_span=350, post_span=300, baseline_end=DRIFT_POINT):
    preds_all = clf.predict(stream_df[feat_cols].values)
    group_est_all = group_proxy.predict(stream_df[proxy_feat_cols].values)

    post_window = stream_df[(stream_df["step"] > alarm_step - post_span) & (stream_df["step"] <= alarm_step)]
    pre_window = stream_df[(stream_df["step"] > baseline_end - pre_span) & (stream_df["step"] <= baseline_end)]

    def slice_gap(df_slice):
        idx = df_slice.index.values
        preds = preds_all[idx]
        grp = group_est_all[idx]
        if (grp == 0).sum() == 0 or (grp == 1).sum() == 0:
            return np.nan
        return abs(preds[grp == 0].mean() - preds[grp == 1].mean())

    results = []
    for region_val in sorted(stream_df["region"].unique()):
        for occ_val in sorted(stream_df["occupation"].unique()):
            pre_slice = pre_window[(pre_window.region == region_val) & (pre_window.occupation == occ_val)]
            post_slice = post_window[(post_window.region == region_val) & (post_window.occupation == occ_val)]
            if len(pre_slice) < 5 or len(post_slice) < 5:
                continue
            pre_gap = slice_gap(pre_slice)
            post_gap = slice_gap(post_slice)
            if np.isnan(pre_gap) or np.isnan(post_gap):
                continue
            results.append(dict(region=region_val, occupation=occ_val,
                                 pre_gap=pre_gap, post_gap=post_gap,
                                 delta=post_gap - pre_gap))

    if len(results) == 0:
        return pd.DataFrame(columns=["region", "occupation", "pre_gap", "post_gap", "delta"]), "Insufficient data for slice analysis", 0.0, 0.0
    slice_df = pd.DataFrame(results).sort_values("delta", ascending=False)

    # crude drift-type classification -----------------------------------
    # covariate drift check: did feature distributions change?
    feat_shift = {}
    for col in ["age", "education_years", "hours_per_week"]:
        feat_shift[col] = abs(post_window[col].mean() - pre_window[col].mean()) / (pre_window[col].std() + 1e-9)
    covariate_drift_score = max(feat_shift.values())

    # prevalence drift check: did the *observed* positive-label rate per
    # group change, among windows where labels are already visible?
    def label_rate(df_slice, group_col_vals):
        idx = df_slice.index.values
        grp = group_est_all[idx]
        y = df_slice["y_true"].values
        rates = {}
        for g in [0, 1]:
            m = grp == g
            rates[g] = y[m].mean() if m.sum() > 0 else np.nan
        return rates

    pre_rates = label_rate(pre_window, group_est_all)
    post_rates = label_rate(post_window, group_est_all)
    prevalence_shift_b = abs(post_rates.get(1, np.nan) - pre_rates.get(1, np.nan))

    if prevalence_shift_b > 0.15 and covariate_drift_score < 1.0:
        drift_type = "Prevalence / label-rate drift (real-world outcome rate changed for one group)"
    elif covariate_drift_score >= 1.0:
        drift_type = "Covariate drift (input feature distributions changed)"
    else:
        drift_type = "Concept drift (feature-outcome relationship changed)"

    return slice_df.head(5), drift_type, covariate_drift_score, prevalence_shift_b


# ---------------------------------------------------------------------------
# STEP 6: baselines for comparison
# ---------------------------------------------------------------------------
def periodic_audit_detection(stream_df, clf, feat_cols, threshold=0.25, audit_every=250):
    preds = clf.predict(stream_df[feat_cols].values)
    n = len(stream_df)
    for audit_step in range(audit_every, n, audit_every):
        idx = np.arange(max(0, audit_step - audit_every), audit_step)
        grp = stream_df["group"].values[idx]  # periodic audits assume a one-off manual review WITH real group data
        p = preds[idx]
        if (grp == 0).sum() == 0 or (grp == 1).sum() == 0:
            continue
        gap = abs(p[grp == 0].mean() - p[grp == 1].mean())
        if gap > threshold:
            return audit_step
    return None


if __name__ == "__main__":
    train_df, stream_df = make_datasets()
    clf, group_proxy, feat_cols, proxy_feat_cols = train_models(train_df)

    # Check proxy group model quality (how good is our "guess the group" model?)
    proxy_acc = (group_proxy.predict(train_df[proxy_feat_cols].values) == train_df["group"].values).mean()
    print(f"Proxy group-guesser training accuracy: {proxy_acc:.3f}")

    fairsentry_df, dpg_alarm, eog_alarm = run_monitor(
        stream_df, clf, group_proxy, feat_cols, proxy_feat_cols,
        use_true_group=False, use_true_label_instantly=False)

    oracle_df, oracle_dpg_alarm, oracle_eog_alarm = run_monitor(
        stream_df, clf, group_proxy, feat_cols, proxy_feat_cols,
        use_true_group=True, use_true_label_instantly=True)

    periodic_alarm = periodic_audit_detection(stream_df, clf, feat_cols)

    print(f"\nTrue injected drift point: step {DRIFT_POINT}")
    print(f"FairSentry  - DPG alarm at step: {dpg_alarm}  (delay={dpg_alarm - DRIFT_POINT if dpg_alarm else None})")
    print(f"FairSentry  - EOdds alarm at step: {eog_alarm}  (delay={eog_alarm - DRIFT_POINT if eog_alarm else None})")
    print(f"Oracle      - DPG alarm at step: {oracle_dpg_alarm}  (delay={oracle_dpg_alarm - DRIFT_POINT if oracle_dpg_alarm else None})")
    print(f"Oracle      - EOdds alarm at step: {oracle_eog_alarm}  (delay={oracle_eog_alarm - DRIFT_POINT if oracle_eog_alarm else None})")
    print(f"Periodic audit (every 250 steps, needs real group data) alarm at step: {periodic_alarm}  (delay={periodic_alarm - DRIFT_POINT if periodic_alarm else None})")

    alarm_for_rootcause = dpg_alarm or eog_alarm
    if alarm_for_rootcause:
        slice_df, drift_type, cov_score, prev_shift = root_cause_analysis(
            stream_df, clf, group_proxy, feat_cols, proxy_feat_cols, alarm_for_rootcause)
        print("\nTop suspicious slices (region, occupation) by fairness-gap increase:")
        print(slice_df.to_string(index=False))
        print(f"\nDiagnosed drift type: {drift_type}")
        print(f"(covariate shift score={cov_score:.3f}, prevalence shift group B={prev_shift:.3f})")

    # save everything needed for plotting / report
    fairsentry_df.to_csv("outputs/fairsentry_signal.csv", index=False)
    oracle_df.to_csv("outputs/oracle_signal.csv", index=False)
    summary = dict(
        drift_point=DRIFT_POINT,
        label_delay=LABEL_DELAY,
        proxy_group_accuracy=proxy_acc,
        fairsentry_dpg_alarm=dpg_alarm, fairsentry_eog_alarm=eog_alarm,
        oracle_dpg_alarm=oracle_dpg_alarm, oracle_eog_alarm=oracle_eog_alarm,
        periodic_audit_alarm=periodic_alarm,
    )
    if alarm_for_rootcause:
        summary["drift_type"] = drift_type
        summary["top_slice"] = slice_df.iloc[0].to_dict() if len(slice_df) else None
    with open("outputs/summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("\nSaved signals + summary to outputs/")
