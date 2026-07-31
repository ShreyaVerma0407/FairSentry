"""
data_gen.py
-----------
Simulates a deployed classifier's live data stream (like a loan/income approval
system) with:
  - a sensitive attribute (GROUP: A / B) that is NOT visible to the monitor
    (mimics real deployments where race/gender can't legally be collected)
  - a proxy feature (REGION) that correlates with GROUP but isn't a perfect
    giveaway (mimics BISG-style proxy inference used by real regulators)
  - true labels that only become available after a DELAY (mimics real-world
    label latency, e.g. loan default takes months to observe)
  - a fairness drift deliberately injected at a known point in time, so we can
    measure how fast each monitoring method detects it (ground truth for eval)
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

N_TRAIN = 300        # historical labeled window used to build the model + proxies
N_STREAM = 2200       # live deployment stream length
DRIFT_POINT = 800     # step (within the stream) where real-world fairness drift starts
LABEL_DELAY = 150     # steps before a true label becomes available
N_REGIONS = 5


def _generate_block(n, drifted=False, rng=RNG):
    age = rng.normal(38, 10, n).clip(18, 70)
    education_years = rng.normal(13, 3, n).clip(6, 20)
    hours_per_week = rng.normal(40, 8, n).clip(10, 80)
    occupation = rng.integers(0, 4, n)          # 4 occupation categories
    region = rng.integers(0, N_REGIONS, n)       # 5 regions

    # GROUP is correlated with region (regions 3,4 skew towards group B)
    # but region is NOT a perfect proxy -> proxy model will be imperfect, realistic
    p_group_b = np.where(region >= 3, 0.75, 0.25)
    group = (rng.random(n) < p_group_b).astype(int)  # 0 = A, 1 = B

    # True underlying process generating income label
    logit = (
        0.04 * (age - 38)
        + 0.35 * (education_years - 13)
        + 0.02 * (hours_per_week - 40)
        + 0.3 * (occupation == 2)
        - 0.2 * (occupation == 0)
    )

    if drifted:
        # Real-world prevalence shift: group B applicants' true qualification
        # rate drops (e.g. a recession hits sectors group B is concentrated in)
        # NOTE: the deployed model is FROZEN and never sees this change directly-
        # this is exactly the "hospital 2019 vs 2023" scenario from the literature.
        logit = logit - 1.8 * group
    else:
        logit = logit - 0.15 * group  # small baseline gap, not zero (real world isn't perfectly fair either)

    prob = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < prob).astype(int)

    return pd.DataFrame({
        "age": age,
        "education_years": education_years,
        "hours_per_week": hours_per_week,
        "occupation": occupation,
        "region": region,
        "group": group,     # HIDDEN from the monitor after training window
        "y_true": y,
    })


def make_datasets():
    train_df = _generate_block(N_TRAIN, drifted=False)

    stream_parts = []
    for step in range(N_STREAM):
        drifted = step >= DRIFT_POINT
        row = _generate_block(1, drifted=drifted)
        row["step"] = step
        stream_parts.append(row)
    stream_df = pd.concat(stream_parts, ignore_index=True)

    # label becomes visible to the monitor only after LABEL_DELAY steps
    stream_df["label_visible_at"] = stream_df["step"] + LABEL_DELAY

    return train_df, stream_df


if __name__ == "__main__":
    train_df, stream_df = make_datasets()
    print("Train shape:", train_df.shape)
    print("Stream shape:", stream_df.shape)
    print(train_df.head())
