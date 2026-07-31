import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

from data_gen import DRIFT_POINT, LABEL_DELAY

fs_df = pd.read_csv("outputs/fairsentry_signal.csv")
or_df = pd.read_csv("outputs/oracle_signal.csv")
with open("outputs/summary.json") as f:
    summary = json.load(f)

# ---------------------------------------------------------------- Plot 1 ---
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

axes[0].plot(or_df["step"], or_df["eog"], label="Oracle (true labels+group, instant)", color="#2b6cb0", marker="o", ms=3)
axes[0].plot(fs_df["step"], fs_df["eog"], label="FairSentry (proxy group, delayed labels)", color="#c05621", marker="o", ms=3)
axes[0].axvline(DRIFT_POINT, color="red", linestyle="--", label="True drift injected here")
if summary.get("oracle_eog_alarm") not in (None, "None"):
    axes[0].axvline(int(summary["oracle_eog_alarm"]), color="#2b6cb0", linestyle=":", label="Oracle alarm fires")
if summary.get("fairsentry_eog_alarm") not in (None, "None"):
    axes[0].axvline(int(summary["fairsentry_eog_alarm"]), color="#c05621", linestyle=":", label="FairSentry alarm fires")
axes[0].set_ylabel("Equalized-Odds / Predictive-Parity Gap")
axes[0].set_title("Fairness gap over time (higher = more unfair)")
axes[0].legend(fontsize=8, loc="upper left")

axes[1].plot(or_df["step"], or_df["eog_ph"], label="Oracle Page-Hinkley statistic", color="#2b6cb0")
axes[1].plot(fs_df["step"], fs_df["eog_ph"], label="FairSentry Page-Hinkley statistic", color="#c05621")
axes[1].axhline(0.30, color="gray", linestyle="--", label="Alarm threshold (FairSentry)")
axes[1].axvline(DRIFT_POINT, color="red", linestyle="--")
axes[1].set_xlabel("Stream step (simulated time)")
axes[1].set_ylabel("Cumulative drift statistic")
axes[1].legend(fontsize=8, loc="upper left")

plt.tight_layout()
plt.savefig("outputs/fairness_gap_timeline.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- Plot 2 ---
methods = ["Oracle\n(instant labels+group)", "FairSentry\n(delayed labels, proxy group)", "Periodic Audit\n(every 250 steps)"]
oracle_delay = int(summary["oracle_eog_alarm"]) - DRIFT_POINT if summary.get("oracle_eog_alarm") not in (None, "None") else None
fs_delay = int(summary["fairsentry_eog_alarm"]) - DRIFT_POINT if summary.get("fairsentry_eog_alarm") not in (None, "None") else None
periodic_delay = None  # did not detect within horizon

delays = [oracle_delay, fs_delay, periodic_delay]
plot_vals = [d if d is not None else 0 for d in delays]
colors = ["#2b6cb0", "#c05621", "#a0a0a0"]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(methods, plot_vals, color=colors)
for bar, d in zip(bars, delays):
    label = f"{d} steps" if d is not None else "Never detected\n(within horizon)"
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20, label,
             ha="center", fontsize=9)
ax.set_ylabel("Detection delay (steps after true drift onset)")
ax.set_title("Detection delay: Oracle vs FairSentry vs Naive Periodic Audit")
ax.set_ylim(0, max(plot_vals) * 1.3 + 200)
plt.tight_layout()
plt.savefig("outputs/detection_delay_comparison.png", dpi=150)
plt.close()

print("Plots saved.")
