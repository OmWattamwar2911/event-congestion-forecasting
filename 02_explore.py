"""
STEP 2: Explore the cleaned data to find patterns worth showing in your demo
and report. Generates PNG charts into outputs/.

Run: python3 02_explore.py
"""

import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 110
df = pd.read_csv("data/clean_events.csv")

# ----------------------------------------------------------------
# CHART 1: Top 10 corridors by number of events
# ----------------------------------------------------------------
# Why: shows WHERE congestion-causing events concentrate. This is the
# strongest "hotspot" evidence for your pitch.
top_corridors = (
    df[df["corridor"] != "Non-corridor"]["corridor"]
    .value_counts()
    .head(10)
)
plt.figure(figsize=(8, 5))
top_corridors.sort_values().plot(kind="barh", color="#d62728")
plt.title("Top 10 Corridors by Number of Events")
plt.xlabel("Number of events")
plt.tight_layout()
plt.savefig("outputs/01_top_corridors.png")
plt.close()

# ----------------------------------------------------------------
# CHART 2: Events by hour of day
# ----------------------------------------------------------------
# Why: tells you WHEN to deploy resources. Bengaluru rush hours should
# clearly show up as spikes.
by_hour = df["hour"].value_counts().sort_index()
plt.figure(figsize=(8, 5))
by_hour.plot(kind="bar", color="#1f77b4")
plt.title("Events by Hour of Day")
plt.xlabel("Hour (24h)")
plt.ylabel("Number of events")
plt.tight_layout()
plt.savefig("outputs/02_events_by_hour.png")
plt.close()

# ----------------------------------------------------------------
# CHART 3: Event cause breakdown
# ----------------------------------------------------------------
# Why: shows WHAT kind of events dominate (mostly vehicle breakdowns) -
# important context for "what should the system actually predict?"
cause_counts = df["event_cause"].value_counts().head(10)
plt.figure(figsize=(8, 5))
cause_counts.sort_values().plot(kind="barh", color="#2ca02c")
plt.title("Top 10 Event Causes")
plt.xlabel("Number of events")
plt.tight_layout()
plt.savefig("outputs/03_event_causes.png")
plt.close()

# ----------------------------------------------------------------
# CHART 4: Priority by event cause (which causes are most "High" risk)
# ----------------------------------------------------------------
top_causes = df["event_cause"].value_counts().head(8).index
sub = df[df["event_cause"].isin(top_causes)]
pivot = pd.crosstab(sub["event_cause"], sub["priority"], normalize="index") * 100
plt.figure(figsize=(8, 5))
pivot.sort_values("High").plot(kind="barh", stacked=True, color=["#999999", "#d62728"])
plt.title("% High vs Low Priority, by Event Cause")
plt.xlabel("% of events")
plt.legend(title="Priority")
plt.tight_layout()
plt.savefig("outputs/04_priority_by_cause.png")
plt.close()

# ----------------------------------------------------------------
# CHART 5: Day of week pattern
# ----------------------------------------------------------------
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
by_day = df["day_of_week"].value_counts().reindex(order)
plt.figure(figsize=(8, 5))
by_day.plot(kind="bar", color="#9467bd")
plt.title("Events by Day of Week")
plt.ylabel("Number of events")
plt.tight_layout()
plt.savefig("outputs/05_events_by_day.png")
plt.close()

# ----------------------------------------------------------------
# PRINT KEY STATS for your report / pitch script
# ----------------------------------------------------------------
print("=" * 60)
print("KEY STATS FOR YOUR PITCH")
print("=" * 60)
print(f"Total events analyzed: {len(df)}")
print(f"Date range: {df['start_datetime'].min()} to {df['start_datetime'].max()}")
print(f"\nUnplanned vs Planned: \n{df['event_type'].value_counts()}")
print(f"\n% requiring road closure: {df['requires_road_closure'].mean()*100:.1f}%")
print(f"\nMedian resolution time (minutes): {df['duration_minutes'].median():.1f}")
print(f"\nTop 3 riskiest corridors (most events):")
print(top_corridors.tail(3))
print(f"\nBusiest hour: {by_hour.idxmax()}:00 with {by_hour.max()} events")
print("\nCharts saved to outputs/")
