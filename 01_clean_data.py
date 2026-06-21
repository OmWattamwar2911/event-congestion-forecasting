"""
STEP 1: Clean the raw ASTRAM traffic event data.

WHAT THIS SCRIPT DOES (explained simply):
1. Loads the raw CSV
2. Drops columns that are basically empty or useless for our purpose
3. Converts text dates into real datetime objects so we can do math on them
   (e.g. find duration, hour of day, day of week)
4. Creates new "engineered" features - extra columns we calculate ourselves
   that help the model learn patterns (hour, day, weekend flag, etc.)
5. Fills in missing values sensibly
6. Saves a clean file we'll use for everything else

Run this first: python3 01_clean_data.py
"""

import pandas as pd
import numpy as np

print("Loading raw data...")
df = pd.read_csv("data/events.csv", low_memory=False)
print(f"Raw shape: {df.shape[0]} rows, {df.shape[1]} columns")

# ----------------------------------------------------------------
# 1. DROP COLUMNS WE CAN'T USE
# ----------------------------------------------------------------
# These are either 100% empty, or internal IDs/admin fields that don't
# help us predict traffic impact. We checked fill rates beforehand.
drop_cols = [
    "map_file", "comment", "meta_data",          # completely empty
    "route_path", "cargo_material", "reason_breakdown", "age_of_truck",  # <5% filled
    "direction",                                   # <1% filled
    "resolved_at_address", "resolved_at_latitude", "resolved_at_longitude",
    "resolved_by_id", "resolved_datetime",         # <1% filled
    "citizen_accident_id", "assigned_to_police_id",  # <2% filled
    "client_id", "created_by_id", "last_modified_by_id",
    "closed_by_id", "kgid", "gba_identifier",      # internal IDs, not predictive
    "end_address", "veh_no",                       # free text / IDs, low fill
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# ----------------------------------------------------------------
# 2. CONVERT DATE/TIME COLUMNS FROM TEXT TO REAL DATETIME
# ----------------------------------------------------------------
# Right now "2024-03-07 17:01:48" is just a string to Python.
# pd.to_datetime() turns it into something we can subtract, compare,
# and extract hour/day/month from.
date_cols = ["start_datetime", "end_datetime", "modified_datetime",
             "created_date", "closed_datetime"]
for c in date_cols:
    if c in df.columns:
        df[c] = pd.to_datetime(df[c], errors="coerce", utc=True)

# ----------------------------------------------------------------
# 3. ENGINEER TIME-BASED FEATURES
# ----------------------------------------------------------------
# An ML model can't understand "2024-03-07 17:01:48" as a pattern.
# But it CAN learn "events at hour=17 on a Thursday tend to be High priority".
# So we extract those simpler pieces out.
df["hour"] = df["start_datetime"].dt.hour
df["day_of_week"] = df["start_datetime"].dt.day_name()
df["month"] = df["start_datetime"].dt.month
df["is_weekend"] = df["start_datetime"].dt.dayofweek.isin([5, 6])  # Sat=5, Sun=6

# Rush hour flag: Bengaluru's well-known peak congestion windows.
# This is a simple rule, not magic - we're encoding common knowledge.
def is_rush_hour(h):
    if pd.isna(h):
        return False
    return (8 <= h <= 11) or (17 <= h <= 21)
df["is_rush_hour"] = df["hour"].apply(is_rush_hour)

# ----------------------------------------------------------------
# 4. ENGINEER DURATION (how long the event stayed open)
# ----------------------------------------------------------------
# end_datetime is filled for <6% of rows, which is too sparse to rely on.
# modified_datetime is updated whenever the record changes status (e.g.
# closed), so for CLOSED/RESOLVED events, (modified - start) is a usable
# proxy for "how long this disruption was active".
df["duration_minutes"] = (df["modified_datetime"] - df["start_datetime"]).dt.total_seconds() / 60

# Remove impossible values: negative durations (data entry errors) or
# extreme outliers (>7 days = likely stale/unclosed record, not real duration)
df.loc[df["duration_minutes"] < 0, "duration_minutes"] = np.nan
df.loc[df["duration_minutes"] > 7 * 24 * 60, "duration_minutes"] = np.nan

# ----------------------------------------------------------------
# 5. CLEAN UP CATEGORICAL TEXT (consistency)
# ----------------------------------------------------------------
# "Debris" and "debris" should be the same category. Lowercase + strip spaces.
df["event_cause"] = df["event_cause"].str.strip().str.lower()
df["event_cause"] = df["event_cause"].replace({
    "fog / low visibility": "fog_low_visibility"
})

# corridor: fill missing with "Unknown" so the model has a valid category
df["corridor"] = df["corridor"].fillna("Unknown")
df["zone"] = df["zone"].fillna("Unknown")
df["junction"] = df["junction"].fillna("Unknown")

# priority: 2 missing rows - drop them, not worth imputing
df = df.dropna(subset=["priority"])

# ----------------------------------------------------------------
# 6. FINAL TOUCHES
# ----------------------------------------------------------------
# requires_road_closure comes in as True/False already (boolean) - good.
# Keep only rows with valid coordinates (a few might be 0,0 placeholders)
df = df[(df["latitude"] != 0) & (df["longitude"] != 0)]

print(f"\nClean shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nColumns kept: {list(df.columns)}")

df.to_csv("data/clean_events.csv", index=False)
print("\nSaved to data/clean_events.csv")
