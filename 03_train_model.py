"""
STEP 3: Train a model to predict event PRIORITY (High/Low) from
features known the moment an event is reported - cause, corridor,
time, location, vehicle type. This is the "forecast impact" engine.

WHY RANDOM FOREST?
- Works well with a mix of categorical (event_cause, corridor) and
  numeric (hour, lat/long) features without much preprocessing.
- Hard to badly overfit with default settings - good for a first model.
- Gives us "feature importance" - which factors matter most - which is
  great evidence for your presentation.

Run: python3 03_train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, mean_absolute_error
import joblib

df = pd.read_csv("data/clean_events.csv")

# ----------------------------------------------------------------
# 1. PICK FEATURES (inputs) AND TARGET (what we predict)
# ----------------------------------------------------------------
# These are all things we KNOW the instant an event is reported -
# we are NOT using anything that only exists after the event is
# resolved (like duration or status), because in real use we need
# to predict BEFORE we know the outcome.
# NOTE ON "corridor": we checked the data and found that `priority` is
# almost PERFECTLY determined by whether an event sits on a named
# corridor or "Non-corridor" (e.g. Mysore Road = 99.7% High,
# Non-corridor = 0% High). This isn't a learned traffic pattern - it's
# a business rule baked into how the data was logged (events on key
# corridors are auto-flagged High priority). Including `corridor` as a
# feature would make the model just memorize that rule (we saw 99.8%
# accuracy initially - too good to be real learning) instead of
# learning genuine risk signals. So we EXCLUDE it here and predict
# priority from the factors that actually vary: cause, timing, vehicle,
# whether a closure is needed, and zone.
feature_cols = [
    "event_type",       # planned / unplanned
    "event_cause",       # vehicle_breakdown, pot_holes, etc.
    "zone",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_rush_hour",
    "requires_road_closure",
    "veh_type",
]
target_col = "priority"  # High / Low

model_df = df[feature_cols + [target_col]].copy()

# Fill any remaining missing values with a placeholder category.
# Models can't handle NaN in categorical columns.
for c in ["event_cause", "zone", "day_of_week", "veh_type"]:
    model_df[c] = model_df[c].fillna("Unknown")
model_df["hour"] = model_df["hour"].fillna(model_df["hour"].median())

# ----------------------------------------------------------------
# 2. ENCODE CATEGORICAL COLUMNS AS NUMBERS
# ----------------------------------------------------------------
# ML models need numbers, not text. LabelEncoder converts e.g.
# "vehicle_breakdown" -> 0, "pot_holes" -> 1, etc.
# We SAVE these encoders because the live app needs to use the
# EXACT same mapping when a user picks an option from a dropdown.
encoders = {}
categorical_cols = ["event_type", "event_cause", "zone",
                     "day_of_week", "veh_type"]

for c in categorical_cols:
    le = LabelEncoder()
    model_df[c] = le.fit_transform(model_df[c].astype(str))
    encoders[c] = le

# Boolean columns -> int (True/False -> 1/0)
model_df["is_weekend"] = model_df["is_weekend"].astype(int)
model_df["is_rush_hour"] = model_df["is_rush_hour"].astype(int)
model_df["requires_road_closure"] = model_df["requires_road_closure"].astype(int)

# Encode the target too: High/Low -> 1/0
target_encoder = LabelEncoder()
model_df[target_col] = target_encoder.fit_transform(model_df[target_col])
# Check which number means "High" - we'll need this in the app
print("Target classes:", dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_))))

X = model_df[feature_cols]
y = model_df[target_col]

# ----------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ----------------------------------------------------------------
# We hold out 20% of the data the model NEVER sees during training,
# so we can honestly check how well it generalizes to new events.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------------------------------------------
# 4. TRAIN THE CLASSIFIER (predicts High vs Low priority)
# ----------------------------------------------------------------
clf = RandomForestClassifier(
    n_estimators=200,      # 200 decision trees voting together
    max_depth=12,          # limit depth to avoid overfitting
    min_samples_leaf=5,    # each leaf needs at least 5 samples - smoother predictions
    random_state=42,
    class_weight="balanced",  # dataset has more High than Low - this corrects for that
    n_jobs=-1,
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n{'='*60}")
print(f"PRIORITY PREDICTION MODEL")
print(f"{'='*60}")
print(f"Accuracy on unseen test data: {acc*100:.1f}%")
print("\nDetailed report:")
print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))

# ----------------------------------------------------------------
# 5. FEATURE IMPORTANCE - which factors matter most?
# ----------------------------------------------------------------
importance = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nFeature importance (what drives the prediction):")
print(importance)

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 5))
importance.sort_values().plot(kind="barh", color="#ff7f0e")
plt.title("What Drives Priority Prediction? (Feature Importance)")
plt.xlabel("Importance score")
plt.tight_layout()
plt.savefig("outputs/06_feature_importance.png")
plt.close()

# ----------------------------------------------------------------
# 6. SECOND MODEL: predict duration (resolution time) in minutes
# ----------------------------------------------------------------
# Why: this answers "how long will this disruption likely last?" -
# useful for diversion-plan duration. We only train on rows that
# actually have a valid duration (closed/resolved events).
dur_df = df[feature_cols + ["duration_minutes"]].dropna(subset=["duration_minutes"]).copy()
for c in ["event_cause", "zone", "day_of_week", "veh_type"]:
    dur_df[c] = dur_df[c].fillna("Unknown")
dur_df["hour"] = dur_df["hour"].fillna(dur_df["hour"].median())

for c in categorical_cols:
    # reuse same encoders fit above; unseen categories fallback to -1 handling
    dur_df[c] = dur_df[c].astype(str).map(
        lambda v, c=c: encoders[c].transform([v])[0] if v in encoders[c].classes_ else -1
    )
dur_df["is_weekend"] = dur_df["is_weekend"].astype(int)
dur_df["is_rush_hour"] = dur_df["is_rush_hour"].astype(int)
dur_df["requires_road_closure"] = dur_df["requires_road_closure"].astype(int)

Xd = dur_df[feature_cols]
yd = dur_df["duration_minutes"]
Xd_train, Xd_test, yd_train, yd_test = train_test_split(Xd, yd, test_size=0.2, random_state=42)

reg = RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=5,
                              random_state=42, n_jobs=-1)
reg.fit(Xd_train, yd_train)
yd_pred = reg.predict(Xd_test)
mae = mean_absolute_error(yd_test, yd_pred)
print(f"\n{'='*60}")
print(f"DURATION PREDICTION MODEL")
print(f"{'='*60}")
print(f"Mean Absolute Error: {mae:.1f} minutes")
print(f"(On {len(dur_df)} events that had valid duration data)")

# ----------------------------------------------------------------
# 7. SAVE EVERYTHING the app will need
# ----------------------------------------------------------------
joblib.dump(clf, "outputs/priority_model.joblib")
joblib.dump(reg, "outputs/duration_model.joblib")
joblib.dump(encoders, "outputs/encoders.joblib")
joblib.dump(target_encoder, "outputs/target_encoder.joblib")
joblib.dump(feature_cols, "outputs/feature_cols.joblib")

print("\nModels saved to outputs/. Ready for the app.")
