# Event-Driven Congestion Forecasting

Hackathon prototype that turns historical Bengaluru Traffic Police (ASTRAM)
event logs into a predictive + recommendation system for traffic
controllers, addressing the brief: *"How can historical and real-time
data be used to forecast event-related traffic impact and recommend
optimal manpower, barricading, and diversion plans?"*

## What it does

1. **Cleans and analyzes** 8,171 real traffic events (Nov 2023 - Apr 2024)
   covering both unplanned incidents (breakdowns, potholes, tree falls,
   waterlogging, accidents) and planned events (construction, processions,
   VIP movement, protests).
2. **Predicts event priority** (High/Low) using a Random Forest model
   trained on cause, time, zone, vehicle type, and closure need.
3. **Estimates resolution duration** (Quick / Moderate / Extended) using
   a second Random Forest regressor.
4. **Recommends a response** — manpower level, barricading type, and
   diversion guidance — via a transparent, explainable rule engine
   built on the prediction outputs.
5. **Interactive dashboard** (Streamlit) with historical insight charts,
   a hotspot map, and a live "predict a new event" simulator.

## How to run

```bash
pip install -r requirements.txt

# Step 1: clean the raw data
python3 01_clean_data.py

# Step 2: generate exploratory charts (optional, for the report)
python3 02_explore.py

# Step 3: train the models
python3 03_train_model.py

# Step 4: launch the dashboard
streamlit run app/dashboard.py
```

Open the local URL Streamlit prints (usually http://localhost:8501).

## Project structure

```
project/
├── data/
│   ├── events.csv            # raw input data
│   └── clean_events.csv      # cleaned, feature-engineered data
├── outputs/                   # charts + trained models (generated)
├── app/
│   └── dashboard.py           # Streamlit demo app
├── 01_clean_data.py
├── 02_explore.py
├── 03_train_model.py
├── 04_recommend.py            # rule-based recommendation engine
├── requirements.txt
└── README.md
```

## Key design decisions (for the judges / report)

- **Data leakage caught and fixed**: `corridor` initially gave the
  priority model 99.8% accuracy. Investigation showed `priority` is
  set almost deterministically by whether an event lies on a named
  corridor (a logging business-rule, not a learned pattern). We
  removed `corridor` as a feature and retrained on genuine signals
  (cause, time, zone, vehicle type), giving a realistic ~65% accuracy
  — meaningfully above the ~62% majority-class baseline.
- **Hybrid ML + rules**: severity/duration are ML-predicted (since we
  have historical labels for them); manpower/barricading/diversion are
  rule-based and explainable (since the dataset has no ground truth
  for actual deployment decisions). This keeps every recommendation
  auditable rather than a black box.
- **Honest about data limits**: only 467 of 8,173 events are "planned"
  events (construction/rallies/etc.), and there's no attendance or
  crowd-size data, so large-scale planned-mega-event forecasting is a
  natural next step rather than something this prototype claims to
  solve fully.

## Possible extensions (future work / Q&A talking points)

- Incorporate real-time inputs (live GPS/traffic feed) instead of
  manually entered event details.
- Pull in crowd-size/permit data for planned events to model impact
  magnitude, not just cause type.
- Use the corridor/road network (OpenStreetMap) to generate actual
  turn-by-turn diversion routes instead of textual guidance.
- Retrain periodically as new ASTRAM events are logged (model drift
  monitoring).
