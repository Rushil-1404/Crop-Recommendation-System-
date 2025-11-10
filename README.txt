# Crop Recommendation - Decision Tree (30/70 split)

This is a minimal Flask website that:
- Trains a DecisionTreeClassifier with **30% train / 70% test** split on the provided `Crop_recommendation.csv`.
- Lets the user **retrain** (optionally choosing a different `random_state`).
- Provides a **form** to enter feature values and receive a **predicted crop**.

## How to run (locally)
1. Put `Crop_recommendation.csv` next to `app.py` (same folder).
2. Create a virtual environment (optional but recommended).
3. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   python app.py
   ```
5. Open your browser at: `http://127.0.0.1:5000`

## Inputs
The form expects these 7 inputs (feature order matters):
- N (Nitrogen)
- P (Phosphorus)
- K (Potassium)
- Temperature (°C)
- Humidity (%)
- pH
- Rainfall (mm)

## Notes
- The model is a `DecisionTreeClassifier(criterion="entropy")`.
- The split is **train_size=0.30**, **test_size=0.70**, with **stratify** on the label.
- You can retrain with a custom `random_state` from the home page.
