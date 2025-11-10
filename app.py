
from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

app = Flask(__name__)
app.secret_key = "replace-this-with-a-random-string"

# Use local CSV path by default (place Crop_recommendation.csv next to app.py)
DATA_PATH = os.path.join("C:/AIproject/crop_dt_webapp/crop_dt_webapp/Crop_recommendation.csv")
# Fallback to /mnt/data if the local file is not found (for this environment)
if not os.path.exists(DATA_PATH):
    alt = os.path.join("C:/AIproject/crop_dt_webapp/crop_dt_webapp/Crop_recommendation.csv")
    if os.path.exists(alt):
        DATA_PATH = alt

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_dt.joblib")

# Global vars so templates can show metrics
MODEL = None
TEST_ACCURACY = None
CLASS_REPORT = None
CONF_MATRIX = None
FEATURE_NAMES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_NAME = "label"

def load_and_train(random_state=42):
    global MODEL, TEST_ACCURACY, CLASS_REPORT, CONF_MATRIX
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    expected = set(FEATURE_NAMES + [TARGET_NAME])
    if not expected.issubset(df.columns):
        missing = expected - set(df.columns)
        raise ValueError(f"Missing columns in CSV: {missing}")

    X = df[FEATURE_NAMES]
    y = df[TARGET_NAME]

    # 30% train, 70% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.30, test_size=0.70, random_state=random_state, stratify=y
    )

    clf = DecisionTreeClassifier(criterion="entropy", random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    TEST_ACCURACY = accuracy_score(y_test, y_pred)
    CLASS_REPORT = classification_report(y_test, y_pred, zero_division=0)
    CONF_MATRIX = confusion_matrix(y_test, y_pred)

    MODEL = clf
    joblib.dump(MODEL, MODEL_PATH)

# Train once at startup
try:
    load_and_train()
except Exception as e:
    print("Training failed at startup:", e)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        rs = request.form.get("random_state", "").strip()
        if rs:
            try:
                rs_val = int(rs)
            except:
                flash("Random state must be an integer.", "error")
                return redirect(url_for("index"))
        else:
            rs_val = 42
        try:
            load_and_train(random_state=rs_val)
            flash(f"Model retrained with random_state={rs_val}.", "success")
        except Exception as e:
            flash(f"Retraining failed: {e}", "error")
        return redirect(url_for("index"))

    return render_template(
        "index.html",
        feature_names=FEATURE_NAMES,
        test_accuracy=TEST_ACCURACY,
        class_report=CLASS_REPORT,
    )

@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        flash("Model is not trained yet. Please retrain first.", "error")
        return redirect(url_for("index"))

    try:
        values = []
        ordered = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        for fname in ordered:
            val = request.form.get(fname, "").strip()
            if val == "":
                raise ValueError(f"Missing value for {fname}")
            values.append(float(val))
        Xnew = pd.DataFrame([values], columns=ordered)
        pred = MODEL.predict(Xnew)[0]
        pairs = list(zip(ordered, values))  # precompute, avoid Jinja calling zip
        return render_template("result.html", prediction=str(pred), pairs=pairs)
    except Exception as e:
        flash(f"Prediction error: {e}", "error")
        return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
