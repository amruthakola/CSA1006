from flask import Flask, render_template, request, jsonify
from pathlib import Path
import sqlite3
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ai_model.pkl"
DATABASE_PATH = BASE_DIR / "autoledger.db"

app = Flask(__name__)
app.secret_key = "replace-this-demo-secret-key"


def get_db():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS vehicles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                reg TEXT NOT NULL UNIQUE COLLATE NOCASE,
                brand TEXT NOT NULL,
                model TEXT NOT NULL,
                year INTEGER NOT NULL,
                mileage INTEGER NOT NULL,
                fuel TEXT NOT NULL,
                risk TEXT NOT NULL DEFAULT 'Low',
                health INTEGER NOT NULL DEFAULT 100,
                next_service TEXT NOT NULL DEFAULT 'To be assessed'
            )
        """)


init_db()


def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception as exc:
            print(f"Could not load ai_model.pkl: {exc}")
    return None


model = load_model()


@app.route("/")
def home():
    return render_template("prototype.html")


@app.route("/api/vehicles", methods=["GET"])
def list_vehicles():
    with get_db() as db:
        rows = db.execute("SELECT * FROM vehicles ORDER BY id DESC").fetchall()
    vehicles = []
    for row in rows:
        item = dict(row)
        item["id"] = f"db-{item['id']}"
        item["mileage"] = f"{item['mileage']:,} km"
        vehicles.append(item)
    return jsonify({"vehicles": vehicles})


@app.route("/api/vehicles", methods=["POST"])
def add_vehicle():
    payload = request.get_json(silent=True) or {}
    required = ("reg", "brand", "model", "year", "mileage", "fuel")
    if any(not str(payload.get(key, "")).strip() for key in required):
        return jsonify({"error": "Please complete all required fields."}), 400

    reg = str(payload["reg"]).strip().upper()
    brand = str(payload["brand"]).strip()
    vehicle_model = str(payload["model"]).strip()
    fuel = str(payload["fuel"]).strip()
    try:
        year = int(payload["year"])
        mileage = int(payload["mileage"])
    except (TypeError, ValueError):
        return jsonify({"error": "Year and mileage must be valid numbers."}), 400

    if year < 1950 or year > 2035 or mileage < 0:
        return jsonify({"error": "Enter a valid year and non-negative mileage."}), 400

    try:
        with get_db() as db:
            cursor = db.execute(
                """INSERT INTO vehicles (reg, brand, model, year, mileage, fuel)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (reg, brand, vehicle_model, year, mileage, fuel)
            )
            vehicle_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        return jsonify({"error": "This registration number is already registered."}), 409

    return jsonify({
        "message": "Vehicle added successfully.",
        "vehicle": {
            "id": f"db-{vehicle_id}", "reg": reg, "brand": brand,
            "model": vehicle_model, "year": year,
            "mileage": f"{mileage:,} km", "fuel": fuel,
            "risk": "Low", "health": 100, "next": "To be assessed"
        }
    }), 201


@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    error = None
    if request.method == "POST":
        global model
        if model is None:
            model = load_model()
        if model is None:
            error = "Model file not found. Copy ai_model.pkl beside app.py."
        else:
            try:
                values = {
                    "Air temperature [K]": float(request.form["air_temp"]),
                    "Process temperature [K]": float(request.form["process_temp"]),
                    "Rotational speed [rpm]": float(request.form["speed"]),
                    "Torque [Nm]": float(request.form["torque"]),
                    "Tool wear [min]": float(request.form["wear"]),
                }
                frame = pd.DataFrame([values], columns=list(values))
                prediction = int(model.predict(frame)[0])
                probability = float(model.predict_proba(frame)[0][1] * 100)
                result = {
                    "status": "FAILURE PREDICTED" if prediction == 1 else "NORMAL",
                    "failure": prediction, "probability": probability
                }
            except Exception as exc:
                error = f"Prediction could not be completed: {exc}"
    return render_template("predict.html", result=result, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    global model
    if model is None:
        model = load_model()
    if model is None:
        return jsonify({"error": "ai_model.pkl not found beside app.py"}), 503
    payload = request.get_json(silent=True) or {}
    columns = [
        "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
    ]
    keys = ["air_temp", "process_temp", "speed", "torque", "wear"]
    try:
        values = {col: float(payload[key]) for col, key in zip(columns, keys)}
        frame = pd.DataFrame([values], columns=columns)
        pred = int(model.predict(frame)[0])
        prob = float(model.predict_proba(frame)[0][1] * 100)
        return jsonify({
            "prediction": pred,
            "status": "FAILURE PREDICTED" if pred else "NORMAL",
            "failure_probability_percent": round(prob, 2)
        })
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Provide numeric values for air_temp, process_temp, speed, torque, wear. Details: {exc}"}), 400


if __name__ == "__main__":
    print("AutoLedger: http://127.0.0.1:5000")
    app.run(debug=True)
