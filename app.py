from flask import Flask, render_template, jsonify, request
import mysql.connector
from datetime import datetime, timedelta
import os
import requests
from werkzeug.utils import secure_filename
import cv2

app = Flask(__name__)

# -------------------
# Database connection
# -------------------
db_config = {
    "host": "bsfdesign.mysql.pythonanywhere-services.com",
    "user": "bsfdesign",                 # your PA username
    "password": "youtube.com211",        # your PA MySQL password
    "database": "bsfdesign$bsf"          # username$databasename format
}

def get_db_connection():
    return mysql.connector.connect(**db_config)

# -------------------
# Uploads Folder
# -------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# -------------------
# Roboflow API Config
# -------------------
ROBOFLOW_API_KEY = "32SdP9uKZ1TkuJFwuqf3"
PROJECT = "bsf-instance-segmentation-rbuqd"
VERSION = "2"
ROBOFLOW_URL = f"https://detect.roboflow.com/{PROJECT}/{VERSION}?api_key={ROBOFLOW_API_KEY}"

LABELS = ["larva"]

# -------------------
# Upload Route
# -------------------
@app.route("/upload", methods=["POST"])
def upload():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file part in request"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No selected file"}), 400

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ext = os.path.splitext(file.filename)[1]
        filename = f"capture_{timestamp}{ext}"

        raw_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(raw_path)
        with open(raw_path, "rb") as f:
            response = requests.post(
                ROBOFLOW_URL,
                params={"confidence": 15, "overlap": 85},
                files={"file": (filename, f, "image/jpeg")},
            )

        if response.status_code != 200:
            return jsonify({
                "error": f"Roboflow request failed ({response.status_code})",
                "details": response.text
            }), 500

        predictions = response.json()
        img = cv2.imread(raw_path)
        larva_count = 0
        for pred in predictions.get("predictions", []):
            x, y, w, h = int(pred["x"]), int(pred["y"]), int(pred["width"]), int(pred["height"])
            class_name = pred["class"]
            conf = pred["confidence"]

            x1, y1 = x - w // 2, y - h // 2
            x2, y2 = x + w // 2, y + h // 2
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{class_name} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if class_name.lower() == "larva":
                larva_count += 1

        processed_filename = f"processed_{timestamp}{ext}"
        processed_path = os.path.join(UPLOAD_FOLDER, processed_filename)
        cv2.imwrite(processed_path, img)
        cv2.imwrite(os.path.join("static", "latest.jpg"), img)

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT total_count FROM larvae_counts ORDER BY recorded_at DESC LIMIT 1")
        row = cursor.fetchone()
        prev_total = row["total_count"] if row else 0
        new_total = prev_total + larva_count

        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO larvae_counts (total_count, last_count, larvae)
            VALUES (%s, %s, %s)
        """, (new_total, larva_count, larva_count))
        conn.commit()
        cursor.close()
        conn.close()

        return jsonify({
            "message": "Image processed",
            "raw_image": raw_path,
            "processed_image": processed_path,
            "larvae_detected": larva_count,
            "total_count": new_total
        }), 200

    except Exception as e:
        print("❌ Upload error:", e)
        return jsonify({"error": str(e)}), 500

# -------------------
# Dashboard & API Routes
# -------------------
@app.route("/")
def dashboard():
    return render_template("dashboard.html")

@app.route("/data")
def get_data():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    # ---------------------------
    # 1. CURRENT larvae count
    # ---------------------------
    cursor.execute("SELECT last_count, larvae, recorded_at FROM larvae_counts ORDER BY recorded_at DESC LIMIT 1")
    larvae_row = cursor.fetchone()
    current_count = larvae_row["last_count"] if larvae_row else 0

    # ---------------------------
    # 2. Recent 5 sensor readings
    # ---------------------------
    cursor.execute("""
        SELECT temperature, humidity, soil_moisture, gas_ppm, recorded_at
        FROM sensor_readings
        ORDER BY recorded_at DESC
        LIMIT 5
    """)
    sensor_data = cursor.fetchall()

    # ---------------------------
    # 3. Latest 20 larvae records
    # ---------------------------
    cursor.execute("""
        SELECT last_count, larvae, recorded_at
        FROM larvae_counts
        ORDER BY recorded_at DESC
        LIMIT 20
    """)
    larvae_report = cursor.fetchall()
    larvae_report = sorted(larvae_report, key=lambda x: x['recorded_at'])

    # ---------------------------
    # 4. Alerts LIST (still fetched but not used for system status)
    # ---------------------------
    cursor.execute("""
        SELECT alert_id, message, created_at
        FROM alerts
        WHERE alerts_status = 'abnormal'
        ORDER BY created_at DESC
        LIMIT 10
    """)
    alerts = cursor.fetchall()

    # ---------------------------
    # 5. SENSOR-BASED ABNORMALITIES
    # ---------------------------
    abnormalities = 0
    latest_status = "Normal"

    if sensor_data:
        t = sensor_data[0]["temperature"]
        h = sensor_data[0]["humidity"]
        m = sensor_data[0]["soil_moisture"]
        co2 = sensor_data[0]["gas_ppm"]

        # Helper functions
        def is_bad_temp(v): return v < 27 or v > 35
        def is_bad_hum(v): return v < 50 or v > 70
        def is_bad_moist(v): return v < 60 or v > 80
        def is_bad_co2(v): return v >= 5000

        # Count abnormalities (NOT BASED ON ALERTS)
        if is_bad_temp(t):
            abnormalities += 1
        if is_bad_hum(h):
            abnormalities += 1
        if is_bad_moist(m):
            abnormalities += 1
        if is_bad_co2(co2):
            abnormalities += 1

        # Determine system status
        latest_status = "Normal" if abnormalities == 0 else "Abnormal"

    cursor.close()
    conn.close()

    return jsonify({
        "current_count": current_count,
        "abnormalities": abnormalities,   # FIXED: Based ONLY on sensors
        "system_status": latest_status,   # FIXED: NOT tied to alerts
        "sensor_data": sensor_data,
        "larvae_report": larvae_report,
        "alerts": alerts                  # Alerts are still returned for UI
    })


@app.route("/update-sensors", methods=["POST"])
def update_sensors():
    data = request.get_json()
    print("Received from Arduino:", data)

    try:
        temperature = data.get("temperature")
        humidity = data.get("humidity")
        moisture = data.get("moisture")
        gas_ppm = data.get("gas_ppm")

        messages = []
        if temperature is not None and (temperature < 27 or temperature > 35):
            messages.append(f"⚠️ Temperature out of range: {temperature}°C")
        if humidity is not None and (humidity < 50 or humidity > 70):
            messages.append(f"⚠️ Humidity out of range: {humidity}%")
        if moisture is not None and (moisture < 60 or moisture > 80):
            messages.append(f"⚠️ Soil moisture out of range: {moisture}%")
        if gas_ppm is not None and gas_ppm >= 5000:
            messages.append(f"⚠️ CO₂ too high: {gas_ppm} ppm")

        alerts_status = "abnormal" if messages else "normal"

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO sensor_readings (temperature, humidity, soil_moisture, gas_ppm, alerts_status)
            VALUES (%s, %s, %s, %s, %s)
        """, (temperature, humidity, moisture, gas_ppm, alerts_status))

        if alerts_status == "abnormal":
            for msg in messages:
                cursor.execute("""
                    INSERT INTO alerts (message, alerts_status)
                    VALUES (%s, %s)
                """, (msg, "abnormal"))

        conn.commit()
        cursor.close()
        conn.close()

        return jsonify({"message": "Sensor data stored successfully",
                        "alerts_status": alerts_status,
                        "alerts": messages}), 200

    except Exception as e:
        print("❌ Database error:", e)
        return jsonify({"error": str(e)}), 500

@app.route("/get_larvae", methods=["GET"])
def get_larvae():
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT total_count, last_count, larvae, recorded_at
            FROM larvae_counts
            ORDER BY recorded_at DESC
            LIMIT 1
        """)
        result = cursor.fetchone()
        cursor.close()
        conn.close()

        if result:
            return jsonify({
                "total_count": result["total_count"],
                "last_count": result["last_count"],
                "larvae": result["larvae"],
                "recorded_at": result["recorded_at"].strftime("%Y-%m-%d %H:%M:%S")
            }), 200
        else:
            return jsonify({"total_count": 0, "last_count": 0, "larvae": 0, "recorded_at": None}), 200

    except Exception as e:
        print("Database error:", e)
        return jsonify({"error": str(e)}), 500

# -------------------
# BSF Survivability Monitor (Updated Forecast)
# -------------------
# -------------------
# BSF Survivability Monitor (Updated Forecast - Last 30 Readings)
# -------------------
@app.route("/bsf-monitor")
def bsf_monitor():
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        # 1. Get MOST RECENT 30 sensor readings
        cursor.execute("""
            SELECT
                temperature AS avg_temperature,
                humidity AS avg_humidity,
                gas_ppm AS avg_gas_ppm,
                soil_moisture AS avg_soil_moisture,
                recorded_at AS date,
                1 AS readings_count
            FROM sensor_readings
            ORDER BY recorded_at DESC
            LIMIT 30
        """)
        daily_averages = cursor.fetchall()

        # Reverse so graph shows oldest → newest
        daily_averages.reverse()

        # If still empty
        if not daily_averages:
            return render_template(
                "bsf_monitor.html",
                prediction_message="No sensor data available",
                current_conditions={"temperature": "-", "humidity": "-", "gas_ppm": "-", "soil_moisture": "-"},
                times=[],
                survival_history=[],
                forecast_labels=[f"Day {i+1}" for i in range(7)],
                forecast=[0]*7
            )

        print(f"📊 Loaded {len(daily_averages)} most recent readings")

        # 2. Compute survival score per reading
        def compute_survival_score(day):
            score = 100

            # Temperature (27–35 optimal)
            temp = day["avg_temperature"]
            if temp is not None:
                if 27 <= temp <= 35:
                    score -= 0
                elif 25 <= temp < 27 or 35 < temp <= 36:
                    score -= 5
                elif 24 <= temp < 25 or 36 < temp <= 37:
                    score -= 10
                else:
                    score -= 15

            # Humidity (50–70 optimal)
            hum = day["avg_humidity"]
            if hum is not None:
                if 50 <= hum <= 70:
                    score -= 0
                elif 45 <= hum < 50 or 70 < hum <= 75:
                    score -= 8
                elif 40 <= hum < 45 or 75 < hum <= 80:
                    score -= 10
                else:
                    score -= 15

            # Gas (<4000 ppm)
            gas = day["avg_gas_ppm"]
            if gas is not None:
                if gas < 3000:
                    score -= 0
                elif 3000 <= gas < 4000:
                    score -= 10
                elif 4000 <= gas < 8000:
                    score -= 15
                else:
                    score -= 25

            # Soil (60–80 optimal)
            soil = day["avg_soil_moisture"]
            if soil is not None:
                if 60 <= soil <= 80:
                    score -= 0
                elif 55 <= soil < 60 or 80 < soil <= 85:
                    score -= 5
                elif 50 <= soil < 55 or 85 < soil <= 90:
                    score -= 8
                else:
                    score -= 12

            return max(0, min(100, score))

        # Calculate survivability score history
        survival_history = [compute_survival_score(day) for day in daily_averages]

        # 3. Format timestamps for chart labels
        times = []
        for day in daily_averages:
            try:
                date_obj = day["date"]
                if isinstance(date_obj, str):
                    date_obj = datetime.strptime(date_obj, "%Y-%m-%d %H:%M:%S")
                times.append(date_obj.strftime("%b %d %H:%M"))
            except:
                times.append("N/A")

        # 4. Current conditions = LAST reading
        current_day = daily_averages[-1]
        current_conditions = {
            "temperature": round(current_day["avg_temperature"], 1) if current_day["avg_temperature"] else "-",
            "humidity": round(current_day["avg_humidity"], 1) if current_day["avg_humidity"] else "-",
            "gas_ppm": round(current_day["avg_gas_ppm"], 1) if current_day["avg_gas_ppm"] else "-",
            "soil_moisture": round(current_day["avg_soil_moisture"], 1) if current_day["avg_soil_moisture"] else "-"
        }
        current_score = survival_history[-1]

        # 5. 7-day survival forecast
        last_date = daily_averages[-1]["date"]
        if isinstance(last_date, str):
            last_date = datetime.strptime(last_date, "%Y-%m-%d %H:%M:%S")

        forecast_labels = [(last_date + timedelta(days=i+1)).strftime("%b %d") for i in range(7)]

        # Trend detection
        if len(survival_history) >= 3:
            recent = survival_history[-3:]
            trend = sum(recent) / 3

            x = [0, 1, 2]
            y = recent
            slope = ((3 * sum(x[i]*y[i] for i in range(3))) - (sum(x)*sum(y))) / \
                    ((3 * sum(i*i for i in x)) - (sum(x)**2))
        else:
            trend = current_score
            slope = 0

        import random
        forecast = []
        for i in range(1, 8):
            day_score = trend + (slope * i * 1.5) + random.uniform(-2, 2)
            forecast.append(round(max(25, min(92, day_score)), 1))

        # 6. Store forecast in DB
        try:
            cursor2 = conn.cursor()
            for i, val in enumerate(forecast):
                d = last_date + timedelta(days=i+1)
                cursor2.execute("""
                    INSERT INTO bsf_forecasts (forecast_date, predicted_survival)
                    VALUES (%s, %s)
                    ON DUPLICATE KEY UPDATE predicted_survival=%s
                """, (d, val, val))
            conn.commit()
            cursor2.close()
        except Exception as e:
            print("⚠️ Forecast DB save failed:", e)

        # 7. Prediction message
        start = daily_averages[0]["date"]
        end = daily_averages[-1]["date"]
        if isinstance(start, str):
            start = datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
        if isinstance(end, str):
            end = datetime.strptime(end, "%Y-%m-%d %H:%M:%S")

        date_range_info = f"from {start.strftime('%b %d')} to {end.strftime('%b %d, %Y')}"
        total_readings = len(daily_averages)

        if current_score >= 80:
            prediction_message = f"✅ Excellent conditions {date_range_info}! Current survivability: {current_score:.1f}% ({total_readings} readings analyzed)"
        elif current_score >= 60:
            prediction_message = f"⚠️ Good conditions {date_range_info}. Survivability: {current_score:.1f}% ({total_readings} readings)"
        elif current_score >= 40:
            prediction_message = f"🔶 Fair conditions {date_range_info}. Survivability: {current_score:.1f}% - Needs attention ({total_readings} readings)"
        else:
            prediction_message = f"❌ Poor conditions {date_range_info}! Survivability: {current_score:.1f}% - Immediate action required ({total_readings} readings)"

        cursor.close()
        conn.close()

        # 8. Render template
        return render_template(
            "bsf_monitor.html",
            prediction_message=prediction_message,
            current_conditions=current_conditions,
            times=times,
            survival_history=survival_history,
            forecast_labels=forecast_labels,
            forecast=forecast
        )

    except Exception as e:
        return f"Error loading BSF Monitor: {e}"


#== button
@app.route("/mark-read/<int:alert_id>", methods=["POST"])
def mark_read(alert_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE alerts SET alerts_status='read' WHERE alert_id=%s", (alert_id,))
    conn.commit()
    cursor.close()
    conn.close()
    return jsonify({"message": f"Alert {alert_id} marked as read"}), 200

@app.route("/__status")
def status():
    return str(os.stat(__file__).st_mtime)