from flask import Flask, render_template, redirect, url_for, jsonify, request
from datetime import datetime
from uuid import uuid4
from pathlib import Path

import joblib
import pandas as pd


app = Flask(__name__)

PAGES = {
    "landingPage.html": "landingPage.html",
    "detailLayanan.html": "detailLayanan.html",
    "detailEdukasi.html": "detailEdukasi.html",
    "login.html": "login.html",
    "dashboard.html": "dashboard.html",
    "DataLaporan.html": "DataLaporan.html",
    "TrackingLaporan.html": "TrackingLaporan.html",
    "laporanKebakaran.html": "laporanKebakaran.html",
}

# =========================================================
# KONFIGURASI MODEL MACHINE LEARNING
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_urgensi_damkar.joblib"

FEATURE_COLUMNS = [
    "skala_api",
    "korban_terjebak",
    "jumlah_korban",
    "jenis_bangunan",
    "kepadatan_lokasi",
]

urgency_model = None
model_load_error = None


def load_urgency_model():
    """
    Load model urgensi damkar dari file joblib.
    File model harus berada satu folder dengan app.py,
    kecuali MODEL_PATH diubah.
    """
    global model_load_error

    try:
        model = joblib.load(MODEL_PATH)
        return model
    except Exception as error:
        model_load_error = str(error)
        return None


urgency_model = load_urgency_model()


# =========================================================
# PENYIMPANAN LAPORAN SEMENTARA
# =========================================================

# Penyimpanan laporan sederhana untuk uji backend.
# Data akan hilang saat server direstart. Gunakan SQLite/MySQL jika ingin permanen.
reports = []


# =========================================================
# HELPER MACHINE LEARNING
# =========================================================

def to_python_value(value):
    """
    Mengubah tipe data numpy menjadi tipe data Python biasa
    agar aman dikirim sebagai JSON.
    """
    if hasattr(value, "item"):
        return value.item()
    return value


def normalize_report_features(data):
    """
    Mengambil dan merapikan input form/API menjadi format fitur model.
    """

    missing = []

    for field in FEATURE_COLUMNS:
        value = data.get(field)

        if value is None or str(value).strip() == "":
            missing.append(field)

    if missing:
        return None, missing, "Field wajib belum lengkap"

    try:
        jumlah_korban = int(data.get("jumlah_korban", 0))

        if jumlah_korban < 0:
            return None, ["jumlah_korban"], "Jumlah korban tidak boleh kurang dari 0"

    except ValueError:
        return None, ["jumlah_korban"], "Jumlah korban harus berupa angka"

    korban_terjebak_value = str(data.get("korban_terjebak")).strip().lower()

    if korban_terjebak_value in ["1", "ya", "ada", "true"]:
        korban_terjebak = 1
    elif korban_terjebak_value in ["0", "tidak", "tidak ada", "false"]:
        korban_terjebak = 0
    else:
        return None, ["korban_terjebak"], "Nilai korban_terjebak harus 0/1 atau ada/tidak"

    features = {
        "skala_api": str(data.get("skala_api")).strip().lower(),
        "korban_terjebak": korban_terjebak,
        "jumlah_korban": jumlah_korban,
        "jenis_bangunan": str(data.get("jenis_bangunan")).strip().lower(),
        "kepadatan_lokasi": str(data.get("kepadatan_lokasi")).strip().lower(),
    }

    return features, [], None


def encode_features(features):
    """
    Fallback encoding jika model kamu dilatih dengan data numerik.
    Jika model kamu sudah berupa Pipeline dengan OneHotEncoder,
    bagian ini tidak akan dipakai karena sistem akan mencoba raw dataframe dulu.
    """

    skala_api_map = {
        "kecil": 1,
        "sedang": 2,
        "besar": 3,
        "sangat_besar": 4,
        "sangat besar": 4,
    }

    jenis_bangunan_map = {
        "rumah_tinggal": 1,
        "rumah tinggal": 1,
        "ruko": 2,
        "tempat_usaha": 2,
        "tempat usaha": 2,
        "gedung_bertingkat": 3,
        "gedung bertingkat": 3,
        "pabrik_gudang": 4,
        "pabrik gudang": 4,
        "pabrik": 4,
        "gudang": 4,
        "fasilitas_umum": 5,
        "fasilitas umum": 5,
        "lahan_terbuka": 6,
        "lahan terbuka": 6,
    }

    kepadatan_lokasi_map = {
        "rendah": 1,
        "sedang": 2,
        "tinggi": 3,
    }

    encoded = {
        "skala_api": skala_api_map.get(features["skala_api"], 0),
        "korban_terjebak": int(features["korban_terjebak"]),
        "jumlah_korban": int(features["jumlah_korban"]),
        "jenis_bangunan": jenis_bangunan_map.get(features["jenis_bangunan"], 0),
        "kepadatan_lokasi": kepadatan_lokasi_map.get(features["kepadatan_lokasi"], 0),
    }

    return encoded


def format_urgency_label(raw_prediction):
    """
    Mengubah hasil prediksi model menjadi label yang lebih mudah dibaca.
    Jika model sudah mengeluarkan string seperti 'Tinggi',
    maka hasilnya langsung dipakai.
    """

    raw_prediction = to_python_value(raw_prediction)

    if isinstance(raw_prediction, str):
        return raw_prediction

    label_map = {
        0: "Rendah",
        1: "Sedang",
        2: "Tinggi",
        3: "Kritis",
    }

    try:
        prediction_number = int(raw_prediction)
        return label_map.get(prediction_number, str(raw_prediction))
    except Exception:
        return str(raw_prediction)


def status_from_urgency(urgency_label):
    """
    Membuat status operasional berdasarkan hasil prediksi urgensi.
    """

    label = str(urgency_label).lower()

    if "kritis" in label or "tinggi" in label:
        return "Prioritas Tinggi"

    if "sedang" in label:
        return "Prioritas Sedang"

    if "rendah" in label:
        return "Prioritas Normal"

    return "Menunggu Dispatch"


def predict_urgency(features):
    """
    Melakukan prediksi urgensi menggunakan model joblib.

    Alur:
    1. Coba prediksi dengan DataFrame mentah.
       Cocok jika model kamu berupa Pipeline preprocessing.
    2. Jika gagal, coba prediksi dengan fitur numerik hasil encoding.
       Cocok jika model dilatih dengan data angka.
    """

    if urgency_model is None:
        return {
            "success": False,
            "message": "Model urgensi belum berhasil dimuat",
            "error": model_load_error,
        }

    prediction_mode = "raw_dataframe"
    input_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)

    try:
        prediction = urgency_model.predict(input_df)

    except Exception as first_error:
        encoded_features = encode_features(features)
        input_df = pd.DataFrame([encoded_features], columns=FEATURE_COLUMNS)
        prediction_mode = "encoded_dataframe"

        try:
            prediction = urgency_model.predict(input_df)

        except Exception as second_error:
            return {
                "success": False,
                "message": "Prediksi gagal. Format input tidak sesuai dengan model.",
                "raw_dataframe_error": str(first_error),
                "encoded_dataframe_error": str(second_error),
            }

    raw_prediction = to_python_value(prediction[0])
    urgency_label = format_urgency_label(raw_prediction)

    confidence = None

    if hasattr(urgency_model, "predict_proba"):
        try:
            probabilities = urgency_model.predict_proba(input_df)[0]
            confidence = round(float(max(probabilities)) * 100, 2)
        except Exception:
            confidence = None

    return {
        "success": True,
        "urgensi": urgency_label,
        "raw_prediction": raw_prediction,
        "confidence": confidence,
        "prediction_mode": prediction_mode,
    }


# =========================================================
# ROUTE HALAMAN
# =========================================================

@app.route("/")
def index():
    return redirect(url_for("landing"))


@app.route("/landingPage")
def landing():
    return render_template("landingPage.html")


@app.route("/detailLayanan")
def detail_layanan():
    return render_template("detailLayanan.html")


@app.route("/detailEdukasi")
def detail_edukasi():
    return render_template("detailEdukasi.html")


@app.route("/login")
def login():
    return render_template("login.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/DataLaporan")
def data_laporan():
    return render_template("DataLaporan.html")


@app.route("/TrackingLaporan")
def tracking_laporan():
    return render_template("TrackingLaporan.html")


@app.route("/laporanKebakaran", methods=["GET", "POST"])
def laporan_kebakaran():
    """
    Halaman input laporan kebakaran.

    Jika form HTML dikirim langsung ke route ini dengan method POST,
    maka sistem akan:
    1. membaca field laporan,
    2. menjalankan prediksi urgensi,
    3. menyimpan laporan sementara ke list reports,
    4. mengirim hasilnya kembali ke template.
    """

    if request.method == "POST":
        data = request.form.to_dict()

        features, missing, error_message = normalize_report_features(data)

        if missing:
            return render_template(
                "laporanKebakaran.html",
                success=False,
                error_message=error_message,
                missing=missing,
                form_data=data,
            )

        ml_result = predict_urgency(features)

        if not ml_result.get("success"):
            return render_template(
                "laporanKebakaran.html",
                success=False,
                error_message=ml_result.get("message"),
                ml_error=ml_result,
                form_data=data,
            )

        report = {
            "id": str(uuid4()),
            "nomor_laporan": f"FR-{datetime.now().strftime('%Y-%m-%d')}-{len(reports) + 1:06d}",
            "skala_api": features["skala_api"],
            "korban_terjebak": features["korban_terjebak"],
            "jumlah_korban": features["jumlah_korban"],
            "jenis_bangunan": features["jenis_bangunan"],
            "kepadatan_lokasi": features["kepadatan_lokasi"],
            "urgensi": ml_result["urgensi"],
            "confidence": ml_result["confidence"],
            "prediction_mode": ml_result["prediction_mode"],
            "status": status_from_urgency(ml_result["urgensi"]),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        reports.append(report)

        return render_template(
            "laporanKebakaran.html",
            success=True,
            message="Laporan berhasil disimpan",
            prediction_result=ml_result,
            report=report,
        )

    return render_template("laporanKebakaran.html")


@app.route("/admin")
def admin():
    return redirect(url_for("dashboard"))


# =========================================================
# ROUTE API
# =========================================================

@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "message": "Backend Flask Damkar aktif",
        "model_loaded": urgency_model is not None,
        "model_file": MODEL_PATH.name,
        "model_error": model_load_error,
    })


@app.route("/api/predict-urgensi", methods=["POST"])
def predict_urgensi_api():
    """
    Endpoint khusus untuk prediksi urgensi tanpa menyimpan laporan.
    Cocok dipakai jika frontend ingin preview hasil ML.
    """

    data = request.get_json(silent=True) or request.form.to_dict()

    features, missing, error_message = normalize_report_features(data)

    if missing:
        return jsonify({
            "success": False,
            "message": error_message,
            "missing": missing,
        }), 400

    ml_result = predict_urgency(features)

    if not ml_result.get("success"):
        return jsonify(ml_result), 500

    return jsonify({
        "success": True,
        "input": features,
        "prediction": ml_result,
    })


@app.route("/api/laporan", methods=["GET", "POST"])
def laporan_api():
    if request.method == "POST":
        data = request.get_json(silent=True) or request.form.to_dict()

        # =================================================
        # FORMAT BARU: FORM MODEL MACHINE LEARNING
        # =================================================
        has_ml_fields = any(field in data for field in FEATURE_COLUMNS)

        if has_ml_fields:
            features, missing, error_message = normalize_report_features(data)

            if missing:
                return jsonify({
                    "success": False,
                    "message": error_message,
                    "missing": missing,
                }), 400

            ml_result = predict_urgency(features)

            if not ml_result.get("success"):
                return jsonify(ml_result), 500

            report = {
                "id": str(uuid4()),
                "nomor_laporan": f"FR-{datetime.now().strftime('%Y-%m-%d')}-{len(reports) + 1:06d}",
                "skala_api": features["skala_api"],
                "korban_terjebak": features["korban_terjebak"],
                "jumlah_korban": features["jumlah_korban"],
                "jenis_bangunan": features["jenis_bangunan"],
                "kepadatan_lokasi": features["kepadatan_lokasi"],
                "urgensi": ml_result["urgensi"],
                "confidence": ml_result["confidence"],
                "prediction_mode": ml_result["prediction_mode"],
                "status": status_from_urgency(ml_result["urgensi"]),
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }

            reports.append(report)

            return jsonify({
                "success": True,
                "message": "Laporan berhasil disimpan",
                "data": report,
                "prediction": ml_result,
            }), 201

        # =================================================
        # FORMAT LAMA: DATA LAPORAN MANUAL
        # Bagian ini dipertahankan agar kode lama tetap jalan.
        # =================================================
        required_fields = ["nama", "telepon", "lokasi", "jenis", "deskripsi"]
        missing = [field for field in required_fields if not str(data.get(field, "")).strip()]

        if missing:
            return jsonify({
                "success": False,
                "message": "Field wajib belum lengkap",
                "missing": missing,
            }), 400

        report = {
            "id": str(uuid4()),
            "nomor_laporan": f"FR-{datetime.now().strftime('%Y-%m-%d')}-{len(reports) + 1:06d}",
            "nama": data["nama"],
            "telepon": data["telepon"],
            "lokasi": data["lokasi"],
            "jenis": data["jenis"],
            "deskripsi": data["deskripsi"],
            "status": "Dalam Perjalanan",
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        reports.append(report)

        return jsonify({
            "success": True,
            "message": "Laporan berhasil disimpan",
            "data": report,
        }), 201

    return jsonify({
        "success": True,
        "data": reports,
    })


if __name__ == "__main__":
    app.run(debug=True)