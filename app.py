"""Aplikasi web klasifikasi kelayakan konsumsi jamur (Flask + Random Forest)."""
import io
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
SEMENTARA = bool(os.environ.get("RENDER"))  # di Render, penyimpanan bersifat sementara
DB_PATH = Path(os.environ.get("DB_PATH", "/tmp/riwayat.db" if SEMENTARA else BASE / "instance" / "riwayat.db"))

# Ambang kehati-hatian (peluang beracun). Bisa diubah lewat environment variable.
BATAS_YAKIN = float(os.environ.get("BATAS_YAKIN", 0.70))    # >= ini: beracun, model yakin
BATAS_WASPADA = float(os.environ.get("BATAS_WASPADA", 0.30))  # >= ini: dianggap TIDAK AMAN
BATAS_AMAN = float(os.environ.get("BATAS_AMAN", 0.10))      # < ini: dapat dimakan, model yakin
MAKS_BARIS_CSV = 2000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # batas upload 2 MB

model = joblib.load(MODEL_DIR / "model.pkl")
encoder = joblib.load(MODEL_DIR / "encoder.pkl")
meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))

FITUR = meta["fitur"]
NUM = meta["numerik"]      # {kolom: {min, max, median}}
KAT = meta["kategori"]     # {kolom: [pilihan, ...]}
IDX_BERACUN = list(model.classes_).index(meta["label_beracun"])

KELOMPOK = [
    ("Ukuran", ["diameter_tudung_cm", "tinggi_batang_cm", "lebar_batang_mm"]),
    ("Tudung", ["bentuk_tudung", "permukaan_tudung", "warna_tudung"]),
    ("Bilah", ["perlekatan_bilah", "jarak_bilah", "warna_bilah"]),
    ("Batang dan cincin", ["warna_batang", "punya_cincin", "jenis_cincin"]),
    ("Lingkungan dan lainnya", ["memar_atau_berdarah", "habitat", "musim"]),
]
NAMA = {
    "diameter_tudung_cm": "Diameter tudung (cm)",
    "tinggi_batang_cm": "Tinggi batang (cm)",
    "lebar_batang_mm": "Lebar batang (mm)",
}


def nama(kolom):
    return NAMA.get(kolom, kolom.replace("_", " ").capitalize())


# Ciri yang paling berpengaruh pada model (global, bukan per prediksi)
_imp = sorted(zip(FITUR, model.feature_importances_), key=lambda x: -x[1])[:8]
_maks = _imp[0][1] or 1
IMPORTANCE = [(nama(k), round(v * 100, 1), round(v / _maks * 100)) for k, v in _imp]


def contoh_isian():
    out = {k: v["median"] for k, v in NUM.items()}
    for k, opsi in KAT.items():
        pilihan = [o for o in opsi if o != "tidak diketahui"] or opsi
        out[k] = pilihan[0]
    return out


# ---------- database riwayat ----------
def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "CREATE TABLE IF NOT EXISTS riwayat (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " waktu TEXT, input TEXT, peluang REAL, status TEXT)"
    )
    return con


def simpan_riwayat(row, p, status):
    try:
        with db() as con:
            con.execute(
                "INSERT INTO riwayat (waktu, input, peluang, status) VALUES (?,?,?,?)",
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                 json.dumps(row, ensure_ascii=False), p, status),
            )
    except (sqlite3.Error, OSError) as e:  # riwayat gagal tidak boleh menggagalkan prediksi
        app.logger.warning("Gagal simpan riwayat: %s", e)


# ---------- validasi dan prediksi ----------
def bersihkan(data):
    """Validasi satu jamur. Mengembalikan (baris, daftar_error, daftar_catatan)."""
    row, errors, notes = {}, [], []
    for k, rng in NUM.items():
        mentah = str(data.get(k, "")).strip().replace(",", ".")
        try:
            v = float(mentah)
        except ValueError:
            errors.append(f"{nama(k)} harus berupa angka.")
            continue
        if v != v or v < 0:
            errors.append(f"{nama(k)} tidak boleh negatif atau kosong.")
        elif v > rng["max"] * 3:
            errors.append(f"{nama(k)} terlalu besar (data latih maksimal {rng['max']}).")
        else:
            if v > rng["max"]:
                notes.append(f"{nama(k)} di atas rentang data latih (maks {rng['max']}); hasil kurang andal.")
            row[k] = v
    for k, opsi in KAT.items():
        v = str(data.get(k, "")).strip()
        if v not in opsi:
            errors.append(f"{nama(k)}: pilihan '{v}' tidak valid.")
        else:
            row[k] = v
    return row, errors, notes


def peluang_beracun(rows):
    df = pd.DataFrame(rows)[FITUR]
    for k in NUM:
        df[k] = df[k].astype(float)
    X = encoder.transform(df)
    return model.predict_proba(X)[:, IDX_BERACUN]


def status_dari(p):
    if p >= BATAS_YAKIN:
        return dict(kode="bahaya", judul="BERACUN / TIDAK AMAN",
                    pesan="Model yakin jamur ini berbahaya. Jangan dimakan.")
    if p >= BATAS_WASPADA:
        return dict(kode="waspada", judul="WASPADA: JANGAN DIMAKAN",
                    pesan="Model ragu-ragu. Ambang kehati-hatian aktif: peluang beracun "
                          "yang sudah cukup besar diperlakukan sebagai tidak aman.")
    if p >= BATAS_AMAN:
        return dict(kode="ragu", judul="KEMUNGKINAN DAPAT DIMAKAN (kurang yakin)",
                    pesan="Peluang beracun masih terlihat. Jangan jadikan ini dasar untuk memakan jamur.")
    return dict(kode="aman", judul="DAPAT DIMAKAN (menurut model)",
                pesan="Ini hanya tebakan model dari data simulasi, bukan jaminan keamanan.")


@app.context_processor
def globals_template():
    return dict(dummy=meta.get("dummy", False), batas_waspada=BATAS_WASPADA, nama=nama,
                sementara=SEMENTARA)


# ---------- halaman ----------
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/cek")
def cek():
    return render_template("cek.html", kelompok=KELOMPOK, num=NUM, kat=KAT,
                           nilai={}, errors=[], contoh=contoh_isian())


@app.post("/predict")
def predict():
    row, errors, notes = bersihkan(request.form)
    if errors:
        return render_template("cek.html", kelompok=KELOMPOK, num=NUM, kat=KAT,
                               nilai=request.form, errors=errors, contoh=contoh_isian()), 400
    t0 = time.perf_counter()
    p = float(peluang_beracun([row])[0])
    ms = (time.perf_counter() - t0) * 1000
    st = status_dari(p)
    simpan_riwayat(row, p, st["kode"])
    return render_template("hasil.html", row=row, p=p, st=st, notes=notes, ms=ms,
                           kelompok=KELOMPOK, importance=IMPORTANCE,
                           ragu=0.35 <= p <= 0.65)


@app.get("/riwayat")
def riwayat():
    try:
        with db() as con:
            data = con.execute(
                "SELECT waktu, input, peluang, status FROM riwayat ORDER BY id DESC LIMIT 50"
            ).fetchall()
    except (sqlite3.Error, OSError):
        data = []
    baris = [(w, json.loads(i), p, s) for w, i, p, s in data]
    return render_template("riwayat.html", baris=baris, kolom=FITUR)


@app.get("/tentang")
def tentang():
    return render_template("tentang.html", importance=IMPORTANCE, meta=meta,
                           yakin=BATAS_YAKIN, aman=BATAS_AMAN)


# ---------- prediksi massal (CSV) ----------
def proses_csv(file):
    df = pd.read_csv(file, sep=None, engine="python", dtype=str)
    hilang = [k for k in FITUR if k not in df.columns]
    if hilang:
        raise ValueError("Kolom CSV kurang: " + ", ".join(hilang))
    df = df.head(MAKS_BARIS_CSV)
    peluang, status, valid_rows, idx_valid = [None] * len(df), ["input tidak valid"] * len(df), [], []
    for i, rec in enumerate(df[FITUR].fillna("").to_dict("records")):
        row, errors, _ = bersihkan(rec)
        if not errors:
            valid_rows.append(row)
            idx_valid.append(i)
    if valid_rows:
        for i, p in zip(idx_valid, peluang_beracun(valid_rows)):
            peluang[i] = round(float(p), 4)
            status[i] = status_dari(float(p))["judul"]
    df["peluang_beracun"] = peluang
    df["status"] = status
    return df


@app.route("/csv", methods=["GET", "POST"])
def csv_massal():
    if request.method == "GET":
        return render_template("csv.html", hasil=None, error=None)
    f = request.files.get("berkas")
    if not f or not f.filename:
        return render_template("csv.html", hasil=None, error="Pilih berkas CSV dulu."), 400
    try:
        df = proses_csv(f)
    except Exception as e:  # CSV rusak, kolom kurang, dst.
        return render_template("csv.html", hasil=None, error=str(e)), 400
    if request.form.get("aksi") == "unduh":
        return Response(df.to_csv(index=False), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=hasil_prediksi.csv"})
    ringkas = df["status"].value_counts().to_dict()
    return render_template("csv.html", error=None, hasil=dict(
        jumlah=len(df), ringkas=ringkas, kolom=list(df.columns),
        baris=df.head(100).fillna("").values.tolist()))


@app.get("/contoh.csv")
def contoh_csv():
    c = contoh_isian()
    df = pd.DataFrame([c, c])[FITUR]
    return Response(df.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=contoh_input.csv"})


# ---------- API ----------
@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    row, errors, notes = bersihkan(data)
    if errors:
        return jsonify(error=errors), 400
    t0 = time.perf_counter()
    p = float(peluang_beracun([row])[0])
    ms = (time.perf_counter() - t0) * 1000
    st = status_dari(p)
    return jsonify(peluang_beracun=round(p, 4), peluang_dapat_dimakan=round(1 - p, 4),
                   status=st["kode"], keterangan=st["judul"], catatan=notes,
                   waktu_proses_ms=round(ms, 1))


@app.get("/health")
def health():
    return jsonify(ok=True, model="RandomForest", dummy=meta.get("dummy", False))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5001)), debug=True)
