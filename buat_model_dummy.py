"""Membuat model CONTOH agar aplikasi bisa dijalankan sebelum model asli diexport.
Hasilnya tidak bermakna. Timpa folder model/ dengan hasil colab_export.py."""
import json
import joblib
import numpy as np
import pandas as pd
from category_encoders import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier

rng = np.random.default_rng(42)
KAT = {
    "bentuk_tudung": ["cembung", "datar", "cekung", "lonceng", "kerucut", "bola"],
    "permukaan_tudung": ["halus", "berserat", "bersisik", "lengket", "tidak diketahui"],
    "warna_tudung": ["cokelat", "kuning", "putih", "merah", "abu-abu", "hijau"],
    "perlekatan_bilah": ["bebas", "menempel", "menurun", "tidak diketahui"],
    "jarak_bilah": ["rapat", "jarang", "tidak diketahui"],
    "warna_bilah": ["putih", "kuning", "cokelat", "merah", "abu-abu"],
    "warna_batang": ["putih", "cokelat", "kuning", "merah", "abu-abu"],
    "punya_cincin": ["ya", "tidak"],
    "jenis_cincin": ["tipis", "tebal", "menggantung", "tidak diketahui"],
    "memar_atau_berdarah": ["ya", "tidak"],
    "habitat": ["hutan", "rumput", "semak", "kota", "padang"],
    "musim": ["semi", "panas", "gugur", "dingin"],
}
FITUR = ["diameter_tudung_cm", "tinggi_batang_cm", "lebar_batang_mm"] + list(KAT)
n = 4000
df = pd.DataFrame({
    "diameter_tudung_cm": rng.gamma(2.2, 3, n).round(2),
    "tinggi_batang_cm": rng.gamma(3, 2.2, n).round(2),
    "lebar_batang_mm": rng.gamma(2, 6, n).round(2),
    **{k: rng.choice(v, n) for k, v in KAT.items()},
})
racun = ((df.warna_tudung.isin(["merah", "kuning"])) | (df.memar_atau_berdarah == "ya")
         | (df.diameter_tudung_cm > 12)) ^ (rng.random(n) < 0.05)
y = np.where(racun, "beracun", "dapat dimakan")

enc = OrdinalEncoder(cols=list(KAT))
X = enc.fit_transform(df[FITUR])
rf = RandomForestClassifier(n_estimators=40, max_depth=10, random_state=42).fit(X, y)

joblib.dump(rf, "model/model.pkl", compress=3)
joblib.dump(enc, "model/encoder.pkl", compress=3)
meta = {"fitur": FITUR, "dummy": True, "label_beracun": "beracun", "kategori": KAT,
        "numerik": {c: {"min": round(float(df[c].min()), 2), "max": round(float(df[c].max()), 2),
                        "median": round(float(df[c].median()), 2)}
                    for c in FITUR[:3]}}
json.dump(meta, open("model/meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("Model contoh dibuat di model/")
