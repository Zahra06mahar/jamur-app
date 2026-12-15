# ============================================================
# SEL TERAKHIR NOTEBOOK UTS: export model untuk aplikasi web
# Jalankan SETELAH model Random Forest final selesai dilatih.
# ============================================================
import json, joblib, os, sklearn, category_encoders
import pandas as pd

# --- SESUAIKAN 4 BARIS INI dengan nama variabel di notebookmu ---
MODEL = rf_best                 # Random Forest final (mis. grid.best_estimator_)
ENCODER = encoder               # OrdinalEncoder yang sudah di-fit
DF = df                         # DataFrame setelah pembersihan, ukuran masih ASLI (cm/mm)
LABEL_BERACUN = "beracun"       # isi dengan salah satu nilai dari MODEL.classes_ (lihat print)
# ----------------------------------------------------------------

print("Kelas model :", MODEL.classes_)          # pastikan LABEL_BERACUN ada di sini
FITUR = list(MODEL.feature_names_in_)           # urutan 15 kolom saat training
assert len(FITUR) == 15, f"Harusnya 15 ciri, ditemukan {len(FITUR)}"

NUM_COLS = [c for c in FITUR if c in ("diameter_tudung_cm", "tinggi_batang_cm", "lebar_batang_mm")]
KAT_COLS = [c for c in FITUR if c not in NUM_COLS]

# Pilihan dropdown diambil dari encoder (urut sesuai kode); cadangan: dari DataFrame
kategori = {}
try:
    for m in ENCODER.mapping:
        if m["col"] in KAT_COLS:
            kategori[m["col"]] = [str(k) for k in m["mapping"].index if pd.notna(k)]
except Exception as e:
    print("Mapping encoder tidak terbaca, pakai DataFrame:", e)
for c in KAT_COLS:
    if not kategori.get(c):
        kategori[c] = sorted(DF[c].dropna().astype(str).unique())

numerik = {c: {"min": round(float(DF[c].min()), 2),
               "max": round(float(DF[c].max()), 2),
               "median": round(float(DF[c].median()), 2)} for c in NUM_COLS}

os.makedirs("model", exist_ok=True)
joblib.dump(MODEL, "model/model.pkl", compress=3)
joblib.dump(ENCODER, "model/encoder.pkl", compress=3)
label = LABEL_BERACUN.item() if hasattr(LABEL_BERACUN, "item") else LABEL_BERACUN
meta = {"fitur": FITUR, "numerik": numerik, "kategori": kategori, "label_beracun": label,
        "versi": {"scikit-learn": sklearn.__version__,
                  "category_encoders": category_encoders.__version__,
                  "pandas": pd.__version__}}
json.dump(meta, open("model/meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("Ukuran model.pkl:", round(os.path.getsize("model/model.pkl") / 1e6, 1), "MB")
print("Versi:", meta["versi"])
print("Kategori per kolom:", {k: len(v) for k, v in kategori.items()})

# Uji cepat: hasil harus sama dengan notebook
contoh = DF[FITUR].head(3)
print(MODEL.predict_proba(ENCODER.transform(contoh)))

# Unduh folder model (zip) ke komputer
import shutil
shutil.make_archive("model_jamur", "zip", "model")
from google.colab import files
files.download("model_jamur.zip")
