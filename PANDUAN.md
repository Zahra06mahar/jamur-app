# Panduan

Panduan lengkap dari Colab sampai online di Render ada di **PANDUAN_RENDER.html** (buka dengan browser).

Jalankan lokal:
```bash
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python buat_model_dummy.py   # hanya bila model asli belum ada
python app.py                # http://127.0.0.1:5001
pytest -q
```
Ambang kehati-hatian dapat diubah lewat environment variable: BATAS_YAKIN (0.70), BATAS_WASPADA (0.30), BATAS_AMAN (0.10).
