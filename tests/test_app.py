"""Pengujian fungsional. Jalankan: pytest -q"""
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as aplikasi  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(aplikasi, "DB_PATH", tmp_path / "t.db")
    return aplikasi.app.test_client()


def isian():
    return {k: str(v) for k, v in aplikasi.contoh_isian().items()}


def test_halaman_utama(client):
    for url in ["/", "/cek", "/csv", "/riwayat", "/tentang", "/health", "/contoh.csv"]:
        assert client.get(url).status_code == 200, url


def test_prediksi_valid(client):
    r = client.post("/predict", data=isian())
    assert r.status_code == 200
    assert b"Peluang beracun" in r.data


def test_kategori_tidak_valid(client):
    d = isian()
    d["warna_tudung"] = "ungu-neon"
    assert client.post("/predict", data=d).status_code == 400


def test_angka_negatif_dan_huruf(client):
    d = isian()
    d["diameter_tudung_cm"] = "-5"
    d["tinggi_batang_cm"] = "abc"
    r = client.post("/predict", data=d)
    assert r.status_code == 400
    assert b"diameter" in r.data.lower()


def test_input_kosong(client):
    assert client.post("/predict", data={}).status_code == 400


def test_api(client):
    r = client.post("/api/predict", json=isian())
    j = r.get_json()
    assert r.status_code == 200
    assert abs(j["peluang_beracun"] + j["peluang_dapat_dimakan"] - 1) < 1e-3
    assert j["waktu_proses_ms"] >= 0


def test_api_error(client):
    assert client.post("/api/predict", json={"x": 1}).status_code == 400


def test_riwayat_tersimpan(client):
    client.post("/predict", data=isian())
    assert b"Belum ada prediksi" not in client.get("/riwayat").data


def test_status_ambang():
    assert aplikasi.status_dari(0.95)["kode"] == "bahaya"
    assert aplikasi.status_dari(0.45)["kode"] == "waspada"
    assert aplikasi.status_dari(0.30)["kode"] == "waspada"
    assert aplikasi.status_dari(0.15)["kode"] == "ragu"
    assert aplikasi.status_dari(0.01)["kode"] == "aman"


def test_csv_massal(client):
    csv_bytes = client.get("/contoh.csv").data
    r = client.post("/csv", data={"berkas": (io.BytesIO(csv_bytes), "a.csv"), "aksi": "unduh"},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    assert b"peluang_beracun" in r.data


def test_csv_kolom_kurang(client):
    r = client.post("/csv", data={"berkas": (io.BytesIO(b"a,b\n1,2\n"), "x.csv"), "aksi": "lihat"},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_kinerja_prediksi_cepat(client):
    """Satu prediksi harus selesai kurang dari 2 detik (batas longgar untuk server kecil)."""
    import time
    t0 = time.perf_counter()
    assert client.post("/api/predict", json=isian()).status_code == 200
    assert time.perf_counter() - t0 < 2
