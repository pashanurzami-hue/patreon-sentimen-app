# Deploy ke Streamlit Community Cloud

## Isi repositori GitHub (semua di folder paling atas, bukan di dalam subfolder)
app.py, preprocessing.py, train.py, requirements.txt (pakai yang di kit ini),
.gitignore, README.md, models.joblib, metrics.json, kamus_tidak_baku.csv

JANGAN unggah file CSV ulasan (Hasil_*.csv, hasil_scraper_*.csv).
Versi di requirements.txt sengaja dikunci sama dengan laptop tempat model dilatih,
karena models.joblib harus dibuka dengan versi scikit-learn yang sama.

## Langkah
1. Buat akun di github.com, lalu New repository (mis. nama: sentimen-patreon).
2. Di halaman repo: Add file > Upload files, seret semua file di atas, lalu Commit changes.
3. Buka share.streamlit.io, login dengan GitHub.
4. Create app > pilih repositori, branch main, Main file path: app.py.
5. Advanced settings > Python version: 3.12.
6. Deploy. Tunggu beberapa menit sampai jalan. Link: namaapp.streamlit.app
