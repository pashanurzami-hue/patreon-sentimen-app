# Aplikasi Analisis Sentimen Ulasan Patreon

Aplikasi web (Streamlit) untuk mengklasifikasikan ulasan aplikasi Patreon menjadi Positif/Negatif,
memakai pipeline dan tujuh model dari penelitian (BoW + SVM, KNN, Naive Bayes, Random Forest,
Decision Tree, Neural Network, Logistic Regression).

## Menjalankan
1. `pip install -r requirements.txt`
2. Letakkan `Hasil_Preprocessing_Data_Final_Satu_Arah.csv` (hasil sel terakhir notebook, ada di
   Google Drive/Colab kamu) di folder ini, lalu latih model:
   `python train.py Hasil_Preprocessing_Data_Final_Satu_Arah.csv`
   Ini membuat `models.joblib` dan `metrics.json`.
3. `streamlit run app.py`

Pertama kali jalan, aplikasi mengunduh kamus kata tidak baku dan stopword NLTK (perlu internet).

## Fitur
- Prediksi satu ulasan + keyakinan, kata berpengaruh, dan tahapan praproses
- Prediksi massal dari CSV dan unduh hasil
- Tabel performa semua model, grafik, dan matriks konfusi

## Catatan
- Model dilatih pada data latih (80%) seperti di jurnal; angka performa sama dengan jurnal bila CSV sama.
- Data kecil (143 ulasan, label dari rating), jadi hasil bersifat indikatif.
