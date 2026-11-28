"""Aplikasi web analisis sentimen ulasan aplikasi Patreon (Streamlit)."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import preprocess, preprocess_steps, warnings_list

HERE = os.path.dirname(__file__)
st.set_page_config(page_title="Sentimen Ulasan Patreon", page_icon="💬", layout="wide")

CONTOH = {
    "Keluhan pembayaran": "tidak mendukung pembayaran untuk Indonesia, hanya mengandalkan kartu kredit luar negri dan PayPal",
    "Pujian": "aplikasinya bagus dan mudah dipakai, semoga patreon tetap eksis dan sukses selalu",
    "Permintaan fitur": "tolong tambahkan metode pembayaran via dana, gopay dan qris",
}


@st.cache_resource
def load_models():
    p = os.path.join(HERE, "models.joblib")
    return joblib.load(p) if os.path.exists(p) else None


@st.cache_data
def load_metrics():
    p = os.path.join(HERE, "metrics.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def confidence(pipe, text):
    """Peluang kelas (predict_proba) atau skor sigmoid dari decision_function (SVM)."""
    clf = pipe.named_steps["classifier"]
    classes = list(clf.classes_)
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba([text])[0]
    else:
        d = float(pipe.decision_function([text])[0])
        p_pos = 1 / (1 + np.exp(-d))
        proba = np.array([1 - p_pos, p_pos])
    return dict(zip(classes, proba))


def top_words(pipe, text, k=5):
    """Kata yang paling berpengaruh (hanya model linear / Naive Bayes)."""
    vec, clf = pipe.named_steps["vectorizer"], pipe.named_steps["classifier"]
    vocab = vec.get_feature_names_out()
    idx = vec.transform([text]).nonzero()[1]
    if len(idx) == 0:
        return []
    if hasattr(clf, "coef_") and clf.coef_.shape[0] == 1:
        coef = clf.coef_.toarray() if hasattr(clf.coef_, "toarray") else np.asarray(clf.coef_)
        w = coef[0].ravel()                            # >0 mendukung kelas ke-2 (Positif)
    elif hasattr(clf, "feature_log_prob_"):
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        return []
    return sorted(((vocab[i], float(w[i])) for i in idx), key=lambda t: -abs(t[1]))[:k]


models, meta = load_models(), load_metrics()
st.title("💬 Analisis Sentimen Ulasan Aplikasi Patreon")
st.caption("Klasifikasi ulasan Google Play Store berbahasa Indonesia menjadi Positif / Negatif.")

if models is None:
    st.error("File `models.joblib` belum ada. Jalankan dulu: `python train.py Hasil_Preprocessing_Data_Final_Satu_Arah.csv`")
    st.stop()

for w in warnings_list():
    st.warning(w)

names = list(models)
default = names.index(meta["best_by_cv"]) if meta and meta["best_by_cv"] in names else 0
model_name = st.sidebar.selectbox("Model", names, index=default)
if meta and meta.get("best_by_cv") in meta.get("models", {}):
    _b = meta["best_by_cv"]; _m = meta["models"][_b]
    _fmt = lambda x: f"{x*100:.2f}".replace(".", ",") + "%"
    st.sidebar.markdown(
        f"**Hasil penelitian (model terbaik: {_b})**  \n"
        f"Rata-rata akurasi cross-validation: **{_fmt(_m['cv_mean'])}**  \n"
        f"Akurasi data uji: **{_fmt(_m['test_accuracy'])}**  \n"
        f"Data: {meta['n_train'] + meta['n_test']} ulasan ({meta['n_train']} latih, {meta['n_test']} uji).")
st.sidebar.caption("Performa moderat karena data kecil dan label berasal dari rating, "
                   "jadi gunakan hasil sebagai indikasi.")
pipe = models[model_name]

tab1, tab2, tab3 = st.tabs(["Prediksi satu ulasan", "Prediksi massal (CSV)", "Performa model"])

with tab1:
    c = st.columns(len(CONTOH))
    for col, (label, txt) in zip(c, CONTOH.items()):
        if col.button(label, use_container_width=True):
            st.session_state["teks"] = txt
    teks = st.text_area("Tulis ulasan", key="teks", height=120,
                        placeholder="mis. tolong tambahkan pembayaran lewat dana atau gopay")
    if st.button("Analisis", type="primary") and teks.strip():
        steps = preprocess_steps(teks)
        final = steps["stemming"]
        if not final.strip():
            st.info("Teks kosong setelah praproses, tidak bisa diklasifikasi.")
        else:
            label = pipe.predict([final])[0]
            conf = confidence(pipe, final)
            (st.success if label == "Positif" else st.error)(f"Sentimen: **{label}**")
            m = st.columns(len(conf))
            for col, (k, v) in zip(m, conf.items()):
                col.metric(k, f"{v*100:.1f}%")
            if model_name == "SVM":
                st.caption("Untuk SVM, persentase adalah skor sigmoid dari jarak ke hyperplane (perkiraan keyakinan, bukan probabilitas terkalibrasi).")
            tw = top_words(pipe, final)
            if tw:
                st.markdown("**Kata berpengaruh:** " + ", ".join(
                    f"`{w}` ({'positif' if s > 0 else 'negatif'})" for w, s in tw))
            with st.expander("Tahapan praproses"):
                for k in ["asli", "cleaning", "normalisasi", "stopword", "koreksi", "bersih", "stemming"]:
                    st.markdown(f"**{k}**: {steps[k] or '—'}")

with tab2:
    st.write("Unggah CSV berisi kolom ulasan; hasil prediksi bisa diunduh.")
    up = st.file_uploader("File CSV", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        col = st.selectbox("Kolom teks ulasan", df.columns,
                           index=list(df.columns).index("content") if "content" in df.columns else 0)
        if st.button("Prediksi semua"):
            proc = df[col].astype(str).map(preprocess)
            ok = proc.str.strip() != ""
            df["sentimen"] = None
            df.loc[ok, "sentimen"] = pipe.predict(proc[ok])
            st.write(df["sentimen"].value_counts(dropna=False))
            st.dataframe(df, use_container_width=True)
            st.download_button("Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                               "hasil_sentimen_patreon.csv", "text/csv")

with tab3:
    if not meta:
        st.info("metrics.json tidak ditemukan.")
    else:
        st.caption(f"Data latih {meta['n_train']} | data uji {meta['n_test']} | model terbaik menurut CV: {meta['best_by_cv']}")
        rows = [{"Model": k, "CV 5-fold (%)": v["cv_mean"]*100, "Std (%)": v["cv_std"]*100,
                 "Akurasi uji (%)": v["test_accuracy"]*100, "F1 macro uji": v["test_f1_macro"]}
                for k, v in meta["models"].items()]
        tbl = pd.DataFrame(rows).sort_values("CV 5-fold (%)", ascending=False)
        st.dataframe(tbl.style.format({c: "{:.2f}" for c in tbl.columns if c != "Model"}),
                     use_container_width=True, hide_index=True)
        st.bar_chart(tbl.set_index("Model")[["CV 5-fold (%)", "Akurasi uji (%)"]], stack=False)
        cm = meta["models"][model_name]["confusion_matrix"]
        st.markdown(f"**Matriks konfusi {model_name}** (baris = aktual, kolom = prediksi)")
        st.dataframe(pd.DataFrame(cm, index=["Negatif", "Positif"], columns=["Negatif", "Positif"]))
