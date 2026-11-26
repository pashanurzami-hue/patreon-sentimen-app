"""Praproses teks ulasan Patreon - mengikuti pipeline pada notebook penelitian.

Urutan: cleaning -> normalisasi kata -> tokenisasi -> stopword removal (negasi dipertahankan)
-> koreksi kamus Patreon -> hapus kata sampah -> stemming Sastrawi.
"""
import os
import re

import pandas as pd

KAMUS_URL = ("https://raw.githubusercontent.com/analisis25/data_kamus_tb/main/"
             "kamus_kata_tidak_baku.csv")
KAMUS_LOKAL = os.path.join(os.path.dirname(__file__), "kamus_tidak_baku.csv")

KATA_NEGASI = {"tidak", "bukan", "belum", "tak", "kurang", "jangan", "tidaklah", "tanpa"}

KAMUS_PATREON = {
    "app": "aplikasi", "apk": "aplikasi", "score": "rating", "hp": "handphone",
    "dolar": "dollar", "paymen": "payment", "pembayaran": "pembayaran",
    "gatau": "tidak tahu", "gabisa": "tidak bisa", "kualiatas": "kualitas",
}

HAPUS_KATA = {
    "ya", "tok", "deh", "wok", "we", "the", "loh", "sih", "up", "pas", "kak", "ai",
    "swt", "abang", "mbak", "idf", "roy", "not", "nih", "cs", "y", "bang", "gue",
    "a", "bu", "mas", "bpk", "dek", "allah", "fery", "fer", "omon", "wo", "lo",
    "kau", "sok", "ku", "tuh", "gua", "om", "ded", "gus", "mu", "you", "vid",
    "lu", "al", "si", "densu", "apps", "patreon", "nya", "yg", "ga", "gak",
    "gakada", "gk", "kalo", "aja",
}

PENGECUALIAN_STEM = {
    "masuk": "masuk", "eksis": "eksis", "gkgk": "tidak",
    "suamiklo": "suami", "walletitu": "wallet",
}

_EMOJI = re.compile(
    "[" "\U0001F600-\U0001F64F" "\U0001F300-\U0001F5FF" "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F" "\U0001F780-\U0001F7FF" "\U0001F800-\U0001F8FF"
    "\U0001FA00-\U0001FA6F" "\U0001FA70-\U0001FAFF" "\U0001F004-\U0001F0CF"
    "\U0001F1E0-\U0001F1FF" "]+", flags=re.UNICODE)

_state = {"kamus": None, "stopwords": None, "stemmer": None, "warnings": []}


def warnings_list():
    """Peringatan komponen opsional yang tidak tersedia (mis. Sastrawi)."""
    load_resources()
    return list(_state["warnings"])


def _load_kamus():
    try:
        if os.path.exists(KAMUS_LOKAL):
            df = pd.read_csv(KAMUS_LOKAL, sep=";")
        else:
            df = pd.read_csv(KAMUS_URL, sep=";")
            df.to_csv(KAMUS_LOKAL, sep=";", index=False)
        df = df.dropna(subset=["Kata Tidak Baku", "Kata Baku"])
        df["Kata Tidak Baku"] = df["Kata Tidak Baku"].astype(str).str.strip()
        df["Kata Baku"] = df["Kata Baku"].astype(str).str.strip()
        # pemetaan 'nya' -> 'ya' dibuang, sama seperti pada penelitian
        df = df[~((df["Kata Tidak Baku"] == "nya") & (df["Kata Baku"] == "ya"))]
        return dict(zip(df["Kata Tidak Baku"], df["Kata Baku"]))
    except Exception as e:  # tidak ada internet / file
        _state["warnings"].append(f"Kamus kata tidak baku tidak termuat ({e}). Normalisasi dilewati.")
        return {}


def _load_stopwords():
    try:
        import nltk
        from nltk.corpus import stopwords
        try:
            words = stopwords.words("indonesian")
        except LookupError:
            nltk.download("stopwords", quiet=True)
            words = stopwords.words("indonesian")
        return set(words) - KATA_NEGASI
    except Exception as e:
        _state["warnings"].append(f"Stopword NLTK tidak tersedia ({e}). Stopword removal dilewati.")
        return set()


def _load_stemmer():
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        return StemmerFactory().create_stemmer()
    except Exception as e:
        _state["warnings"].append(f"Sastrawi tidak terpasang ({e}). Stemming dilewati.")
        return None


def load_resources():
    if _state["kamus"] is None:
        _state["kamus"] = _load_kamus()
        _state["stopwords"] = _load_stopwords()
        _state["stemmer"] = _load_stemmer()


def cleaning(text):
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\d", "", text)
    return re.sub(r"\s+", " ", text.lower().strip())


def preprocess_steps(text):
    """Mengembalikan dict hasil tiap tahap (untuk ditampilkan di aplikasi)."""
    load_resources()
    text = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    s = {"asli": text}
    s["cleaning"] = cleaning(text)
    s["normalisasi"] = " ".join(_state["kamus"].get(w, w) for w in s["cleaning"].split())
    tokens = s["normalisasi"].split()
    s["stopword"] = " ".join(w for w in tokens if w not in _state["stopwords"])
    s["koreksi"] = " ".join(KAMUS_PATREON.get(w, w) for w in s["stopword"].split())
    s["bersih"] = " ".join(w for w in s["koreksi"].split() if w not in HAPUS_KATA)
    stem = _state["stemmer"]
    s["stemming"] = " ".join(
        PENGECUALIAN_STEM.get(w, stem.stem(w) if stem else w) for w in s["bersih"].split())
    return s


def preprocess(text):
    return preprocess_steps(text)["stemming"]
