"""Melatih ketujuh model pada data hasil penelitian dan menyimpannya.

Pemakaian:
    python train.py Hasil_Preprocessing_Data_Final_Satu_Arah.csv

CSV harus memuat kolom: stemmed_final (teks hasil stemming), score (rating 1-5),
Sentiment (Positif/Negatif). File ini dihasilkan oleh sel terakhir notebook.
Alur sama dengan jurnal: buang rating 3, split 80:20 berstrata (random_state=42),
CV 5-fold pada data latih, uji pada data uji independen.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODELS = {
    "SVM": lambda: SVC(kernel="linear", random_state=42),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": lambda: MultinomialNB(),
    "Random Forest": lambda: RandomForestClassifier(random_state=42, n_estimators=100),
    "Decision Tree": lambda: DecisionTreeClassifier(random_state=42),
    "Neural Network": lambda: MLPClassifier(random_state=42, hidden_layer_sizes=(100,), max_iter=500),
    "Logistic Regression": lambda: LogisticRegression(max_iter=500, random_state=42),
}


def main(path, out_model="models.joblib", out_metrics="metrics.json"):
    df = pd.read_csv(path)
    df = df[df["score"] != 3].dropna(subset=["stemmed_final", "Sentiment"]).copy()
    X, y = df["stemmed_final"].astype(str), df["Sentiment"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Data latih: {len(Xtr)} | data uji: {len(Xte)}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fitted, metrics = {}, {}
    for name, make in MODELS.items():
        pipe = Pipeline([("vectorizer", CountVectorizer()), ("classifier", make())])
        cv = cross_val_score(pipe, Xtr, ytr, cv=skf, scoring="accuracy")
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        metrics[name] = {
            "cv_mean": float(cv.mean()), "cv_std": float(cv.std()),
            "test_accuracy": float(accuracy_score(yte, pred)),
            "test_precision_macro": float(precision_score(yte, pred, average="macro", zero_division=0)),
            "test_recall_macro": float(recall_score(yte, pred, average="macro", zero_division=0)),
            "test_f1_macro": float(f1_score(yte, pred, average="macro")),
            "confusion_matrix": confusion_matrix(yte, pred, labels=["Negatif", "Positif"]).tolist(),
        }
        fitted[name] = pipe
        print(f"{name:<20} CV {cv.mean()*100:5.2f}% (±{cv.std()*100:4.2f}) | uji {metrics[name]['test_accuracy']*100:5.2f}%")

    best = max(metrics, key=lambda k: metrics[k]["cv_mean"])
    meta = {"n_train": len(Xtr), "n_test": len(Xte), "best_by_cv": best, "models": metrics}
    joblib.dump(fitted, out_model)
    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\nModel terbaik menurut CV data latih: {best}\nTersimpan: {out_model}, {out_metrics}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
