import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from preprocess import clean_text

BASE = Path(__file__).parent
DATA = BASE / "data" / "data.csv"
MODEL_DIR = BASE / "model" / "indobert-hs-final"
REPORTS = BASE / "reports"

st.set_page_config(page_title="Dashboard Hate Speech", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv(DATA, encoding="latin1")

@st.cache_resource
def load_classifier():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    mdl.eval()
    return tok, mdl

def page_overview(df):
    st.header("Overview")
    n, hs = len(df), int(df["HS"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah tweet", f"{n:,}")
    c2.metric("Non-Hate (HS=0)", f"{n - hs:,}", f"{(n - hs) / n:.1%}", delta_color="off")
    c3.metric("Hate Speech (HS=1)", f"{hs:,}", f"{hs / n:.1%}", delta_color="off")
    counts = df["HS"].map({0: "Non-Hate", 1: "Hate Speech"}).value_counts()
    st.bar_chart(counts)
    st.subheader("Atribut lain (hanya untuk eksplorasi, bukan prediksi model)")
    st.bar_chart(df.drop(columns=["Tweet", "HS"]).sum())

def page_explorer(df):
    st.header("Dataset Explorer")
    label = st.selectbox("Filter HS", ["Semua", "0", "1"])
    query = st.text_input("Cari kata dalam tweet")
    view = df
    if label != "Semua":
        view = view[view["HS"] == int(label)]
    if query:
        view = view[view["Tweet"].str.contains(query, case=False, regex=False)]
    st.write(f"{len(view):,} baris. Peringatan: data berisi kata kasar.")
    st.dataframe(view.head(500))
    st.download_button("Unduh hasil filter (CSV)",
                       view.to_csv(index=False).encode("utf-8"), "hasil_filter.csv")

def page_performance():
    st.header("Model Performance (test set)")
    path = REPORTS / "metrics.json"
    if not path.exists():
        st.info("Hasil evaluasi belum tersedia (reports/metrics.json).")
        return
    m = json.loads(path.read_text())
    for col, key in zip(st.columns(4), ["accuracy", "precision", "recall", "f1"]):
        col.metric(key.title(), f"{m[key]:.4f}")
    st.caption(f"Jumlah data test: {m['n_test']:,}. F1 macro: {m['f1_macro']:.4f}")
    image = REPORTS / "confusion_matrix.png"
    if image.exists():
        st.image(str(image), width=500)
    report = REPORTS / "classification_report.csv"
    if report.exists():
        st.dataframe(pd.read_csv(report, index_col=0))
    preds = REPORTS / "test_predictions.csv"
    if preds.exists():
        d = pd.read_csv(preds)
        st.subheader("Contoh salah prediksi")
        st.dataframe(d[d["y_true"] != d["y_pred"]].head(50))

def page_predict():
    st.header("Predict Text")
    if not MODEL_DIR.exists():
        st.error("Folder model belum ada di model/indobert-hs-final.")
        return
    text = st.text_area("Masukkan teks tweet", max_chars=1000)
    if not st.button("Klasifikasikan"):
        return
    cleaned = clean_text(text)
    if not cleaned:
        st.warning("Teks kosong atau hanya berisi mention/URL.")
        return
    tokenizer, model = load_classifier()
    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=1)[0]
    pred = int(probs.argmax())
    st.subheader("Hasil: " + ("Hate Speech" if pred else "Non-Hate Speech"))
    st.write(f"Probabilitas Non-Hate Speech: {probs[0].item():.3f}")
    st.write(f"Probabilitas Hate Speech: {probs[1].item():.3f}")
    st.caption("Skor adalah keluaran model, bukan kepastian maksud penulis. "
               f"Teks yang dibaca model: {cleaned}")

def page_about():
    st.header("About / Method")
    st.markdown("""
- Model: `indolem/indobert-base-uncased`, di-fine-tuning untuk klasifikasi biner.
- Target: HS (0 = Non-Hate Speech, 1 = Hate Speech). Input: teks tweet.
- Split: 80/10/10 stratified, seed 42, duplikat dibuang sebelum split.
- Batasan: hanya berlaku pada dataset ini; bukan sistem moderasi otomatis.
""")
    path = REPORTS / "metrics.json"
    if path.exists():
        st.json(json.loads(path.read_text())["best_config"])

st.title("Klasifikasi Hate Speech Bahasa Indonesia (IndoBERT)")
menu = st.sidebar.radio("Halaman", ["Overview", "Dataset Explorer",
                        "Model Performance", "Predict Text", "About / Method"])
if menu == "Overview":
    page_overview(load_data())
elif menu == "Dataset Explorer":
    page_explorer(load_data())
elif menu == "Model Performance":
    page_performance()
elif menu == "Predict Text":
    page_predict()
else:
    page_about()
