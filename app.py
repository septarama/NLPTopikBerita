import json
import os

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# GANTI dengan repo model Anda di Hugging Face
HF_REPO_ID = "nonono9999/indobert-berita"
# Jika folder ini ada (uji di laptop), model dibaca dari sini
LOCAL_DIR = "model_indoBERT_berita"

st.set_page_config(page_title="Klasifikasi Topik Berita", page_icon="📰")


@st.cache_resource(show_spinner="Memuat model (pertama kali agak lama)...")
def load_model():
    is_local = os.path.isdir(LOCAL_DIR)
    source = LOCAL_DIR if is_local else HF_REPO_ID
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()
    path = (os.path.join(LOCAL_DIR, "metadata.json") if is_local
            else hf_hub_download(HF_REPO_ID, "metadata.json"))
    with open(path, encoding="utf-8") as f:
        metadata = json.load(f)
    return tokenizer, model, metadata


def predict(text, tokenizer, model, metadata):
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=metadata["max_length"])
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0].tolist()
    rows = []
    for i, p in enumerate(probs):
        label = metadata["id2label"][str(i)]
        rows.append({"Kategori": metadata["display_labels"].get(label, label),
                     "Probabilitas": p})
    return pd.DataFrame(rows).sort_values("Probabilitas", ascending=False)


st.title("📰 Klasifikasi Topik Berita")
st.caption("Fine-tuning IndoBERT pada judul berita Detik.com (9 kategori).")

tokenizer, model, metadata = load_model()

title = st.text_input(
    "Judul berita",
    placeholder="Bank Indonesia mempertahankan suku bunga acuan",
)

if st.button("Prediksi", type="primary"):
    if not title.strip():
        st.warning("Masukkan judul berita terlebih dahulu.")
    else:
        result = predict(title.strip(), tokenizer, model, metadata)
        top = result.iloc[0]
        st.success(f"Kategori: **{top['Kategori']}** ({top['Probabilitas']:.1%})")
        st.bar_chart(result.set_index("Kategori")["Probabilitas"])

with st.sidebar:
    st.header("Performa pada test set")
    for key, value in metadata.get("test_metrics", {}).items():
        st.metric(key.replace("_", " ").title(), f"{value:.2%}")
    st.caption("Model hanya dilatih pada judul, bukan isi artikel.")
