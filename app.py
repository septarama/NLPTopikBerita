import json
import os

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HF_REPO_ID = "nonono9999/indobert-berita"
LOCAL_DIR = "model_indoBERT_berita"  # dipakai jika ada (uji di laptop)

st.set_page_config(page_title="Klasifikasi Topik Berita", page_icon="📰")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
.stApp {background: #F4F6FB; color: #14213D;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp button, .stApp input {
    font-family: 'Plus Jakarta Sans', sans-serif;}
.hero {background: linear-gradient(120deg, #101A3D, #2B3A8F 65%, #5146C9);
    border-radius: 22px; padding: 2.4rem 2rem; margin-bottom: 1.2rem;}
.hero h1 {color: #fff; font-size: 2.4rem; font-weight: 800; margin: 0; line-height: 1.15;}
.hero p {color: #D5DAFF; margin: .6rem 0 0;}
[data-testid="stForm"], [data-testid="stMetric"] {background: #fff;
    border: 1px solid #E1E5F2; border-radius: 16px; padding: 1.1rem;}
.stApp [data-testid="stFormSubmitButton"] button, .stApp .stButton button {
    background: #3F37C9; color: #fff; border: 0; border-radius: 10px; padding: .5rem 1.4rem;}
.result {background: #fff; border-radius: 16px; border: 1px solid #E1E5F2;
    padding: 1.4rem 1.6rem; margin: 1rem 0;}
.result .top {display: flex; justify-content: space-between; align-items: baseline;
    flex-wrap: wrap; font-size: 2rem; font-weight: 800; margin-bottom: 1rem;}
.result .top span:last-child {color: #3F37C9;}
.row {display: grid; grid-template-columns: 7.5rem 1fr 3.5rem; gap: .8rem;
    align-items: center; margin: .5rem 0; font-size: .9rem;}
.track {background: #EDEFF8; border-radius: 99px; height: 10px; overflow: hidden;}
.fill {background: linear-gradient(90deg, #3F37C9, #8B7CF6); height: 100%;}
.row span:last-child {text-align: right;}
</style>
<div class="hero"><h1>Klasifikasi Topik Berita</h1>
<p>Masukkan judul berita berbahasa Indonesia, IndoBERT akan menebak topiknya.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    is_local = os.path.isdir(LOCAL_DIR)
    source = LOCAL_DIR if is_local else HF_REPO_ID
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()
    path = (os.path.join(LOCAL_DIR, "metadata.json") if is_local
            else hf_hub_download(HF_REPO_ID, "metadata.json"))
    with open(path, encoding="utf-8") as f:
        return tokenizer, model, json.load(f)


tokenizer, model, meta = load_model()


def category(i):
    label = meta["id2label"][str(i)]
    return meta["display_labels"].get(label, label)


def predict(texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=meta["max_length"])
    with torch.no_grad():
        return torch.softmax(model(**inputs).logits, dim=-1).tolist()


single, batch, about = st.tabs(["Satu judul", "Banyak judul", "Tentang model"])

with single:
    with st.form("single"):
        title = st.text_input("Judul berita",
                              placeholder="Tulis judul lengkap, bukan hanya satu kata")
        st.form_submit_button("Klasifikasikan")
    if title.strip():
        probs = predict([title.strip()])[0]
        ranked = sorted(((p, category(i)) for i, p in enumerate(probs)), reverse=True)
        best_p, best = ranked[0]
        bars = "".join(
            f'<div class="row"><span>{name}</span><div class="track">'
            f'<div class="fill" style="width:{p:.1%}"></div></div>'
            f'<span>{p:.1%}</span></div>' for p, name in ranked)
        st.markdown(f'<div class="result"><div class="top"><span>{best}</span>'
                    f'<span>{best_p:.1%}</span></div>{bars}</div>',
                    unsafe_allow_html=True)
        if len(title.split()) < 4:
            st.info("Judul terlalu pendek, hasilnya bisa meleset. Coba judul lengkap.")

with batch:
    raw = st.text_area("Satu judul per baris (maksimal 50)", height=160)
    if st.button("Klasifikasikan", type="primary"):
        lines = [t.strip() for t in raw.splitlines() if t.strip()][:50]
        if not lines:
            st.warning("Isi minimal satu judul.")
        else:
            rows = [{"Judul": t, "Topik": category(p.index(max(p))),
                     "Keyakinan": f"{max(p):.1%}"}
                    for t, p in zip(lines, predict(lines))]
            result = pd.DataFrame(rows)
            st.dataframe(result, hide_index=True, use_container_width=True)
            st.download_button("Unduh CSV", result.to_csv(index=False),
                               "hasil_klasifikasi.csv", "text/csv")

with about:
    st.subheader("Performa pada test set")
    metrics = meta.get("test_metrics", {})
    names = {"accuracy": "Accuracy", "precision_macro": "Precision",
             "recall_macro": "Recall", "f1_macro": "F1 macro"}
    for col, (key, name) in zip(st.columns(4), names.items()):
        col.metric(name, f"{metrics[key]:.2%}" if key in metrics else "-")
    st.subheader("Cara kerja")
    st.markdown(f"""
- **Model dasar:** `{meta.get('base_model', 'IndoBERT')}`, di-fine-tuning untuk {len(meta['id2label'])} kategori.
- **Data:** judul berita Detik.com, dibagi 70% latih, 15% validasi, 15% uji.
- **Batasan:** model hanya membaca judul, bukan isi artikel. Skor keyakinan bukan jaminan benar.
""")
