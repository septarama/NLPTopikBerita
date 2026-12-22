import json
import os

import altair as alt
import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HF_REPO_ID = "nonono9999/indobert-berita"
LOCAL_DIR = "model_indoBERT_berita"  # dipakai jika ada (uji di laptop)

EXAMPLES = {
    "Keuangan": "Bank Indonesia mempertahankan suku bunga acuan",
    "Olahraga": "Timnas Indonesia menang tipis di laga uji coba",
    "Teknologi": "Ponsel lipat terbaru resmi meluncur di Indonesia",
    "Wisata": "Pantai tersembunyi di Gunungkidul ramai dikunjungi turis",
}

st.set_page_config(page_title="Klasifikasi Topik Berita", page_icon="📰")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:wght@500;700&display=swap');
h1, h2, h3 {font-family: 'Newsreader', Georgia, serif !important;}
.masthead {border-top: 6px solid #14213D; border-bottom: 1px solid #14213D;
           padding: .4rem 0 1rem; margin-bottom: 1.2rem;}
.masthead h1 {margin: 0; font-size: 2.6rem;}
.masthead p {margin: 0;}
</style>
<div class="masthead"><h1>Klasifikasi Topik Berita</h1>
<p>Mengenali topik dari judul berita berbahasa Indonesia dengan IndoBERT</p></div>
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


def use_example(text):
    st.session_state.title = text


single, batch, about = st.tabs(["Satu judul", "Banyak judul", "Tentang model"])

with single:
    st.write("Coba contoh:")
    for col, (name, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        col.button(name, on_click=use_example, args=(text,))
    title = st.text_input("Judul berita", key="title",
                          placeholder="Ketik judul, lalu tekan Enter")
    if title.strip():
        probs = predict([title.strip()])[0]
        data = pd.DataFrame({"Kategori": [category(i) for i in range(len(probs))],
                             "Probabilitas": probs})
        top = data.loc[data["Probabilitas"].idxmax()]
        st.subheader(f"Topik: {top['Kategori']}")
        st.write(f"Tingkat keyakinan model: **{top['Probabilitas']:.1%}**")
        if top["Probabilitas"] < 0.6:
            st.info("Model kurang yakin. Judul ini mungkin mencakup lebih dari satu topik.")
        chart = alt.Chart(data).mark_bar().encode(
            x=alt.X("Probabilitas:Q", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Kategori:N", sort="-x", title=None),
            color=alt.condition(alt.datum.Kategori == top["Kategori"],
                                alt.value("#B3261E"), alt.value("#B8C0CC")),
            tooltip=["Kategori", alt.Tooltip("Probabilitas:Q", format=".2%")],
        )
        st.altair_chart(chart, use_container_width=True)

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
