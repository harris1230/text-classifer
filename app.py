import streamlit as st
import os
import zipfile
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

st.set_page_config(page_title="AI Text Detector", page_icon="🧠")

MODEL_DIR = "bert_model"
ZIP_PATH = "model.zip"

# =========================
# DOWNLOAD MODEL (ONLY ONCE)
# =========================
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_DIR):
        st.info("📥 Downloading model... please wait")

        import gdown

        # 🔥 PUT YOUR GOOGLE DRIVE DIRECT LINK HERE
        url = "https://drive.google.com/drive/folders/1AociG1twa4TD-n0Pnnb4QP00zDJRfZUM?usp=sharing"

        gdown.download(url, ZIP_PATH, quiet=False)

        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(MODEL_DIR)

    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)

    model.eval()
    return model, tokenizer

model, tokenizer = load_model()

# =========================
# UI
# =========================
st.title("🧠 Human vs AI Text Classifier (BERT)")
st.write("Detect whether text is Human-written or AI-generated")

text = st.text_area("✍️ Enter text here:")

# =========================
# PREDICTION
# =========================
if st.button("Predict"):
    if text.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)

        ai_prob = probs[0][1].item()
        human_prob = probs[0][0].item()

        if ai_prob > human_prob:
            st.error(f"🤖 AI Generated ({ai_prob*100:.2f}%)")
        else:
            st.success(f"✅ Human Written ({human_prob*100:.2f}%)")