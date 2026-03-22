import streamlit as st
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="AI Text Detector",
    page_icon="🧠",
    layout="centered"
)

# 🔥 CHANGE THIS
MODEL_NAME = "Dilpreet0457/bert-text-classifier"

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME)
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    model.eval()
    return model, tokenizer

with st.spinner("🔄 Loading BERT model..."):
    model, tokenizer = load_model()

# =========================
# UI
# =========================
st.title("🧠 Human vs AI Text Classifier (BERT)")
st.write("Detect whether text is Human-written or AI-generated")

st.divider()

text = st.text_area("✍️ Enter text here:", height=200)

# =========================
# PREDICT
# =========================
if st.button("🔍 Predict"):
    if text.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)

        ai_prob = probs[0][1].item()
        human_prob = probs[0][0].item()

        st.divider()

        if ai_prob > human_prob:
            st.error(f"🤖 AI Generated ({ai_prob*100:.2f}%)")
            st.progress(ai_prob)
        else:
            st.success(f"✅ Human Written ({human_prob*100:.2f}%)")
            st.progress(human_prob)

# =========================
# FOOTER
# =========================
st.divider()
st.caption("Built with ❤️ using BERT & Streamlit")