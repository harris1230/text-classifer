import streamlit as st
from joblib import load

# Load model
model = load('model.pkl')
vectorizer = load('vectorizer.pkl')

# UI
st.set_page_config(page_title="AI Text Detector", page_icon="🧠")

st.title("🧠 Human vs AI Text Classifier")
st.write("Check whether a text is Human-written or AI-generated")

text = st.text_area("✍️ Enter text here:")

# Prediction
if st.button("Predict"):
    if text.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
        vec = vectorizer.transform([text])
        result = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]

        if result == 0:
            st.success(f"✅ Human Written ({prob[0]*100:.2f}%)")
        else:
            st.error(f"🤖 AI Generated ({prob[1]*100:.2f}%)")