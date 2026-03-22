# 🧠 Human vs AI Text Classifier (BERT)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Model](https://img.shields.io/badge/Model-DistilBERT-orange)
![Frontend](https://img.shields.io/badge/Frontend-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 🚀 Overview

This project is a **BERT-based NLP application** that classifies whether a given text is:

- ✅ **Human-written**
- 🤖 **AI-generated**

It uses a fine-tuned **DistilBERT transformer model** to understand context, writing style, and semantic meaning.

---

## 🧠 Model Architecture

```text
Text Input → Tokenizer → DistilBERT → Softmax → Prediction
```

- Uses **DistilBERT (Transformer-based model)**
- Captures **contextual meaning (not just keywords)**
- Outputs prediction with confidence score

---

## 📊 Features

✔ Context-aware classification
✔ Handles tricky AI vs Human text
✔ Confidence score output
✔ Interactive web UI (Streamlit)
✔ High accuracy compared to traditional models

---

## 📂 Dataset

### 🔹 Human Data

- Wikipedia
- Gutenberg Books
- CNN/DailyMail

### 🔹 AI Data

- GPT-style synthetic text
- Multi-topic structured paragraphs

---

## ⚙️ Tech Stack

| Category | Tools                      |
| -------- | -------------------------- |
| Language | Python                     |
| ML/NLP   | Transformers (HuggingFace) |
| Model    | DistilBERT                 |
| Frontend | Streamlit                  |
| Dataset  | Kaggle                     |

---

## 🛠️ Setup Instructions

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/text-classifier.git
cd text-classifier
```

---

### 2️⃣ Create Virtual Environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

---

### 3️⃣ Install Requirements

```bash
pip install -r requirements.txt
```

---

### 4️⃣ Add Model Folder

After training in Google Colab, place:

```text
bert_model/
```

inside project directory.

---

## ▶️ Run the App

```bash
streamlit run app.py
```

Open in browser:

```text
http://localhost:8501
```

---

## 📁 Project Structure

```text
text-classifier/
│
├── app.py
├── bert_model/
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer.json
│   └── ...
├── train.ipynb
├── requirements.txt
└── README.md
```

---

## ⚠️ Limitations

- Requires more memory than traditional ML models
- Initial model loading time is higher
- Accuracy depends on training data quality

---

## 🚀 Future Improvements

- 🌐 Deploy online (Streamlit Cloud / Render)
- 📊 Add evaluation dashboard
- 🧠 Use real GPT-generated datasets
- ⚡ Optimize inference speed

---

## 🎯 Use Cases

- AI content detection
- Academic integrity tools
- NLP research projects
- Content moderation systems

---

## 👨‍💻 Author

**Dilpreet**
Machine Learning & AI Enthusiast

---

## ⭐ Support

If you like this project:

- ⭐ Star this repo
- 🍴 Fork it
- 📢 Share it

---

## 📜 License

This project is open-source and available for educational use.
