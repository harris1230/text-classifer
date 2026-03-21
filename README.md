# 🧠 Human vs AI Text Classifier

A Machine Learning project that classifies whether a given text is **Human-written** or **AI-generated** using Natural Language Processing (NLP) techniques.

---

## 🚀 Project Overview

This project uses a combination of:

- **TF-IDF (Term Frequency - Inverse Document Frequency)** for feature extraction
- **Logistic Regression** for classification
- **Streamlit** for building an interactive web interface

The model is trained on a dataset of **human-written text** combined with **AI-generated text** to distinguish between the two.

---

## 📂 Dataset

The dataset consists of:

- Human-written text collected from:
  - Wikipedia
  - Gutenberg Books
  - CNN/DailyMail

- AI-generated text:
  - Synthetic GPT-like text generated using structured templates

---

## ⚙️ Tech Stack

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

---

## 🧠 Model Architecture

```
Text Input → TF-IDF Vectorizer → Logistic Regression → Prediction
```

---

## 📊 Features

- Detects whether text is **Human or AI-generated**
- Displays **confidence score (%)**
- Simple and interactive **web UI**
- Lightweight and fast model

---

## 🛠️ Installation & Setup

### 1. Clone the repository

```bash
git clone <your-repo-link>
cd text-classifier
```

---

### 2. Create virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🧪 Training the Model (Colab)

1. Run the training script in Google Colab
2. Download:
   - `model.pkl`
   - `vectorizer.pkl`

3. Place them in the project root folder

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

Then open:

```
http://localhost:8501
```

---

## 📁 Project Structure

```
text-classifier/
│
├── app.py
├── model.pkl
├── vectorizer.pkl
├── train.py
├── requirements.txt
└── README.md
```

---

## ⚠️ Limitations

- The model is based on **TF-IDF**, which does not capture deep contextual meaning
- May struggle with:
  - Highly natural AI-generated text
  - Emotionally rich human writing

- Performance depends on dataset quality and balance

---

## 🚀 Future Improvements

- Upgrade to **BERT (Transformer-based model)** for better accuracy
- Use real-world AI datasets (GPT outputs)
- Deploy the application online
- Improve UI/UX design

---

## 🎯 Use Cases

- AI content detection
- Educational tools
- Research in NLP
- Content moderation

---

## 🧠 Key Learning Outcomes

- Text preprocessing and feature extraction
- Building classification models
- Handling imbalanced datasets
- Deploying ML models using Streamlit

---

## 📌 Author

**Dilpreet**
Machine Learning Enthusiast

---

## ⭐ Acknowledgements

- Kaggle dataset contributors
- Open-source NLP community

---

## 📜 License

This project is open-source and available for educational and personal use.
