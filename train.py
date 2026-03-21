# =========================
# INSTALL + IMPORTS
# =========================
# !pip install kagglehub joblib

import pandas as pd
import kagglehub
import os
import gc
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from joblib import dump

# =========================
# STEP 1: LOAD HUMAN DATA
# =========================
print("Downloading dataset...")
path = kagglehub.dataset_download("youssefelebiary/human-written-text")

file_path = os.path.join(path, "Human.csv")
df = pd.read_csv(file_path)

df = df.sample(4000, random_state=42).reset_index(drop=True)

df = df[['Text']]
df['label'] = 0  # Human

# =========================
# STEP 2: GENERATE GPT-LIKE AI DATA 🔥
# =========================
topics = [
    "technology", "healthcare", "education", "business",
    "climate change", "artificial intelligence", "finance",
    "sports", "history", "space exploration"
]

templates = [
    "The advancement of {} has significantly influenced modern society. It has enabled new opportunities while also introducing complex challenges that require thoughtful solutions.",
    "In recent years, {} has become a major area of focus for researchers and professionals. The impact of these developments can be seen across multiple industries.",
    "{} plays a crucial role in shaping the future by driving innovation and improving efficiency. However, it also raises important ethical and social considerations.",
    "One of the key aspects of {} is its ability to transform traditional systems into more efficient and scalable solutions. This transformation is happening at a rapid pace.",
    "Experts believe that {} will continue to evolve, bringing both opportunities and risks. Understanding its implications is essential for long-term sustainability."
]

ai_texts = []

for _ in range(4000):
    topic = random.choice(topics)
    template = random.choice(templates)
    ai_texts.append(template.format(topic))

df_ai = pd.DataFrame({'Text': ai_texts})
df_ai['label'] = 1  # AI

# =========================
# STEP 3: COMBINE + SHUFFLE
# =========================
df = pd.concat([df, df_ai], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# =========================
# STEP 4: SPLIT
# =========================
X = df['Text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# STEP 5: TF-IDF
# =========================
vectorizer = TfidfVectorizer(max_features=8000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# =========================
# STEP 6: MODEL
# =========================
model = LogisticRegression(max_iter=300, class_weight='balanced')
model.fit(X_train_vec, y_train)

# =========================
# STEP 7: EVALUATE
# =========================
y_pred = model.predict(X_test_vec)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Report:\n", classification_report(y_test, y_pred))

# =========================
# STEP 8: SAVE MODEL
# =========================
dump(model, 'model.pkl')
dump(vectorizer, 'vectorizer.pkl')

print("✅ Model saved!")

# =========================
# STEP 9: DOWNLOAD
# =========================
# from google.colab import files
# files.download('model.pkl')
# files.download('vectorizer.pkl')