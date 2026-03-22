# # =========================
# # STEP 0: INSTALL (IMPORTANT)
# # =========================
# !pip install -U transformers datasets kagglehub torch

# # Restart runtime after this cell if needed

# # =========================
# # IMPORTS
# # =========================
# import pandas as pd
# import kagglehub
# import os
# import random
# from datasets import Dataset
# from transformers import (
#     DistilBertTokenizerFast,
#     DistilBertForSequenceClassification,
#     Trainer,
#     TrainingArguments
# )
# import torch

# # =========================
# # STEP 1: LOAD HUMAN DATA
# # =========================
# print("Downloading dataset...")
# path = kagglehub.dataset_download("youssefelebiary/human-written-text")

# file_path = os.path.join(path, "Human.csv")
# df = pd.read_csv(file_path)

# df = df.sample(4000, random_state=42)
# df = df[['Text']]
# df['label'] = 0

# # =========================
# # STEP 2: CREATE AI DATA
# # =========================
# topics = ["technology", "healthcare", "education", "business", "climate change"]

# templates = [
#     "The advancement of {} has significantly influenced modern society.",
#     "In recent years, {} has become a major area of focus.",
#     "{} plays a crucial role in shaping the future.",
#     "Experts believe that {} will continue to evolve.",
#     "The development of {} has introduced both opportunities and challenges."
# ]

# ai_texts = []
# for _ in range(4000):
#     ai_texts.append(random.choice(templates).format(random.choice(topics)))

# df_ai = pd.DataFrame({'Text': ai_texts})
# df_ai['label'] = 1

# # =========================
# # STEP 3: COMBINE + SHUFFLE
# # =========================
# df = pd.concat([df, df_ai])
# df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# # =========================
# # STEP 4: CONVERT TO HF DATASET
# # =========================
# dataset = Dataset.from_pandas(df)

# # =========================
# # STEP 5: TOKENIZER
# # =========================
# tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')

# def tokenize(example):
#     return tokenizer(example['Text'], truncation=True, padding='max_length', max_length=128)

# dataset = dataset.map(tokenize, batched=True)

# dataset = dataset.train_test_split(test_size=0.2)

# # =========================
# # STEP 6: FORMAT FOR TORCH
# # =========================
# dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

# # =========================
# # STEP 7: MODEL
# # =========================
# model = DistilBertForSequenceClassification.from_pretrained(
#     'distilbert-base-uncased',
#     num_labels=2
# )

# # =========================
# # STEP 8: TRAINING (FIXED)
# # =========================
# training_args = TrainingArguments(
#     output_dir='./results',
#     per_device_train_batch_size=8,
#     per_device_eval_batch_size=8,
#     num_train_epochs=2,
#     logging_dir='./logs',
#     save_strategy="epoch"   # safe for all versions
# )

# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=dataset['train'],
#     eval_dataset=dataset['test'],
# )

# # =========================
# # TRAIN
# # =========================
# trainer.train()

# # =========================
# # SAVE MODEL
# # =========================
# model.save_pretrained("bert_model")
# tokenizer.save_pretrained("bert_model")

# print("✅ Model saved!")

# # =========================
# # DOWNLOAD
# # =========================
# from google.colab import files
# import shutil

# shutil.make_archive("bert_model", 'zip', "bert_model")
# files.download("bert_model.zip")