from huggingface_hub import login, upload_folder

# Paste your token here
login("YOUR_TOKEN")

upload_folder(
    folder_path="bert_model",
    repo_id="YOUR_USERNAME/bert-text-classifier",
    repo_type="model"
)

print("✅ Model uploaded!")