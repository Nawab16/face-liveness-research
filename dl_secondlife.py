from huggingface_hub import snapshot_download
print("DONE", snapshot_download("secondlife-ai/anti-spoofing", repo_type="dataset", local_dir="ext/secondlife", allow_patterns=["*.jpg","*.jpeg","*.png","*.md"]))
