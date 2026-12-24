from huggingface_hub import snapshot_download
p=snapshot_download("nguyenkhoa/celeba-spoof-for-face-antispoofing-test",repo_type="dataset",allow_patterns=["data/*.parquet","README.md"],local_dir="ext/celebaspoof")
print("DONE",p)
