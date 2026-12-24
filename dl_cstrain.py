from huggingface_hub import snapshot_download
pats=[f"data/train-{i:05d}-of-00055.parquet" for i in range(0,55,5)]
print(pats)
print("DONE",snapshot_download("nguyenkhoa/antispoofing-1",repo_type="dataset",allow_patterns=pats,local_dir="ext/csTrain"))
