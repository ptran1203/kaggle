from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
print("DONE", p)
