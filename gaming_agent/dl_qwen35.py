from huggingface_hub import hf_hub_download
for f in ["mmproj-F16.gguf", "Qwen3.5-9B-UD-Q4_K_XL.gguf"]:
    p = hf_hub_download("unsloth/Qwen3.5-9B-GGUF", f, local_dir="data/models/qwen35")
    print("done", p, flush=True)
