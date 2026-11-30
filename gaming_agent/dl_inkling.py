from huggingface_hub import hf_hub_download
for f in ["mmproj-Inkling-2-Mini-F16.gguf", "Inkling-2-Mini-8GB-32K.gguf"]:
    p = hf_hub_download("drofn/Inkling-2-Mini-8GB-GGUF", f, local_dir="data/models")
    print("done", p, flush=True)
