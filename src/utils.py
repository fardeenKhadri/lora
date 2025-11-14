import os

def ensure_dirs():
    for d in ["models/base", "models/lora", "data/train"]:
        os.makedirs(d, exist_ok=True)
