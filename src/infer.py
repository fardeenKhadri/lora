import torch
from diffusers import AutoPipelineForText2Image, OnnxRuntimeModel
from config import MODEL_NAME, LORA_DIR
from pathlib import Path
from PIL import Image

def load_lora_if_exists(pipe):
    lora_path = Path(LORA_DIR)
    if lora_path.exists() and any(lora_path.iterdir()):
        print("Loading LoRA weights...")
        pipe.load_lora_weights(lora_path)
    else:
        print("No LoRA found, skipping.")
    return pipe

def main(prompt="a cinematic portrait of a warrior"):
    print("Loading pipeline (CPU)...")
    pipe = AutoPipelineForText2Image.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
    ).to("cpu")

    pipe = load_lora_if_exists(pipe)

    image = pipe(prompt, num_inference_steps=4).images[0]
    image.save("output.png")
    print("Saved output.png")

if __name__ == "__main__":
    main()
