import os
import torch
from torch.utils.data import DataLoader
from diffusers import AutoPipelineForText2Image, LoRAConfig
from diffusers.optimization import get_scheduler
from PIL import Image
from torchvision import transforms
from config import *

device = "cpu"

def load_images(path):
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    imgs = []
    for file in os.listdir(path):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            img = Image.open(os.path.join(path, file)).convert("RGB")
            imgs.append(transform(img))
    return imgs

def main():
    pipe = AutoPipelineForText2Image.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
    )

    lora_config = LoRAConfig(
        r=LORA_RANK,
        lora_alpha=16,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )

    pipe.add_adapter(lora_config)

    dataset = load_images(TRAIN_DIR)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    optimizer = torch.optim.Adam(pipe.unet.parameters(), lr=LEARNING_RATE)

    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=10,
        num_training_steps=TRAIN_STEPS,
    )

    pipe.unet.train()

    for step in range(TRAIN_STEPS):
        img = next(iter(dataloader)).to(device)

        loss = pipe(
            prompt="a photo of sk",
            image=img,
        ).loss

        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

        print(f"step {step}/{TRAIN_STEPS}, loss={loss.item()}")

    pipe.save_lora_weights(LORA_DIR)
    print("Saved LoRA weights.")

if __name__ == "__main__":
    main()
