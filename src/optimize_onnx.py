from diffusers import OnnxRuntimeModel, AutoPipelineForText2Image
import torch
from config import MODEL_NAME
import os

def main():
    print("Exporting to ONNX...")
    pipe = AutoPipelineForText2Image.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)

    pipe.export_onnx(
        save_directory="./models/onnx",
        opset=17
    )

    print("ONNX exported to models/onnx")

if __name__ == "__main__":
    main()
