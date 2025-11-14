# Real Image Generation 

## 1. Install
pip install -r requirements.txt

## 2. Download pretrained base model
# This will automatically happen on first run.

## 3. Run inference
python src/infer.py

## 4. Train LoRA (CPU)
Place images in data/train/
python src/train_lora.py

## 5. Use LoRA
Load the adapter in infer.py if needed.


``` 
python src/infer.py
python src/optimize_onnx.py
python src/webui.py
python src/webcam.py
```