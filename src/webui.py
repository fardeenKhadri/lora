from flask import Flask, render_template_string, request
import torch
from diffusers import AutoPipelineForText2Image
from config import MODEL_NAME, LORA_DIR
from pathlib import Path

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html>
<body style="font-family:Arial;">
<h2>Stable Diffusion – CPU Web UI</h2>
<form method="POST">
  Prompt:<br>
  <input type="text" name="prompt" style="width:400px;"><br><br>
  <input type="submit" value="Generate">
</form>
{% if img %}
<h3>Output:</h3>
<img src="/output.png">
{% endif %}
</body>
</html>
"""

def load_lora(pipe):
    lora_path = Path(LORA_DIR)
    if lora_path.exists() and any(lora_path.iterdir()):
        print("Loading LoRA...")
        pipe.load_lora_weights(lora_path)
    return pipe

@app.route("/", methods=["GET", "POST"])
def index():
    img = False
    if request.method == "POST":
        prompt = request.form.get("prompt")

        pipe = AutoPipelineForText2Image.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,
        ).to("cpu")

        pipe = load_lora(pipe)
        result = pipe(prompt, num_inference_steps=4).images[0]
        result.save("output.png")
        img = True

    return render_template_string(HTML, img=img)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
