MODEL_NAME = "stabilityai/sd-turbo"

# training settings
LORA_RANK = 4
LEARNING_RATE = 1e-4
TRAIN_STEPS = 200
IMAGE_SIZE = 512

# paths
MODEL_DIR = "./models/base"
LORA_DIR = "./models/lora"
TRAIN_DIR = "./data/train"
