from pathlib import Path

from .transformer import train_transformer


MODEL_NAME = "ukr-models/xlm-roberta-base-uk"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "trained_models" / "xlm-roberta-base-uk"


if __name__ == "__main__":
    train_transformer(MODEL_NAME, OUTPUT_DIR)
