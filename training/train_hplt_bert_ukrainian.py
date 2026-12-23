from pathlib import Path

from .transformer import train_transformer


MODEL_NAME = "HPLT/hplt_bert_base_uk"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "trained_models" / "hplt-bert-base-uk"


if __name__ == "__main__":
    train_transformer(
        MODEL_NAME,
        OUTPUT_DIR,
        trust_remote_code=True,
    )
