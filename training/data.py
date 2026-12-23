from datasets import Dataset
from sklearn.model_selection import train_test_split

from training.benchmark_data import SPAM_DATASET_PATH, read_rows


def prepare_spam_datasets(
    csv_path,
    tokenizer,
    max_length=256,
    validation_size=0.2,
    seed=42,
):
    rows = read_rows(csv_path, "labels")
    if {row["labels"] for row in rows} != {"0", "1"}:
        raise ValueError("Spam classification dataset must contain labels 0 and 1.")

    if "split" in rows[0]:
        if any(row["split"] not in {"train", "validation", "test"} for row in rows):
            raise ValueError("Invalid dataset split. Expected train, validation or test.")
        train = [row for row in rows if row["split"] == "train"]
        validation = [row for row in rows if row["split"] == "validation"]
        if not train or not validation:
            raise ValueError("Explicit train and validation splits must be nonempty.")
    else:
        train, validation = train_test_split(
            rows,
            test_size=validation_size,
            random_state=seed,
            stratify=[row["labels"] for row in rows],
        )

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    def make_dataset(split):
        dataset = Dataset.from_dict({
            "text": [row["text"] for row in split],
            "labels": [int(row["labels"]) for row in split],
        })
        return dataset.map(tokenize_batch, batched=True, remove_columns=["text"])

    return {
        "train": make_dataset(train),
        "validation": make_dataset(validation),
    }


def default_dataset_path():
    return SPAM_DATASET_PATH
