import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = ROOT / "training_data" / "benchmarks"
SPAM_DATASET_PATH = ROOT / "training_data" / "archive" / "spam.csv"
MODULES = ("clustering", "topics", "vectorization", "classification")
NEAR_DUPLICATE_THRESHOLD = 0.92


def read_rows(path, label_column):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or ()
        source_label = label_column
        if label_column == "labels" and "labels" not in fields and "spam" in fields:
            source_label = "spam"
        if not {"text", source_label}.issubset(fields):
            raise ValueError(f"{path} requires text and {label_column} columns.")

        unique = {}
        for row in reader:
            text = (row["text"] or "").strip()
            label = (row[source_label] or "").strip()
            if not text or not label:
                raise ValueError(f"Empty text or label at {path}:{reader.line_num}")
            if text in unique and unique[text][label_column] != label:
                raise ValueError(f"Conflicting labels at {path}:{reader.line_num}")
            if text in unique and unique[text].get("split") != row.get("split"):
                raise ValueError(f"Duplicate text across splits at {path}:{reader.line_num}")
            row["text"] = text
            row[label_column] = label
            unique[text] = row

        if not unique:
            raise ValueError(f"Empty dataset: {path}")
        return list(unique.values())


def near_duplicate_groups(rows, threshold=NEAR_DUPLICATE_THRESHOLD):
    """Return connected-component IDs for exact and near-duplicate texts."""
    count = len(rows)
    if count < 2:
        return np.arange(count, dtype=int)

    try:
        from scipy.sparse.csgraph import connected_components
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.neighbors import NearestNeighbors

        matrix = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            dtype=np.float32,
        ).fit_transform([row["text"] for row in rows])
        neighbours = NearestNeighbors(
            radius=max(0.0, 1.0 - threshold),
            metric="cosine",
            n_jobs=-1,
        ).fit(matrix)
        graph = neighbours.radius_neighbors_graph(
            mode="connectivity",
        )
        graph = graph.maximum(graph.T)
        _, groups = connected_components(
            graph,
            directed=False,
            return_labels=True,
        )
        return groups.astype(int, copy=False)
    except ValueError:
        # Very short or non-textual corpora may have no character n-grams.
        return np.arange(count, dtype=int)


def split_overlap_report(splits, threshold=NEAR_DUPLICATE_THRESHOLD):
    names = ("train", "validation", "test")
    combined = []
    owners = []
    for name in names:
        for row in splits.get(name, []):
            combined.append(row)
            owners.append(name)

    if not combined:
        return {
            "near_duplicate_threshold": threshold,
            "cross_split_near_duplicate_groups": 0,
        }

    groups = near_duplicate_groups(combined, threshold)
    group_splits = defaultdict(set)
    for group, owner in zip(groups, owners):
        group_splits[int(group)].add(owner)

    leaking_groups = [
        group for group, group_names in group_splits.items()
        if len(group_names) > 1
    ]
    return {
        "near_duplicate_threshold": threshold,
        "cross_split_near_duplicate_groups": len(leaking_groups),
    }


def classification_splits(rows, seed, limit=None):
    labels = [row["labels"] for row in rows]
    if set(labels) != {"0", "1"}:
        raise ValueError("Classification requires both labels 0 and 1.")

    if any("split" in row for row in rows):
        if any(row.get("split") not in {"train", "validation", "test"} for row in rows):
            raise ValueError("Every row requires a train, validation or test split.")
        if limit and limit < len(rows):
            raise ValueError("Use SAMPLE_LIMIT = 0 with an explicitly split classification dataset.")
        splits = {
            name: [row for row in rows if row["split"] == name]
            for name in ("train", "validation", "test")
        }
    else:
        if limit and limit < len(rows):
            rows, _ = train_test_split(
                rows,
                train_size=limit,
                stratify=labels,
                random_state=seed,
            )

        # Keep near-identical messages in the same fold to reduce train/test leakage.
        groups = near_duplicate_groups(rows)
        try:
            from sklearn.model_selection import StratifiedGroupKFold

            splitter = StratifiedGroupKFold(
                n_splits=5,
                shuffle=True,
                random_state=seed,
            )
            folds = list(splitter.split(
                np.zeros(len(rows)),
                [row["labels"] for row in rows],
                groups,
            ))
            test_indices = set(folds[0][1].tolist())
            validation_indices = set(folds[1][1].tolist())
            train_indices = set(range(len(rows))) - test_indices - validation_indices

            def select(indices):
                return [rows[index] for index in sorted(indices)]

            splits = {
                "train": select(train_indices),
                "validation": select(validation_indices),
                "test": select(test_indices),
            }
        except (ImportError, ValueError) as error:
            raise ValueError(
                "Could not create leakage-resistant stratified groups. "
                "Provide explicit train/validation/test splits or add more "
                "independent messages per class."
            ) from error

    for name, split in splits.items():
        if {row["labels"] for row in split} != {"0", "1"}:
            raise ValueError(
                f"The {name} split must contain both spam and non-spam. "
                "Add more independent examples or provide explicit stratified splits."
            )
    return splits


def write_rows(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_topics(rows, limit, seed):
    if limit and limit < len(rows):
        rows, _ = train_test_split(
            rows, train_size=limit, stratify=[row["topic"] for row in rows], random_state=seed,
        )
    if len(rows) < 6 or len({row["topic"] for row in rows}) < 2:
        raise ValueError("The topic corpus requires at least six messages and two topics.")
    return rows


def prepare_datasets(modules=MODULES):
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    topic_modules = tuple(module for module in modules if module != "classification")
    metadata = {"benchmark_version": 2}
    if topic_modules:
        metadata.update(prepare_topic_datasets(topic_modules))
    if "classification" in modules:
        metadata.update(prepare_classification_dataset())

    if set(modules) == set(MODULES):
        metadata["limitations"] = (
            "The topic corpus is synthetic and covers broad ordinary topics; it does not measure information-attack detection. "
            "Classification source provenance and label quality must be independently reviewed. "
            "Near-duplicate grouping reduces, but does not guarantee elimination of, semantic leakage."
        )
        (DATA_DIRECTORY / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )


def prepare_topic_datasets(modules):
    source_path = ROOT / "training_data" / "topic_benchmark_source.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    topic_rows = [
        {"text": text, "topic": topic}
        for topic, messages in source.items()
        for text in messages
    ]

    for module in modules:
        write_rows(
            DATA_DIRECTORY / f"{module}.csv",
            topic_rows,
            ("text", "topic"),
        )

    return {
        "topic_origin": "Synthetic Ukrainian messages authored for this benchmark.",
        "topic_source": str(source_path.relative_to(ROOT)),
        "topic_source_sha256": fingerprint(source_path),
        "topic_count": len(source),
        "topic_message_count": len(topic_rows),
        "topic_usage": "The same annotated corpus is used by clustering, topics and vectorization for comparable evaluation.",
    }


def prepare_classification_dataset():
    spam_rows = read_rows(SPAM_DATASET_PATH, "labels")
    columns = ("text", "labels", "split") if any("split" in row for row in spam_rows) else ("text", "labels")
    write_rows(DATA_DIRECTORY / "classification.csv", spam_rows, columns)
    return {
        "classification_origin": str(SPAM_DATASET_PATH.relative_to(ROOT)),
        "classification_source_sha256": fingerprint(SPAM_DATASET_PATH),
        "classification_message_count": len(spam_rows),
        "classification_preparation": "Original binary labels preserved; whitespace trimmed and exact text duplicates removed.",
        "classification_split_strategy": "StratifiedGroupKFold on character n-gram near-duplicate components; explicit provided splits are preserved.",
        "near_duplicate_similarity_threshold": NEAR_DUPLICATE_THRESHOLD,
    }
# import csv
# import hashlib
# import json
# from pathlib import Path
#
# from sklearn.model_selection import train_test_split
#
#
# ROOT = Path(__file__).resolve().parents[1]
# DATA_DIRECTORY = ROOT / "training_data" / "benchmarks"
# SPAM_DATASET_PATH = ROOT / "training_data" / "archive" / "spam.csv"
# MODULES = ("clustering", "topics", "vectorization", "classification")
#
#
# def read_rows(path, label_column):
#     with Path(path).open(encoding="utf-8-sig", newline="") as source:
#         reader = csv.DictReader(source)
#         fields = reader.fieldnames or ()
#         source_label = label_column
#         if label_column == "labels" and "labels" not in fields and "spam" in fields:
#             source_label = "spam"
#         if not {"text", source_label}.issubset(fields):
#             raise ValueError(f"{path} requires text and {label_column} columns.")
#         unique = {}
#         for row in reader:
#             text = (row["text"] or "").strip()
#             label = (row[source_label] or "").strip()
#             if not text or not label:
#                 raise ValueError(f"Empty text or label at {path}:{reader.line_num}")
#             if text in unique and unique[text][label_column] != label:
#                 raise ValueError(f"Conflicting labels at {path}:{reader.line_num}")
#             if text in unique and unique[text].get("split") != row.get("split"):
#                 raise ValueError(f"Duplicate text across splits at {path}:{reader.line_num}")
#             row["text"] = text
#             row[label_column] = label
#             unique[text] = row
#         if not unique:
#             raise ValueError(f"Empty dataset: {path}")
#         return list(unique.values())
#
#
# def classification_splits(rows, seed, limit=None):
#     labels = [row["labels"] for row in rows]
#     if set(labels) != {"0", "1"}:
#         raise ValueError("Classification requires both labels 0 and 1.")
#     if any("split" in row for row in rows):
#         if any(row.get("split") not in {"train", "validation", "test"} for row in rows):
#             raise ValueError("Every row requires a train, validation or test split.")
#         if limit and limit < len(rows):
#             raise ValueError("Use --limit 0 with an explicitly split classification dataset.")
#         splits = {name: [row for row in rows if row["split"] == name]
#                   for name in ("train", "validation", "test")}
#     else:
#         if limit and limit < len(rows):
#             rows, _ = train_test_split(
#                 rows, train_size=limit, stratify=labels, random_state=seed,
#             )
#         pool, test = train_test_split(
#             rows, test_size=0.2, stratify=[row["labels"] for row in rows],
#             random_state=seed,
#         )
#         train, validation = train_test_split(
#             pool, test_size=0.2, stratify=[row["labels"] for row in pool],
#             random_state=seed,
#         )
#         splits = {"train": train, "validation": validation, "test": test}
#     for name, split in splits.items():
#         if {row["labels"] for row in split} != {"0", "1"}:
#             raise ValueError(f"The {name} split must contain both spam and non-spam.")
#     return splits
#
#
# def write_rows(path, rows, columns):
#     with path.open("w", encoding="utf-8", newline="") as destination:
#         writer = csv.DictWriter(destination, fieldnames=columns, extrasaction="ignore")
#         writer.writeheader()
#         writer.writerows(rows)
#
#
# def prepare_datasets():
#     DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
#     source_path = ROOT / "training_data" / "topic_benchmark_source.json"
#     source = json.loads(source_path.read_text(encoding="utf-8"))
#     topic_rows = [
#         {"text": text, "topic": topic}
#         for topic, messages in source.items() for text in messages
#     ]
#     for module in ("clustering", "topics", "vectorization"):
#         path = DATA_DIRECTORY / f"{module}.csv"
#         write_rows(path, topic_rows, ("text", "topic"))
#     spam_rows = read_rows(SPAM_DATASET_PATH, "labels")
#     # Refresh the normalized copy so old benchmark data cannot be reused.
#     classification_path = DATA_DIRECTORY / "classification.csv"
#     write_rows(classification_path, spam_rows, ("text", "labels"))
#     metadata = {
#         "topic_origin": "Synthetic Ukrainian messages authored for this benchmark.",
#         "topic_source": str(source_path.relative_to(ROOT)),
#         "topic_count": len(source),
#         "topic_message_count": len(topic_rows),
#         "topic_usage": "The same annotated corpus is used by clustering, topics and vectorization for comparable evaluation.",
#         "classification_origin": str(SPAM_DATASET_PATH.relative_to(ROOT)),
#         "classification_message_count": len(spam_rows),
#         "classification_preparation": "Original binary labels preserved; whitespace trimmed and exact text duplicates removed.",
#         "limitations": "Small synthetic topic corpus. Results require confirmation on independently annotated real messages. Classification source provenance and near-duplicates require review before publication.",
#     }
#     metadata_path = DATA_DIRECTORY / "metadata.json"
#     metadata_path.write_text(
#         json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
#     )
#
#
# def fingerprint(path):
#     return hashlib.sha256(Path(path).read_bytes()).hexdigest()
