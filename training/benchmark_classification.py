"""Benchmark training and prediction for binary spam classifiers."""

import inspect
import json
import pickle
from collections import Counter
from functools import partial
from time import perf_counter

import numpy as np

from training.benchmark_data import classification_splits, fingerprint, read_rows, split_overlap_report, write_rows
from training.benchmark_metrics import classification_scores, select_threshold, write_classification_predictions
from training.benchmark_timing import timed_call, timed_repeats


CLASSIFIERS = ("bilstm", "xlm-roberta", "xlm-roberta-uk", "hplt-bert")


def prepare_classification(dataset_path, split_path, *, seed, sample_limit, require_disjoint):
    splits = classification_splits(read_rows(dataset_path, "labels"), seed, sample_limit)
    overlap = split_overlap_report(splits)
    if require_disjoint and overlap["cross_split_near_duplicate_groups"]:
        raise ValueError(
            "Near-duplicate messages cross classification splits: "
            f"{overlap['cross_split_near_duplicate_groups']} groups. "
            "Review explicit splits before trusting the metrics."
        )
    write_rows(
        split_path,
        (dict(row, split=name) for name, split in splits.items() for row in split),
        ("text", "labels", "split"),
    )
    return splits, {
        "source_sha256": fingerprint(dataset_path),
        "splits_sha256": fingerprint(split_path),
        "splits": {name: len(split) for name, split in splits.items()},
        "near_duplicate_check": overlap,
        "class_counts": {name: dict(Counter(row["labels"] for row in split)) for name, split in splits.items()},
    }


def texts_and_labels(rows):
    return [row["text"] for row in rows], [int(row["labels"]) for row in rows]


def save_predictions(directory, texts, labels, predictions, probabilities, predict_seconds):
    positive_probability = probabilities[:, 1]
    metrics = classification_scores(labels, predictions, positive_probability)
    np.save(directory / "predictions.npy", predictions, allow_pickle=False)
    np.save(directory / "probabilities.npy", positive_probability, allow_pickle=False)
    write_classification_predictions(directory / "predictions.csv", texts, labels, predictions, positive_probability)
    return {
        "predict_seconds": predict_seconds,
        "test_messages_per_second": len(texts) / predict_seconds if predict_seconds > 0 else None,
        **metrics,
    }


def evaluate_training(name, splits, split_path, directory, *, seed, epochs):
    test_texts, test_labels = texts_and_labels(splits["test"])
    validation_texts, validation_labels = texts_and_labels(splits["validation"])
    timings = {}
    if name == "bilstm":
        from tensorflow.keras import backend
        from tensorflow.keras.utils import set_random_seed
        from training.bilstm import encode_texts, fit_bilstm

        backend.clear_session()
        set_random_seed(seed)
        try:
            model, tokenizer, _ = fit_bilstm(
                *texts_and_labels(splits["train"]), validation_texts, validation_labels,
                seed=seed, epochs=epochs, timings=timings,
            )
            encode = partial(encode_texts, tokenizer)
            predict = partial(model.predict, verbose=0)
            predict(encode(validation_texts[:32]))
            validation_probabilities = predict(encode(validation_texts))
            encoded, tokenization_seconds = timed_call(encode, test_texts)
            probabilities, predict_seconds = timed_call(predict, encoded)
            model.save(directory / "model.keras")
            with (directory / "tokenizer.pkl").open("wb") as handle:
                pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            backend.clear_session()
    else:
        from datasets import Dataset
        from scipy.special import softmax
        from training.train_hplt_bert_ukrainian import MODEL_NAME as HPLT
        from training.train_xlm_roberta import MODEL_NAME as XLM
        from training.train_xlm_roberta_base_uk import MODEL_NAME as XLM_UK
        from training.transformer import train_transformer

        model_names = {"hplt-bert": HPLT, "xlm-roberta": XLM, "xlm-roberta-uk": XLM_UK}
        trainer = train_transformer(
            model_names[name], directory, dataset_path=split_path, seed=seed, epochs=epochs,
            trust_remote_code=name == "hplt-bert", timings=timings,
        )
        tokenize = partial(trainer.data_collator.tokenizer, truncation=True, max_length=256)
        trainer.predict(Dataset.from_dict(tokenize(test_texts[:trainer.args.eval_batch_size])))
        validation_probabilities = softmax(trainer.predict(trainer.eval_dataset).predictions, axis=1)
        tokens, tokenization_seconds = timed_call(tokenize, test_texts)
        output, predict_seconds = timed_call(trainer.predict, Dataset.from_dict(tokens))
        probabilities = softmax(output.predictions, axis=1)

    (threshold, threshold_metrics), selection_seconds = timed_call(
        select_threshold, validation_labels, validation_probabilities[:, 1], beta=1.0,
    )
    decisions = {
        "decision_threshold": threshold,
        "threshold_selection": threshold_metrics,
        "threshold_selection_seconds": selection_seconds,
    }
    predictions = (probabilities[:, 1] >= threshold).astype(int)
    metrics = save_predictions(directory, test_texts, test_labels, predictions, probabilities, predict_seconds)
    training_metadata = {
        "model": name,
        "dataset_split_sha256": fingerprint(split_path),
        "seed": seed,
        "epochs": epochs,
        **decisions,
        **timings,
        **{f"{split}_messages": len(rows) for split, rows in splits.items()},
    }
    (directory / "training_metadata.json").write_text(
        json.dumps(training_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return {**timings, **decisions, "tokenization_seconds": tokenization_seconds, **metrics}


def predict_saved_bilstm(model_directory, texts, batch_size, repeats):
    from tensorflow.keras import backend
    from tensorflow.keras.models import load_model
    from training.bilstm import encode_texts

    model_path = model_directory / "model.keras"
    tokenizer_path = model_directory / "tokenizer.pkl"
    for path in (model_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"Classifier artifact not found: {path}")

    try:
        started = perf_counter()
        with tokenizer_path.open("rb") as handle:
            tokenizer = pickle.load(handle)
        model = load_model(model_path, compile=False)
        load_seconds = perf_counter() - started

        encode_texts(tokenizer, texts[:batch_size])
        sequences, tokenization_seconds = timed_call(encode_texts, tokenizer, texts)
        predict = partial(model.predict, batch_size=batch_size, verbose=0)
        predict(sequences)
        probabilities, timing = timed_repeats(predict, sequences, repeats=repeats)
    finally:
        backend.clear_session()
    return probabilities, load_seconds, tokenization_seconds, timing


def predict_saved_transformer(name, model_directory, directory, texts, batch_size, repeats):
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    started = perf_counter()
    options = {"local_files_only": True, "trust_remote_code": name == "hplt-bert"}
    tokenizer = AutoTokenizer.from_pretrained(model_directory, use_fast=name != "xlm-roberta-uk", **options)
    model = AutoModelForSequenceClassification.from_pretrained(model_directory, **options)
    load_seconds = perf_counter() - started

    args = TrainingArguments(
        output_dir=str(directory / "evaluation"), per_device_eval_batch_size=batch_size,
        report_to="none", disable_tqdm=True,
    )
    tokenizer_argument = "processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters else "tokenizer"
    trainer = Trainer(model=model, args=args, **{tokenizer_argument: tokenizer})
    tokenize = partial(tokenizer, truncation=True, max_length=256)
    tokenize(texts[:batch_size])
    tokens, tokenization_seconds = timed_call(tokenize, texts)
    test_data = Dataset.from_dict(tokens)
    trainer.predict(test_data)
    output, timing = timed_repeats(trainer.predict, test_data, repeats=repeats)
    return output.predictions, load_seconds, tokenization_seconds, timing


def evaluate_saved_classifier(name, splits, directory, *, model_source, batch_size, repeats):
    test_texts, test_labels = texts_and_labels(splits["test"])
    model_directory = model_source / name
    if not model_directory.is_dir():
        raise FileNotFoundError(f"Classifier directory not found: {model_directory}")

    if name == "bilstm":
        probabilities, load_seconds, tokenization_seconds, timing = predict_saved_bilstm(
            model_directory, test_texts, batch_size, repeats,
        )
        predictions = probabilities.argmax(axis=1)
    else:
        from scipy.special import softmax

        logits, load_seconds, tokenization_seconds, timing = predict_saved_transformer(
            name, model_directory, directory, test_texts, batch_size, repeats,
        )
        predictions = logits.argmax(axis=1)
        probabilities = softmax(logits, axis=1)
    return {
        "model_load_seconds": load_seconds,
        "tokenization_seconds": tokenization_seconds,
        "predict_timing": timing,
        "prediction_batch_size": batch_size,
        "model_source": str(model_directory),
        **save_predictions(directory, test_texts, test_labels, predictions, probabilities, timing["mean_seconds"]),
    }
