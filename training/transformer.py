import inspect
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from training.data import default_dataset_path, prepare_spam_datasets


def train_transformer(
    model_name,
    output_dir,
    *,
    trust_remote_code=False,
    dataset_path=None,
    max_length=256,
    validation_size=0.2,
    seed=42,
    epochs=5,
    batch_size=4,
    learning_rate=2e-5,
    early_stopping_patience=2,
    timings=None,
):
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        EarlyStoppingCallback,
    )

    setup_started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        use_fast=model_name != "ukr-models/xlm-roberta-base-uk",
    )
    tokenizer_load_seconds = perf_counter() - setup_started
    datasets = prepare_spam_datasets(
        dataset_path or default_dataset_path(),
        tokenizer,
        max_length=max_length,
        validation_size=validation_size,
        seed=seed,
    )

    labels = np.asarray(datasets["train"]["labels"], dtype=int)
    counts = np.bincount(labels, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Transformer training data must contain both classes.")
    class_weights = torch.tensor(
        len(labels) / (2.0 * counts),
        dtype=torch.float32,
    )

    model_kwargs = {
        "num_labels": 2,
        "trust_remote_code": trust_remote_code,
        "id2label": {0: "not_spam", 1: "spam"},
        "label2id": {"not_spam": 0, "spam": 1},
    }
    if trust_remote_code:
        model_kwargs["low_cpu_mem_usage"] = False

    model_load_started = perf_counter()
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        **model_kwargs,
    )
    model_load_seconds = tokenizer_load_seconds + perf_counter() - model_load_started
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            if any(parameter.is_meta for parameter in module.parameters()):
                module.to_empty(device="cpu")
                module.reset_parameters()

    def compute_metrics(prediction):
        predicted = np.argmax(prediction.predictions, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            prediction.label_ids,
            predicted,
            average="binary",
            pos_label=1,
            zero_division=0,
        )
        return {
            "accuracy": float(accuracy_score(prediction.label_ids, predicted)),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    training_arguments = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": max(batch_size, 16),
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "seed": seed,
        "data_seed": seed,
        "logging_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_f1",
        "greater_is_better": True,
        "report_to": "none",
        "fp16": bool(torch.cuda.is_available()),
    }
    arguments_signature = inspect.signature(TrainingArguments.__init__).parameters
    evaluation_argument = (
        "eval_strategy"
        if "eval_strategy" in arguments_signature
        else "evaluation_strategy"
    )
    training_arguments[evaluation_argument] = "epoch"
    if timings is not None:
        training_arguments["disable_tqdm"] = True
    arguments = TrainingArguments(**training_arguments)

    class WeightedTrainer(Trainer):
        def compute_loss(
            self,
            model,
            inputs,
            return_outputs=False,
            num_items_in_batch=None,
        ):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits,
                labels,
                weight=class_weights.to(
                    device=outputs.logits.device,
                    dtype=outputs.logits.dtype,
                ),
            )
            return (loss, outputs) if return_outputs else loss

    trainer_options = {
        "model": model,
        "args": arguments,
        "train_dataset": datasets["train"],
        "eval_dataset": datasets["validation"],
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(
            early_stopping_patience=early_stopping_patience,
        )],
    }
    trainer_signature = inspect.signature(Trainer.__init__).parameters
    tokenizer_argument = (
        "processing_class"
        if "processing_class" in trainer_signature
        else "tokenizer"
    )
    trainer_options[tokenizer_argument] = tokenizer
    trainer = WeightedTrainer(**trainer_options)

    sync_cuda = timings is not None and arguments.device.type == "cuda"
    if sync_cuda:
        torch.cuda.synchronize(arguments.device)
    started = perf_counter()
    if timings is not None:
        timings["model_load_seconds"] = model_load_seconds
        timings["training_setup_seconds"] = started - setup_started - model_load_seconds
    trainer.train()
    if sync_cuda:
        torch.cuda.synchronize(arguments.device)
    if timings is not None:
        timings["training_seconds"] = perf_counter() - started
    validation_metrics = trainer.evaluate()
    output_path = Path(output_dir)
    trainer.save_model(output_path)
    tokenizer.save_pretrained(output_path)
    trainer.validation_metrics = validation_metrics
    return trainer

# import inspect
# from pathlib import Path
# import torch
# import numpy as np
# from sklearn.metrics import accuracy_score, precision_recall_fscore_support
#
# from training.data import default_dataset_path, prepare_spam_datasets
#
#
# def train_transformer(
#     model_name,
#     output_dir,
#     *,
#     trust_remote_code=False,
#     dataset_path=None,
#     max_length=256,
#     validation_size=0.2,
#     seed=42,
#     epochs=3,
#     batch_size=8,
#     learning_rate=2e-5,
# ):
#     from transformers import (
#         AutoModelForSequenceClassification,
#         AutoTokenizer,
#         DataCollatorWithPadding,
#         Trainer,
#         TrainingArguments,
#     )
#
#     tokenizer = AutoTokenizer.from_pretrained(
#         model_name,
#         trust_remote_code=trust_remote_code,
#         # This checkpoint ships SentencePiece, without a tokenizer.json.
#         use_fast=model_name != "ukr-models/xlm-roberta-base-uk",
#     )
#     datasets = prepare_spam_datasets(
#         dataset_path or default_dataset_path(),
#         tokenizer,
#         max_length=max_length,
#         validation_size=validation_size,
#         seed=seed,
#     )
#     model_kwargs = {
#         "num_labels": 2,
#         "trust_remote_code": trust_remote_code,
#         "id2label": {0: "not_spam", 1: "spam"},
#         "label2id": {"not_spam": 0, "spam": 1},
#     }
#     if trust_remote_code:
#         model_kwargs["low_cpu_mem_usage"] = False
#
#     model = AutoModelForSequenceClassification.from_pretrained(
#         model_name, **model_kwargs
#     )
#     for module in model.modules():
#         if isinstance(module, torch.nn.Linear):
#             if any(parameter.is_meta for parameter in module.parameters()):
#                 module.to_empty(device="cpu")
#                 module.reset_parameters()
#
#     def compute_metrics(prediction):
#         predicted_labels = np.argmax(prediction.predictions, axis=-1)
#         precision, recall, f1, _ = precision_recall_fscore_support(
#             prediction.label_ids,
#             predicted_labels,
#             average="binary",
#             zero_division=0,
#         )
#         return {
#             "accuracy": accuracy_score(prediction.label_ids, predicted_labels),
#             "precision": precision,
#             "recall": recall,
#             "f1": f1,
#         }
#
#     training_arguments = {
#         "output_dir": str(output_dir),
#         "num_train_epochs": epochs,
#         "per_device_train_batch_size": batch_size,
#         "per_device_eval_batch_size": batch_size,
#         "learning_rate": learning_rate,
#         "weight_decay": 0.01,
#         "warmup_ratio": 0.1,
#         "seed": seed,
#         "data_seed": seed,
#         "logging_strategy": "epoch",
#         "save_strategy": "no",
#         "load_best_model_at_end": False,
#         "report_to": "none",
#     }
#     arguments_signature = inspect.signature(TrainingArguments.__init__).parameters
#     evaluation_argument = (
#         "eval_strategy"
#         if "eval_strategy" in arguments_signature
#         else "evaluation_strategy"
#     )
#     training_arguments[evaluation_argument] = "epoch"
#     arguments = TrainingArguments(**training_arguments)
#
#     trainer_options = {
#         "model": model,
#         "args": arguments,
#         "train_dataset": datasets["train"],
#         "eval_dataset": datasets["validation"],
#         "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
#         "compute_metrics": compute_metrics,
#     }
#     trainer_signature = inspect.signature(Trainer.__init__).parameters
#     tokenizer_argument = (
#         "processing_class"
#         if "processing_class" in trainer_signature
#         else "tokenizer"
#     )
#     trainer_options[tokenizer_argument] = tokenizer
#     trainer = Trainer(**trainer_options)
#
#     trainer.train()
#     trainer.evaluate()
#
#     output_path = Path(output_dir)
#     trainer.save_model(output_path)
#     tokenizer.save_pretrained(output_path)
#     return trainer
