import pickle
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    LSTM,
)
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import set_random_seed, to_categorical

from training.benchmark_data import ROOT, SPAM_DATASET_PATH, classification_splits, read_rows

MAX_LENGTH = 200
VOCAB_SIZE = 3000
EMBEDDING_DIMENSION = 96
LSTM_UNITS = 48


def encode_texts(tokenizer, texts):
    return pad_sequences(
        tokenizer.texts_to_sequences(texts),
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post",
    )


def fit_bilstm(
    X_train,
    y_train,
    X_validation,
    y_validation,
    *,
    epochs=10,
    patience=2,
    seed=42,
    timings=None,
):
    setup_started = perf_counter()
    set_random_seed(seed)
    y_train = np.asarray(y_train, dtype=int)
    y_validation = np.asarray(y_validation, dtype=int)
    if set(np.unique(y_train)) != {0, 1}:
        raise ValueError("BiLSTM training data must contain both classes.")
    if set(np.unique(y_validation)) != {0, 1}:
        raise ValueError("BiLSTM validation data must contain both classes.")

    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)

    train_padded = encode_texts(tokenizer, X_train)
    validation_padded = encode_texts(tokenizer, X_validation)

    classes = np.array([0, 1])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    class_weights = {
        int(label): float(weight)
        for label, weight in zip(classes, weights)
    }

    model = Sequential([
        Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIMENSION,
            mask_zero=True,
        ),
        Bidirectional(LSTM(LSTM_UNITS)),
        Dense(32, activation="relu"),
        Dropout(0.35),
        Dense(2, activation="softmax"),
    ])

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            min_delta=1e-4,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=1e-5,
        ),
    ]

    train_targets = to_categorical(y_train, num_classes=2)
    validation_targets = to_categorical(y_validation, num_classes=2)
    if timings is not None:
        model(train_padded[:32], training=False).numpy()
        timings["training_setup_seconds"] = perf_counter() - setup_started
    started = perf_counter()
    history = model.fit(
        train_padded,
        train_targets,
        epochs=epochs,
        validation_data=(
            validation_padded,
            validation_targets,
        ),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0 if timings is not None else 2,
    )
    if timings is not None:
        timings["training_seconds"] = perf_counter() - started
    return model, tokenizer, history


def train_model():
    from tensorflow.keras.utils import set_random_seed

    set_random_seed(42)
    splits = classification_splits(
        read_rows(SPAM_DATASET_PATH, "labels"),
        seed=42,
    )
    train, validation, test = (
        splits[name] for name in ("train", "validation", "test")
    )
    model, tokenizer, _ = fit_bilstm(
        [row["text"] for row in train],
        [int(row["labels"]) for row in train],
        [row["text"] for row in validation],
        [int(row["labels"]) for row in validation],
    )
    predictions = model.predict(
        encode_texts(tokenizer, [row["text"] for row in test]),
        verbose=0,
    ).argmax(axis=1)
    accuracy = np.mean(
        predictions == np.asarray([int(row["labels"]) for row in test])
    )
    print(f"Test accuracy: {accuracy:.3f}")

    model.save(ROOT / "spam_classification_model1.keras")
    with (ROOT / "tokenizer1.pkl").open("wb") as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    train_model()

# import pickle
# from pathlib import Path
# import sys
#
# if __package__ in (None, ""):
#     sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
#
# from tensorflow.keras.layers import (
#     Bidirectional,
#     Dense,
#     Dropout,
#     Embedding,
#     GlobalMaxPooling1D,
#     LSTM,
# )
# from tensorflow.keras import Sequential
# from tensorflow.keras.preprocessing.text import Tokenizer
# from tensorflow.keras.preprocessing.sequence import pad_sequences
# from tensorflow.keras.utils import to_categorical
#
# from training.benchmark_data import ROOT, SPAM_DATASET_PATH, classification_splits, read_rows
#
# MAX_LENGTH = 200
#
#
# def train_model():
#     splits = classification_splits(read_rows(SPAM_DATASET_PATH, "labels"), seed=42)
#     train, validation, test = (splits[name] for name in ("train", "validation", "test"))
#     model, tokenizer, _ = fit_bilstm(
#         [row["text"] for row in train], [int(row["labels"]) for row in train],
#         [row["text"] for row in validation], [int(row["labels"]) for row in validation],
#     )
#     test_texts = encode_texts(tokenizer, [row["text"] for row in test])
#     test_labels = to_categorical([int(row["labels"]) for row in test], num_classes=2)
#     _, accuracy = model.evaluate(test_texts, test_labels)
#     print(f"Test accuracy: {accuracy:.2f}")
#
#     model.save(ROOT / 'spam_classification_model1.keras')
#     with (ROOT / 'tokenizer1.pkl').open('wb') as handle:
#         pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
#
#
# def encode_texts(tokenizer, texts):
#     return pad_sequences(
#         tokenizer.texts_to_sequences(texts), maxlen=MAX_LENGTH,
#         padding='post', truncating='post',
#     )
#
#
# def fit_bilstm(X_train, y_train, X_validation, y_validation, epochs=5):
#     y_train = to_categorical(y_train, num_classes=2)
#     y_validation = to_categorical(y_validation, num_classes=2)
#
#     vocab_size = 3000
#     oov_token = "<OOV>"
#
#     tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
#     tokenizer.fit_on_texts(X_train)
#
#     X_train_pad = encode_texts(tokenizer, X_train)
#     X_validation_pad = encode_texts(tokenizer, X_validation)
#
#     model = Sequential([
#         Embedding(vocab_size, 64, input_length=MAX_LENGTH),
#         Bidirectional(LSTM(32, return_sequences=True)),
#         GlobalMaxPooling1D(),
#         Dense(16, activation='relu'),
#         Dense(32, activation='relu'),
#         Dropout(0.2),
#         Dense(2, activation='softmax')
#     ])
#
#     model.compile(
#         loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy']
#     )
#     model.fit(
#         X_train_pad, y_train, epochs=epochs,
#         validation_data=(X_validation_pad, y_validation),
#     )
#     return model, tokenizer, X_validation_pad
#
#
# if __name__ == "__main__":
#     train_model()
