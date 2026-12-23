import pickle
from pathlib import Path


class SpamMessageClassifier:
    def __init__(self, language):
        from keras import models

        model_directory = Path(__file__).resolve().parents[1] / language
        self.__model = models.load_model(
            model_directory / "spam_classification_model.keras"
        )
        with (model_directory / "tokenizer.pkl").open("rb") as handle:
            self.__tokenizer = pickle.load(handle)

    def filter_messages(self, messages):
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        sequences = self.__tokenizer.texts_to_sequences(messages)
        padded_sequences = pad_sequences(
            sequences, maxlen=100, padding="post", truncating="post"
        )
        predictions = self.__model.predict(padded_sequences, verbose=0)
        labels = (predictions > 0.5).astype(int)

        contains_spam = 1 in labels
        filtered_messages = [
            message for message, label in zip(messages, labels) if label == 0
        ]
        return filtered_messages, contains_spam
