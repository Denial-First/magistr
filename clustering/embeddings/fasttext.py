from pathlib import Path

import numpy as np


class FastTextEncoder:
    def __init__(self, model_path):
        from fasttext import load_model

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"FastText model file not found: {model_path}")
        self.__model = load_model(str(model_path))

    def encode(self, messages):
        if not messages:
            return np.empty((0, self.__model.get_dimension()), dtype=np.float32)
        return np.vstack([
            self.__model.get_sentence_vector(message)
            for message in messages
        ])
