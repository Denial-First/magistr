
SENTENCE_TRANSFORMER_MODELS = {
    "all-minilm-l6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "paraphrase-multilingual-minilm-l12-v2": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ),
    "ukr-paraphrase-multilingual-mpnet-base": (
        "lang-uk/ukr-paraphrase-multilingual-mpnet-base"
    ),
}


class SentenceTransformerEncoder:
    def __init__(self, model_name=None, model_path=None):
        from sentence_transformers import SentenceTransformer

        if model_path is not None:
            self.__model = SentenceTransformer(str(model_path))
        elif model_name is not None:
            self.__model = SentenceTransformer(model_name)
        else:
            raise ValueError("Provide model_name or model_path.")

    def encode(self, messages, *, show_progress_bar=True):
        return self.__model.encode(
            messages,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )

    def save(self, path):
        self.__model.save(str(path))

    @classmethod
    def load(cls, path):
        return cls(model_path=path)
