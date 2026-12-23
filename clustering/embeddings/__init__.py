from .fasttext import FastTextEncoder
from .sentence_transformer import (
    SENTENCE_TRANSFORMER_MODELS,
    SentenceTransformerEncoder,
)

EMBEDDING_MODELS = {
    **SENTENCE_TRANSFORMER_MODELS,
    "fasttext": None,
}


def create_encoder(embedding, fasttext_model_path=None):
    if embedding == "fasttext":
        if not fasttext_model_path:
            raise ValueError(
                "Provide a FastText model file with --fasttext-model."
            )
        return FastTextEncoder(fasttext_model_path)

    try:
        model_name = SENTENCE_TRANSFORMER_MODELS[embedding]
    except KeyError as error:
        raise ValueError(f"Unknown embedding model: {embedding}") from error
    return SentenceTransformerEncoder(model_name)
