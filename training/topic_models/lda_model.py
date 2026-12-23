import ast
import re
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from training.benchmark_data import ROOT


TOKEN_PATTERN = re.compile(r"\w+(?:'\w+)*")
APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'"})


@lru_cache(maxsize=1)
def _ukrainian_analyzer():
    from pymorphy3 import MorphAnalyzer

    return MorphAnalyzer(lang="uk")


@lru_cache(maxsize=50_000)
def _lemma(word):
    parses = _ukrainian_analyzer().parse(word)
    return parses[0].normal_form if parses else word


def tokenize_ukrainian(text, *, stop_words=frozenset()):
    words = TOKEN_PATTERN.findall(text.lower().translate(APOSTROPHES))
    lemmas = (_lemma(word) for word in words if len(word) > 1)
    return [lemma for lemma in lemmas if lemma not in stop_words]


def load_ukrainian_stop_words(path=None):
    path = Path(path) if path else ROOT / "training_data" / "stopwords_ua_list.txt"
    if not path.is_file():
        return []
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    try:
        values = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        values = raw.splitlines()
    if not isinstance(values, (list, tuple, set)):
        raise ValueError(f"Stop-word file must contain a list or one word per line: {path}")
    return sorted({str(word).strip().lower() for word in values if str(word).strip()})


class LDATopicModel:
    def __init__(
        self,
        n_topics=6,
        random_state=42,
        max_features=10_000,
        min_df=2,
        max_df=0.95,
        max_iter=50,
        stop_words=None,
    ):
        if n_topics < 1:
            raise ValueError("The number of LDA topics must be at least 1.")

        stop_words = load_ukrainian_stop_words() if stop_words is None else stop_words
        lemmatized_stop_words = frozenset(
            token
            for word in stop_words
            for token in tokenize_ukrainian(word)
        )
        self.__vectorizer = CountVectorizer(
            lowercase=False,
            max_features=max_features,
            tokenizer=partial(tokenize_ukrainian, stop_words=lemmatized_stop_words),
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=min_df,
            max_df=max_df,
        )
        self.__model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=random_state,
            learning_method="batch",
            max_iter=max_iter,
            evaluate_every=-1,
            n_jobs=-1,
        )

    def fit_predict(self, documents):
        if not documents:
            return np.array([], dtype=int)

        try:
            document_term_matrix = self.__vectorizer.fit_transform(documents)
        except ValueError as error:
            if not str(error).startswith((
                "After pruning, no terms remain",
                "max_df corresponds to < documents than min_df",
            )):
                raise
            # Tiny corpora may have no term occurring often enough for min_df=2.
            vectorizer = self.__vectorizer
            min_df, max_df = vectorizer.min_df, vectorizer.max_df
            try:
                vectorizer.min_df = 1
                vectorizer.max_df = 1.0
                document_term_matrix = vectorizer.fit_transform(documents)
            finally:
                vectorizer.min_df, vectorizer.max_df = min_df, max_df

        if document_term_matrix.shape[1] == 0:
            raise ValueError("No valid terms found for LDA.")

        probabilities = self.__model.fit_transform(document_term_matrix)
        return probabilities.argmax(axis=1).astype(int)

    def coherence_documents(self, documents):
        tokenize = self.__vectorizer.build_tokenizer()
        preprocess = self.__vectorizer.build_preprocessor()
        stop_words = self.__vectorizer.get_stop_words() or frozenset()
        return [
            " ".join(word for word in tokenize(preprocess(document)) if word not in stop_words)
            for document in documents
        ]

    def get_topic_terms(self, top_n=10):
        feature_names = self.__vectorizer.get_feature_names_out()
        return {
            topic_index: [
                feature_names[index]
                for index in topic.argsort()[-top_n:][::-1]
            ]
            for topic_index, topic in enumerate(self.__model.components_)
        }
