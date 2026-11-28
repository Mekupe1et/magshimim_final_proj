from pathlib import Path

import joblib
import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import word_tokenize


def vectorizer(
        df,
        text_column="text",
        decade_column="decade"
):
    print(f"Starting TF-IDF vectorization for {len(df):,} rows.")

    missing_columns = [
        column for column in (text_column, decade_column) if column not in df
    ]
    if missing_columns:
        raise ValueError(f"DataFrame is missing required columns: {missing_columns}")
    if df[decade_column].isna().any():
        raise ValueError(f"Column '{decade_column}' must not contain missing values.")

    vectorizers = {}
    tfidf_matrices = {}
    for decade, positions in df.groupby(
        decade_column, sort=True, observed=True
    ).indices.items():
        print(f"Fitting TF-IDF for decade {decade} ({len(positions):,} rows)...")
        vector = TfidfVectorizer(
            stop_words=None,
            ngram_range=(1, 2),
            min_df=2,
            max_features=100_000,
        )
        texts = df.iloc[positions][text_column].fillna("").astype(str)
        try:
            tfidf_matrix = vector.fit_transform(texts)
        except ValueError as error:
            raise ValueError(
                f"Could not fit TF-IDF for decade {decade}: {error}"
            ) from error

        vectorizers[decade] = vector
        tfidf_matrices[decade] = tfidf_matrix
        print(
            f"      {tfidf_matrix.shape[0]:,} rows, "
            f"{tfidf_matrix.shape[1]:,} features."
        )

    print(f"TF-IDF complete for {len(tfidf_matrices)} decades.")
    return vectorizers, tfidf_matrices


def save_tfidf_results(vectorizers, tfidf_matrices, path):
    """Persist the per-decade vectorizers and sparse TF-IDF matrices."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"vectorizers": vectorizers, "tfidf_matrices": tfidf_matrices},
        path,
    )
    print(f"Saved TF-IDF results to {path}.")
    return path


def load_tfidf_results(path):
    """Load vectorizers and matrices previously saved by save_tfidf_results."""
    results = joblib.load(path)
    return results["vectorizers"], results["tfidf_matrices"]


def score_text_by_decade(text, vectorizers, tfidf_matrices):
    """Return each decade's highest cosine similarity to the supplied text."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    if set(vectorizers) != set(tfidf_matrices):
        raise ValueError("Vectorizer and TF-IDF matrix decades do not match.")

    scores = {}
    for decade, vector in vectorizers.items():
        query_vector = vector.transform([text])
        matrix = tfidf_matrices[decade]
        if query_vector.shape[1] != matrix.shape[1]:
            raise ValueError(
                f"Feature count mismatch for decade {decade}: "
                f"query has {query_vector.shape[1]}, matrix has {matrix.shape[1]}."
            )

        similarities = cosine_similarity(
            query_vector, matrix, dense_output=False
        )
        scores[decade] = (
            float(similarities.data.max()) if similarities.nnz else 0.0
        )

    return pd.Series(scores, name="cosine_similarity").sort_values(
        ascending=False
    )


"""
redundant, TF-IDF auto vectorizes
"""
def tokenizer(df):
    print(f"Starting tokenization for {len(df):,} rows.")
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    texts = df["text"].fillna("").astype(str)
    df["tokens"] = _apply_with_progress(texts, word_tokenize, "Tokenizing")
    print("Tokenization complete.")
    return df


def process_text_features(
        df,
        text_column="text",
        decade_column="decade"
):
    print("Starting text feature processing.")
    fitted_vectorizers, tfidf_matrices = vectorizer(
        df, text_column=text_column, decade_column=decade_column
    )
    print("Text feature processing complete.")
    return df, fitted_vectorizers, tfidf_matrices


def _apply_with_progress(series, func, stage, chunk_size=10000):
    total = len(series)
    if total == 0:
        print(f"{stage}: complete (no rows)")
        return series.copy()

    print(f"{stage}: 0% (0/{total:,})")
    chunks = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunks.append(series.iloc[start:end].apply(func))
        print(f"{stage}: {end * 100 // total}% ({end:,}/{total:,})")
    return pd.concat(chunks)