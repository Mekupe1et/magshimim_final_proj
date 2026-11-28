import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.tokenize import word_tokenize


def vectorizer(df, text_column="text"):
    print(f"Starting TF-IDF vectorization for {len(df):,} rows.")
    vector = TfidfVectorizer(
        stop_words=None,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100_000,
    )

    print("Fitting TF-IDF vocabulary and transforming text...")
    texts = df[text_column].fillna("").astype(str)
    tfidf_matrix = vector.fit_transform(texts)
    print(
        f"TF-IDF complete: {tfidf_matrix.shape[0]:,} rows, "
        f"{tfidf_matrix.shape[1]:,} features."
    )
    return vector, tfidf_matrix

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


def process_text_features(df):
    print("Starting text feature processing.")
    fitted_vectorizer, tfidf_matrix = vectorizer(df)
    print("Text feature processing complete.")
    return df, fitted_vectorizer, tfidf_matrix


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