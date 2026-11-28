import re
import string

import pandas as pd
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def clean_text(df):
    print(f"Starting text cleaning for {len(df):,} rows.")

    print("Replacing URLs, mentions, and hashtags...")
    df["text"] = df["text"].str.replace(r"(?:https?://|www\.)[^\s)\]]+", "URL", regex=True)
    df["text"] = df["text"].str.replace(r"@\w+", "", regex=True)
    df["text"] = df["text"].str.replace("#", "", regex=False)

    print("Downloading/checking NLTK resources...")
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    global stop_words
    stop_words = set(stopwords.words("english"))

    df["text"] = _apply_with_progress(df["text"], clean, "Cleaning words")
    print("Normalizing whitespace...")
    df["text"] = df["text"].str.lower()
    df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    print("Text cleaning complete.")
    return df


def _apply_with_progress(series, func, stage, chunk_size=10000):
    total = len(series)
    print(f"{stage}: 0% (0/{total:,})")
    if total == 0:
        print(f"{stage}: complete (no rows)")
        return series.copy()

    chunks = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunks.append(series.iloc[start:end].apply(func))
        print(f"{stage}: {end * 100 // total}% ({end:,}/{total:,})")
    return pd.concat(chunks)

stop_words = set()
lemmatizer = WordNetLemmatizer()
punct_re = re.compile(f"[{re.escape(string.punctuation)}]")


def clean(text):
    if not isinstance(text, str):
        return text
    text = punct_re.sub(" ", text.lower())
    words = [
        lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words
    ]
    return " ".join(words)
