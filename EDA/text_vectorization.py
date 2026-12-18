from pathlib import Path
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import nltk
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import word_tokenize
from styleizer import PALETTE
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


def score_texts_by_decade(texts, vectorizers, tfidf_matrices, batch_size=2048):
    """Score texts against each decade's mean TF-IDF profile in batches.

    Returns average cosine similarity to training documents and cosine
    similarity to the normalized mean TF-IDF vector for each decade.
    """
    if set(vectorizers) != set(tfidf_matrices):
        raise ValueError("Vectorizer and TF-IDF matrix decades do not match.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    if isinstance(texts, pd.Series):
        text_series = texts
    else:
        text_series = pd.Series(texts)
    if text_series.empty:
        raise ValueError("texts must contain at least one text.")
    if text_series.isna().any():
        raise ValueError("texts must not contain missing values.")
    if not text_series.map(lambda text: isinstance(text, str)).all():
        raise TypeError("Every value in texts must be a string.")

    decades = sorted(vectorizers)
    average_scores = np.zeros((len(text_series), len(decades)))
    centroid_scores = np.zeros_like(average_scores)
    text_values = text_series.to_numpy()

    for decade_position, decade in enumerate(decades):
        vector = vectorizers[decade]
        matrix = tfidf_matrices[decade]
        if matrix.shape[0] == 0:
            raise ValueError(f"TF-IDF matrix for decade {decade} is empty.")

        mean_vector = np.asarray(matrix.mean(axis=0)).ravel()
        centroid_norm = np.linalg.norm(mean_vector)
        centroid = mean_vector / centroid_norm if centroid_norm else mean_vector

        for start in range(0, len(text_values), batch_size):
            end = min(start + batch_size, len(text_values))
            query_matrix = vector.transform(text_values[start:end])
            if query_matrix.shape[1] != matrix.shape[1]:
                raise ValueError(
                    f"Feature count mismatch for decade {decade}: "
                    f"queries have {query_matrix.shape[1]}, "
                    f"matrix has {matrix.shape[1]}."
                )

            average_scores[start:end, decade_position] = np.asarray(
                query_matrix @ mean_vector
            ).ravel()
            centroid_scores[start:end, decade_position] = np.asarray(
                query_matrix @ centroid
            ).ravel()

    score_frames = {
        "mean_cosine": pd.DataFrame(
            average_scores, index=text_series.index, columns=decades
        ),
        "centroid_cosine": pd.DataFrame(
            centroid_scores, index=text_series.index, columns=decades
        ),
    }
    return score_frames


def add_decade_group_similarity_features(
    train_df,
    test_df,
    vectorizers,
    tfidf_matrices,
    text_column="text",
    decade_column="decade",
    n_groups=4,
    batch_size=4096,
    model_path=None,
):
    """Add cosine scores against decade-group profiles using existing TF-IDF.

    Per-decade mean vectors are aligned by term name, averaged within balanced
    chronological groups, and used to score train and test rows. Existing
    vectorizers and training matrices are reused; no vectorizer is fitted.
    """
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        raise TypeError("train_df and test_df must be pandas DataFrames.")
    if not isinstance(vectorizers, dict) or not isinstance(tfidf_matrices, dict):
        raise TypeError("vectorizers and tfidf_matrices must be dictionaries.")
    if set(vectorizers) != set(tfidf_matrices):
        raise ValueError("Vectorizer and TF-IDF matrix decades do not match.")
    if not isinstance(n_groups, int) or n_groups < 1:
        raise ValueError("n_groups must be a positive integer.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    required_columns = (text_column, decade_column)
    missing_train = [column for column in required_columns if column not in train_df]
    missing_test = [column for column in required_columns if column not in test_df]
    if missing_train or missing_test:
        raise ValueError(
            f"Missing train columns: {missing_train}; missing test columns: {missing_test}"
        )
    if train_df.empty:
        raise ValueError("train_df must contain at least one row.")
    if train_df[decade_column].isna().any():
        raise ValueError(f"Column {decade_column!r} must not contain missing values.")
    if test_df[decade_column].isna().any():
        raise ValueError(f"Column {decade_column!r} must not contain missing values.")

    numeric_decades = pd.to_numeric(train_df[decade_column], errors="raise")
    if not np.isfinite(numeric_decades.to_numpy(dtype=float)).all():
        raise ValueError(f"Column {decade_column!r} must contain finite values.")
    test_numeric_decades = pd.to_numeric(test_df[decade_column], errors="raise")
    if not np.isfinite(test_numeric_decades.to_numpy(dtype=float)).all():
        raise ValueError(f"Column {decade_column!r} must contain finite values.")
    decades = np.sort(numeric_decades.unique().astype(float))
    if len(decades) < n_groups:
        raise ValueError(
            f"At least {n_groups} distinct decades are required; found {len(decades)}."
        )

    model_decade_keys = {}
    for decade in vectorizers:
        try:
            numeric_decade = float(decade)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid decade key in TF-IDF artifacts: {decade!r}.") from error
        if not np.isfinite(numeric_decade) or numeric_decade in model_decade_keys:
            raise ValueError(f"Invalid or duplicate decade key in TF-IDF artifacts: {decade!r}.")
        model_decade_keys[numeric_decade] = decade
    if set(model_decade_keys) != set(decades):
        raise ValueError("Training decades must match the TF-IDF artifact decades.")
    unknown_test_decades = set(test_numeric_decades.astype(float)) - set(decades)
    if unknown_test_decades:
        raise ValueError(
            f"Test data contains decades missing from TF-IDF artifacts: "
            f"{sorted(unknown_test_decades)}"
        )

    decade_indices_by_group = np.array_split(np.arange(len(decades)), n_groups)
    group_decades = {}
    for decade_indices in decade_indices_by_group:
        group_values = [
            int(decades[index]) if decades[index].is_integer() else float(decades[index])
            for index in decade_indices
        ]
        first_year = group_values[0]
        end_year = group_values[-1] + 10
        first_label = f"{first_year:g}" if isinstance(first_year, float) else str(first_year)
        end_label = f"{end_year:g}" if isinstance(end_year, float) else str(end_year)
        group_decades[f"tfidf_{first_label}-{end_label}_cosine"] = group_values
    feature_columns = list(group_decades)

    union_vocabulary = {}
    local_to_union = {}
    for numeric_decade in decades:
        decade = model_decade_keys[numeric_decade]
        vector = vectorizers[decade]
        matrix = tfidf_matrices[decade]
        expected_rows = int((numeric_decades.astype(float) == numeric_decade).sum())
        if matrix.shape[0] != expected_rows:
            raise ValueError(
                f"TF-IDF matrix for decade {decade} has {matrix.shape[0]} rows; "
                f"expected {expected_rows}."
            )
        feature_names = vector.get_feature_names_out()
        if matrix.shape[1] != len(feature_names):
            raise ValueError(
                f"TF-IDF matrix and vectorizer feature counts do not match for decade {decade}."
            )
        feature_mapping = np.empty(len(feature_names), dtype=np.int64)
        for feature_position, term in enumerate(feature_names):
            union_position = union_vocabulary.get(term)
            if union_position is None:
                union_position = len(union_vocabulary)
                union_vocabulary[term] = union_position
            feature_mapping[feature_position] = union_position
        local_to_union[decade] = feature_mapping

    group_profiles = np.zeros(
        (n_groups, len(union_vocabulary)), dtype=np.float64
    )
    for group_position, group_values in enumerate(group_decades.values()):
        for numeric_decade in group_values:
            decade = model_decade_keys[float(numeric_decade)]
            mean_vector = np.asarray(tfidf_matrices[decade].mean(axis=0)).ravel()
            group_profiles[group_position, local_to_union[decade]] += (
                mean_vector / len(group_values)
            )
    profile_norms = np.linalg.norm(group_profiles, axis=1)
    nonzero_profiles = profile_norms > 0
    group_profiles[nonzero_profiles] /= profile_norms[nonzero_profiles, np.newaxis]
    group_profiles = group_profiles.astype(np.float32)

    def align_to_union(matrix, decade):
        matrix = matrix.tocsr()
        return csr_matrix(
            (
                matrix.data,
                local_to_union[decade][matrix.indices],
                matrix.indptr,
            ),
            shape=(matrix.shape[0], len(union_vocabulary)),
        )

    def score_matrix(matrix):
        return np.asarray(matrix @ group_profiles.T, dtype=np.float32)

    train_texts = train_df[text_column].fillna("").astype(str)
    test_texts = test_df[text_column].fillna("").astype(str)
    legacy_feature_columns = [
        f"tfidf_group_{group_number}_cosine"
        for group_number in range(1, n_groups + 1)
    ]
    train_features = train_df.drop(
        columns=legacy_feature_columns, errors="ignore"
    ).copy()
    test_features = test_df.drop(
        columns=legacy_feature_columns, errors="ignore"
    ).copy()
    train_scores = np.zeros((len(train_df), n_groups), dtype=np.float32)
    test_scores = np.zeros((len(test_df), n_groups), dtype=np.float32)
    train_numeric_values = numeric_decades.to_numpy(dtype=float)
    test_numeric_values = test_numeric_decades.to_numpy(dtype=float)

    for numeric_decade in decades:
        decade = model_decade_keys[numeric_decade]
        train_positions = np.flatnonzero(train_numeric_values == numeric_decade)
        test_positions = np.flatnonzero(test_numeric_values == numeric_decade)
        train_matrix = tfidf_matrices[decade]
        vector = vectorizers[decade]

        for start in range(0, len(train_positions), batch_size):
            end = min(start + batch_size, len(train_positions))
            train_scores[train_positions[start:end]] = score_matrix(
                align_to_union(train_matrix[start:end], decade)
            )

        for start in range(0, len(test_positions), batch_size):
            end = min(start + batch_size, len(test_positions))
            query_matrix = vector.transform(
                test_texts.iloc[test_positions[start:end]].tolist()
            )
            test_scores[test_positions[start:end]] = score_matrix(
                align_to_union(query_matrix, decade)
            )

    for group_position, column in enumerate(feature_columns):
        train_features[column] = train_scores[:, group_position]
        test_features[column] = test_scores[:, group_position]

    if model_path is not None:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "vectorizers": vectorizers,
                "union_vocabulary": union_vocabulary,
                "group_profiles": group_profiles,
                "group_decades": group_decades,
                "feature_columns": feature_columns,
            },
            model_path,
        )

    return train_features, test_features, group_decades


def plot_similarity_heatmap(texts_by_year, vectorizers, tfidf_matrices):
    """Plot each year-text's best cosine similarity to documents in each decade.

    The Series index can contain years (for example, ``1850``) or decade
    labels (for example, ``"1850s"``), with text as its values. If multiple
    texts share a year/decade, their scores are averaged for the heatmap.
    Returns the decade-by-input-period score table, figure, and axes.
    """
    if not isinstance(texts_by_year, pd.Series):
        raise TypeError("texts_by_year must be a pandas Series indexed by year or decade.")
    if texts_by_year.empty:
        raise ValueError("texts_by_year must contain at least one text.")
    if texts_by_year.index.isna().any():
        raise ValueError("texts_by_year must not have missing year values.")
    if texts_by_year.isna().any():
        raise ValueError("texts_by_year must not contain missing text values.")
    if not texts_by_year.map(lambda text: isinstance(text, str)).all():
        raise TypeError("Every value in texts_by_year must be a string.")

    periods = []
    for label in texts_by_year.index:
        numeric_period = pd.to_numeric(label, errors="coerce")
        if pd.notna(numeric_period):
            period = float(numeric_period)
        else:
            match = re.fullmatch(r"\s*(-?\d{3,4})s\s*", str(label))
            if not match:
                raise ValueError(
                    f"Index value {label!r} must be a year or decade label "
                    "such as '1850s'."
                )
            period = float(match.group(1))
        if not np.isfinite(period):
            raise ValueError(f"Index value {label!r} must be a finite year.")
        periods.append(period)

    records = []
    for period, text in zip(periods, texts_by_year):
        scores = score_text_by_decade(text, vectorizers, tfidf_matrices)
        scores = scores.reindex(sorted(vectorizers))
        records.append({"period": period, **scores.to_dict()})

    scores_by_period = (
        pd.DataFrame(records)
        .groupby("period", sort=True)
        .mean()
        .sort_index()
    )
    labels_by_period = {}
    for period, label in zip(periods, texts_by_year.index):
        labels_by_period.setdefault(period, str(label))
    scores_by_period.index = [
        labels_by_period[period] for period in scores_by_period.index
    ]
    heatmap = scores_by_period.T

    fig, ax = plt.subplots(
        figsize=(max(10, min(18, heatmap.shape[1] * 0.3)), 7)
    )
    image = ax.imshow(
        heatmap.to_numpy(),
        aspect="auto",
        interpolation="nearest",
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    tick_step = max(1, (heatmap.shape[1] + 11) // 12)
    tick_positions = np.arange(0, heatmap.shape[1], tick_step)
    ax.set_xticks(
        tick_positions,
        labels=[heatmap.columns[position] for position in tick_positions],
        rotation=45,
        ha="right",
    )
    ax.set_yticks(np.arange(heatmap.shape[0]), labels=heatmap.index)
    ax.set(
        title="Text similarity by input year and decade",
        xlabel="Input year/decade",
        ylabel="Decade of matching documents",
    )
    fig.colorbar(image, ax=ax, label="Maximum cosine similarity")
    fig.tight_layout()
    plt.show()
    corr = heatmap.corr()
    print("Correlation matrix:")
    print(corr)
    return heatmap, fig, ax


def plot_decade_correlation(texts_by_decade, vectorizers, tfidf_matrices):

    records = []
    for input_decade, text in texts_by_decade.items():
        input_year = _period_value(input_decade)
        scores = score_text_by_decade(text, vectorizers, tfidf_matrices)
        matched_decade = scores.idxmax()
        records.append(
            {
                "input_decade": input_year,
                "matched_decade": _period_value(matched_decade),
                "max_cosine_similarity": scores.loc[matched_decade],
            }
        )

    matches = pd.DataFrame(records).sort_values("input_decade")
    if matches["input_decade"].nunique() < 2:
        raise ValueError("At least two distinct input decades are required.")

    correlation = matches["input_decade"].corr(matches["matched_decade"])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        matches["input_decade"],
        matches["matched_decade"],
        marker="o",
        linewidth=2,
        label="Best-matching corpus decade",
    )
    min_decade = min(matches["input_decade"].min(), matches["matched_decade"].min())
    max_decade = max(matches["input_decade"].max(), matches["matched_decade"].max())
    ax.plot(
        [min_decade, max_decade],
        [min_decade, max_decade],
        linestyle="--",
        color="gray",
        label="Exact decade match",
    )
    if np.isfinite(correlation):
        trend_x = np.array([min_decade, max_decade])
        slope, intercept = np.polyfit(
            matches["input_decade"], matches["matched_decade"], 1
        )
        ax.plot(
            trend_x,
            slope * trend_x + intercept,
            color="tab:red",
            linestyle=":",
            label="Linear trend",
        )
    ax.set(
        title=f"Input vs. best-matching decade (Pearson r = {correlation:.3f})",
        xlabel="Input text decade",
        ylabel="Best-matching corpus decade",
    )
    ax.set_xlim(min_decade - 5, max_decade + 5)
    ax.set_ylim(min_decade - 5, max_decade + 5)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plt.show()

    print(f"Overall Pearson correlation: {correlation:.3f}")
    return matches, fig, ax, correlation


def _period_value(label):
    """Convert a year or decade label such as ``'1850s'`` to a number."""
    numeric_period = pd.to_numeric(label, errors="coerce")
    if pd.notna(numeric_period):
        period = float(numeric_period)
    else:
        match = re.fullmatch(r"\s*(-?\d{3,4})s\s*", str(label))
        if not match:
            raise ValueError(
                f"Index value {label!r} must be a year or decade label "
                "such as '1850s'."
            )
        period = float(match.group(1))
    if not np.isfinite(period):
        raise ValueError(f"Index value {label!r} must be a finite year.")
    return period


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


# 1. Top TF-IDF words per decade
def top_words(tfidf, n=15):
    return pd.DataFrame({dec: tfidf.loc[dec].nlargest(n).index for dec in tfidf.index})


# 2. Distinctive words: TF-IDF in this decade minus the average of the other decades.
#    Raw top TF-IDF often shows words that rank high in every decade, so this isolates
#    words that are actually specific to one.
def distinctive_words(tfidf, n=15):
    others_mean = (tfidf.sum(axis=0) - tfidf) / (len(tfidf) - 1)
    diff = tfidf - others_mean
    return diff, pd.DataFrame({dec: diff.loc[dec].nlargest(n).index for dec in diff.index})

# 3. Bar plots, one panel per decade
def plot_top(scores, n=10, ncols=3):
    decades = scores.index
    nrows = -(-len(decades) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes = axes.ravel()

    for ax, dec in zip(axes, decades):
        top = scores.loc[dec].nlargest(n).sort_values()
        ax.barh(top.index, top.values, color=PALETTE[0])
        ax.set_title(str(dec), fontsize=14)
        ax.grid(False)
        ax.grid(True, axis="x")

    for ax in axes[len(decades):]:
        ax.axis("off")


# 4. Track specific words across decades
def plot_words(tfidf, words):
    ax = tfidf[words].plot(marker="o", figsize=(9, 5))
    ax.set_xlabel("")
    ax.set_ylabel("TF-IDF", fontsize=12)
    ax.legend(title=None)

# plot_words(tfidf, ["radio", "television", "internet"])