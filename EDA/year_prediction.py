import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


def train_year_predictor(
    df,
    text_col="text",
    target_col="year",
    test_size=0.2,
    random_state=42,
    ngram_range=(1, 2),
    min_df=2,
    max_features=100_000,
    plot=True,
):
    """Train and evaluate a text-to-year regression model.

    Returns the fitted model, fitted TF-IDF vectorizer, metrics, and test
    predictions. TF-IDF is fitted only on training text to avoid data leakage.
    Set ``plot=False`` to skip the default prediction diagnostic plots.
    """
    started = time.perf_counter()
    print(f"[1/5] Preparing text and '{target_col}' labels...")

    missing_columns = [col for col in (text_col, target_col) if col not in df]
    if missing_columns:
        raise ValueError(f"DataFrame is missing required columns: {missing_columns}")

    years = pd.to_numeric(df[target_col], errors="coerce")
    valid_mask = years.notna() & np.isfinite(years)
    positions = np.flatnonzero(valid_mask.to_numpy())
    texts = df[text_col].fillna("").astype(str).to_numpy()[positions]
    labels = years.to_numpy()[positions]

    if len(positions) < 3:
        raise ValueError("At least 3 rows with valid numeric target values are required.")

    print(f"      Using {len(positions):,} valid rows.")
    print("[2/5] Splitting training and test data...")
    train_text, test_text, y_train, y_test, train_positions, test_positions = (
        train_test_split(
            texts,
            labels,
            positions,
            test_size=test_size,
            random_state=random_state,
        )
    )
    print(f"      Train: {len(train_text):,}; test: {len(test_text):,}.")

    print("[3/5] Fitting TF-IDF on training text and transforming test text...")
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
    )
    x_train = vectorizer.fit_transform(train_text)
    x_test = vectorizer.transform(test_text)
    print(
        f"      Features: {x_train.shape[1]:,}; "
        f"TF-IDF complete in {time.perf_counter() - started:.1f}s."
    )

    print("[4/5] Training Ridge regression...")
    model = Ridge(solver="lsqr")
    model.fit(x_train, y_train)

    print("[5/5] Evaluating predictions...")
    predictions = model.predict(x_test)
    metrics = {
        "mae_years": mean_absolute_error(y_test, predictions),
        "baseline_mae_years": mean_absolute_error(
            y_test, np.full(len(y_test), np.median(y_train))
        ),
        "train_rows": len(train_text),
        "test_rows": len(test_text),
        "features": x_train.shape[1],
    }
    test_predictions = pd.DataFrame(
        {
            "actual_year": y_test,
            "predicted_year": predictions,
        },
        index=df.index.take(test_positions),
    )

    print(
        f"      Model MAE: {metrics['mae_years']:.2f} years; "
        f"median-baseline MAE: {metrics['baseline_mae_years']:.2f} years."
    )
    if plot:
        plot_year_predictions(test_predictions)

    print(f"Year prediction complete in {time.perf_counter() - started:.1f}s.")
    return model, vectorizer, metrics, test_predictions


def plot_year_predictions(test_predictions):
    """Plot actual versus predicted years and the prediction residuals."""
    actual = test_predictions["actual_year"]
    predicted = test_predictions["predicted_year"]
    residuals = actual - predicted

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(actual, predicted, alpha=0.6)
    year_min = min(actual.min(), predicted.min())
    year_max = max(actual.max(), predicted.max())
    axes[0].plot([year_min, year_max], [year_min, year_max], "r--", label="Ideal")
    axes[0].set(
        title="Actual vs. predicted year",
        xlabel="Actual year",
        ylabel="Predicted year",
    )
    axes[0].legend()

    axes[1].hist(residuals, bins="auto", edgecolor="black")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set(
        title="Prediction error distribution",
        xlabel="Residual (actual - predicted), years",
        ylabel="Number of rows",
    )

    fig.tight_layout()
    plt.show()
    return fig, axes


# df = pd.read_parquet("../data/working_dbs/work_db.parquet")
#
# train_year_predictor(
#     df,
#     text_col="text",
#     target_col="year",
#     test_size=0.2,
#     random_state=42,
# )
