from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


TARGET_COLUMN = "year"
FEATURE_COLUMNS = (
    "text",
    "language_type",
    "category",
    "text_length",
    "abr",
    "dominant_tense",
    "dominant_person",
)
CATEGORICAL_FEATURES = (
    "language_type",
    "category",
    "abr",
    "dominant_tense",
    "dominant_person",
)


def build_year_regressor(
    max_features=100_000,
    min_df=2,
    random_state=42,
    text_analyzer="word",
    ngram_range=(1, 2),
    regressor="sgd",
    alpha=1e-5,
):
    """Build a scalable TF-IDF and metadata regression pipeline for year."""
    if text_analyzer not in {"word", "char", "char_wb"}:
        raise ValueError("text_analyzer must be 'word', 'char', or 'char_wb'.")
    if regressor not in {"sgd", "ridge"}:
        raise ValueError("regressor must be 'sgd' or 'ridge'.")
    if alpha <= 0:
        raise ValueError("alpha must be positive.")

    feature_preprocessor = Pipeline(
        steps=[
            (
                "normalize",
                FunctionTransformer(_normalize_features, validate=False),
            ),
            (
                "encode",
                ColumnTransformer(
                    transformers=[
                        (
                            "text_tfidf",
                            TfidfVectorizer(
                                analyzer=text_analyzer,
                                ngram_range=ngram_range,
                                min_df=min_df,
                                max_features=max_features,
                                sublinear_tf=True,
                                dtype=np.float32,
                            ),
                            "text",
                        ),
                        (
                            "metadata",
                            Pipeline(
                                steps=[
                                    (
                                        "impute",
                                        SimpleImputer(
                                            strategy="constant",
                                            fill_value="unknown",
                                        ),
                                    ),
                                    (
                                        "one_hot",
                                        OneHotEncoder(
                                            handle_unknown="ignore",
                                            dtype=np.float32,
                                        ),
                                    ),
                                ]
                            ),
                            list(CATEGORICAL_FEATURES),
                        ),
                        (
                            "text_length",
                            Pipeline(
                                steps=[
                                    ("impute", SimpleImputer(strategy="median")),
                                    (
                                        "log1p",
                                        FunctionTransformer(
                                            np.log1p, validate=False
                                        ),
                                    ),
                                    ("scale", StandardScaler()),
                                ]
                            ),
                            ["text_length"],
                        ),
                    ],
                    sparse_threshold=1.0,
                ),
            ),
        ]
    )
    estimator = (
        SGDRegressor(
            loss="squared_error",
            penalty="l2",
            alpha=alpha,
            max_iter=1000,
            tol=1e-3,
            random_state=random_state,
            average=True,
        )
        if regressor == "sgd"
        else Ridge(alpha=alpha, solver="lsqr")
    )
    model = Pipeline(
        steps=[
            ("features", feature_preprocessor),
            ("regressor", estimator),
        ]
    )
    return TransformedTargetRegressor(
        regressor=model,
        transformer=StandardScaler(),
    )


def train_year_regressor(
    train_df,
    max_features=100_000,
    min_df=2,
    random_state=42,
    model_path=None,
    text_analyzer="word",
    ngram_range=(1, 2),
    regressor="sgd",
    alpha=1e-5,
):
    """Fit the year regressor on training data and optionally persist it."""
    _validate_frame(train_df, require_target=True)
    years = pd.to_numeric(train_df[TARGET_COLUMN], errors="coerce")
    if years.isna().any() or not np.isfinite(years.to_numpy()).all():
        raise ValueError("Training years must contain only finite numeric values.")

    model = build_year_regressor(
        max_features=max_features,
        min_df=min_df,
        random_state=random_state,
        text_analyzer=text_analyzer,
        ngram_range=ngram_range,
        regressor=regressor,
        alpha=alpha,
    )
    model.fit(train_df.loc[:, list(FEATURE_COLUMNS)], years)
    if model_path is not None:
        save_year_regressor(model, model_path)
    return model


def evaluate_year_regressor(model, test_df, baseline_year=None):
    """Evaluate year predictions with MAE, RMSE, R², and an optional baseline."""
    _validate_frame(test_df, require_target=True)
    actual = pd.to_numeric(test_df[TARGET_COLUMN], errors="coerce").to_numpy()
    if not np.isfinite(actual).all():
        raise ValueError("Test years must contain only finite numeric values.")

    predictions = model.predict(test_df.loc[:, list(FEATURE_COLUMNS)])
    metrics = {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "r2": float(r2_score(actual, predictions)),
    }
    if baseline_year is not None:
        metrics["baseline_mae"] = float(
            mean_absolute_error(actual, np.full(len(actual), baseline_year))
        )
    return metrics


def plot_year_predictions(
    actual_years,
    predicted_years,
    title="Year prediction",
    max_points=5000,
    random_state=42,
):
    """Plot actual versus predicted years and the prediction residuals."""
    import matplotlib.pyplot as plt

    actual = np.asarray(actual_years, dtype=float).reshape(-1)
    predicted = np.asarray(predicted_years, dtype=float).reshape(-1)
    if actual.size == 0 or actual.size != predicted.size:
        raise ValueError(
            "Actual and predicted years must have the same non-zero length."
        )
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted years must contain only finite values.")
    if not isinstance(max_points, int) or max_points < 1:
        raise ValueError("max_points must be a positive integer.")

    if actual.size > max_points:
        rng = np.random.default_rng(random_state)
        sample_indices = rng.choice(actual.size, size=max_points, replace=False)
        plotted_actual = actual[sample_indices]
        plotted_predicted = predicted[sample_indices]
    else:
        plotted_actual = actual
        plotted_predicted = predicted

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(plotted_actual, plotted_predicted, alpha=0.35, s=12)
    plot_min = min(plotted_actual.min(), plotted_predicted.min())
    plot_max = max(plotted_actual.max(), plotted_predicted.max())
    axes[0].plot([plot_min, plot_max], [plot_min, plot_max], "r--", linewidth=1)
    axes[0].set_title("Actual vs. predicted year")
    axes[0].set_xlabel("Actual year")
    axes[0].set_ylabel("Predicted year")

    residuals = plotted_predicted - plotted_actual
    axes[1].hist(residuals, bins=40, edgecolor="black", alpha=0.75)
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_title("Prediction residuals")
    axes[1].set_xlabel("Predicted year − actual year")
    axes[1].set_ylabel("Number of texts")
    figure.suptitle(title)
    figure.tight_layout()
    return figure, axes


def save_year_regressor(model, path):
    """Persist a fitted regression pipeline and return its destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_year_regressor(path):
    """Load a model previously saved by save_year_regressor."""
    return joblib.load(path)


def _validate_frame(frame, require_target):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")
    required_columns = list(FEATURE_COLUMNS)
    if require_target:
        required_columns.append(TARGET_COLUMN)
    missing_columns = [column for column in required_columns if column not in frame]
    if missing_columns:
        raise ValueError(f"DataFrame is missing required columns: {missing_columns}")
    if frame.empty:
        raise ValueError("Input DataFrame must contain at least one row.")


def _normalize_features(frame):
    _validate_frame(frame, require_target=False)
    normalized = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    normalized["text"] = normalized["text"].fillna("").astype(str)
    for column in CATEGORICAL_FEATURES:
        normalized[column] = normalized[column].map(
            lambda value: (
                "unknown" if pd.isna(value) else str(value).strip().lower()
            )
        )
    return normalized