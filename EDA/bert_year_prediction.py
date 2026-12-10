from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .year_prediction import FEATURE_COLUMNS, TARGET_COLUMN
except ImportError:
    from year_prediction import FEATURE_COLUMNS, TARGET_COLUMN


def build_bert_input_texts(frame):
    """Serialize text and available metadata into inputs for BERT."""
    _validate_frame(frame, require_target=False)
    input_texts = []
    for row in frame.loc[:, list(FEATURE_COLUMNS)].itertuples(index=False):
        features = dict(zip(FEATURE_COLUMNS, row))
        text = "" if pd.isna(features["text"]) else str(features["text"])
        metadata = [
            f"language type: {_format_value(features['language_type'])}",
            f"category: {_format_value(features['category'])}",
            f"text length: {_format_value(features['text_length'])}",
            f"abbreviation: {_format_value(features['abr'])}",
            f"dominant tense: {_format_value(features['dominant_tense'])}",
            f"dominant person: {_format_value(features['dominant_person'])}",
        ]
        input_texts.append(f"{' [SEP] '.join(metadata)} [SEP] text: {text}")
    return input_texts


class BertYearRegressor:
    """A BERT text-and-metadata regressor with predictions in calendar years."""

    def __init__(
        self,
        model,
        tokenizer,
        target_mean,
        target_std,
        max_length=256,
        device=None,
        training_losses=None,
    ):
        torch, _, _ = _transformer_dependencies()
        self.torch = torch
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        self.max_length = int(max_length)
        self.training_losses = list(training_losses or [])

    def predict(self, frame, batch_size=8):
        """Predict years for a dataframe containing the model input features."""
        _validate_positive_integer(batch_size, "batch_size")
        texts = build_bert_input_texts(frame)
        self.model.eval()
        predictions = []
        with self.torch.no_grad():
            for start in range(0, len(texts), batch_size):
                encoded = self.tokenizer(
                    texts[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {
                    name: tensor.to(self.device) for name, tensor in encoded.items()
                }
                logits = self.model(**encoded).logits.reshape(-1)
                predictions.extend(logits.cpu().numpy().tolist())
        return np.asarray(predictions) * self.target_std + self.target_mean

    def save_pretrained(self, path):
        """Save model, tokenizer, and target scaling data to a directory."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.config.year_target_mean = self.target_mean
        self.model.config.year_target_std = self.target_std
        self.model.config.year_max_length = self.max_length
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        return path


def train_bert_year_regressor(
    train_df,
    model_name="bert-base-uncased",
    max_length=256,
    epochs=1,
    batch_size=8,
    learning_rate=2e-5,
    max_train_rows=None,
    random_state=42,
    model_path=None,
    device=None,
):
    """Fine-tune a pretrained BERT model to predict numeric publication years.

    Set ``max_train_rows`` to a reproducible subset size for resource-limited
    experiments; leave it as ``None`` to use every row in the training split.
    """
    _validate_frame(train_df, require_target=True)
    _validate_positive_integer(max_length, "max_length")
    _validate_positive_integer(epochs, "epochs")
    _validate_positive_integer(batch_size, "batch_size")
    if max_train_rows is not None:
        _validate_positive_integer(max_train_rows, "max_train_rows")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if max_train_rows is not None and len(train_df) > max_train_rows:
        training_frame = train_df.sample(
            n=max_train_rows, random_state=random_state
        )
    else:
        training_frame = train_df

    years = pd.to_numeric(training_frame[TARGET_COLUMN], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(years).all():
        raise ValueError("Training years must contain only finite numeric values.")
    target_mean = float(years.mean())
    target_std = float(years.std()) or 1.0
    normalized_years = (years - target_mean) / target_std
    texts = build_bert_input_texts(training_frame)

    torch, AutoModelForSequenceClassification, AutoTokenizer = (
        _transformer_dependencies()
    )
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=1,
        problem_type="regression",
    )
    training_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(training_device)

    class TextYearDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(texts)

        def __getitem__(self, index):
            return texts[index], normalized_years[index]

    def collate_batch(batch):
        batch_texts, batch_years = zip(*batch)
        encoded = tokenizer(
            list(batch_texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return encoded, torch.tensor(batch_years, dtype=torch.float32)

    data_loader = torch.utils.data.DataLoader(
        TextYearDataset(),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    training_losses = []
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        for encoded, labels in data_loader:
            encoded = {
                name: tensor.to(training_device) for name, tensor in encoded.items()
            }
            labels = labels.to(training_device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**encoded, labels=labels).loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(labels)
        training_losses.append(total_loss / len(training_frame))

    regressor = BertYearRegressor(
        model,
        tokenizer,
        target_mean,
        target_std,
        max_length=max_length,
        device=training_device,
        training_losses=training_losses,
    )
    if model_path is not None:
        regressor.save_pretrained(model_path)
    return regressor


def evaluate_bert_year_regressor(
    model,
    test_df,
    baseline_year=None,
    max_eval_rows=None,
    batch_size=8,
    random_state=42,
):
    """Evaluate BERT predictions with MAE, RMSE, R², and an optional baseline."""
    _validate_frame(test_df, require_target=True)
    _validate_positive_integer(batch_size, "batch_size")
    if max_eval_rows is not None:
        _validate_positive_integer(max_eval_rows, "max_eval_rows")
        if len(test_df) > max_eval_rows:
            test_df = test_df.sample(n=max_eval_rows, random_state=random_state)

    actual = pd.to_numeric(test_df[TARGET_COLUMN], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(actual).all():
        raise ValueError("Test years must contain only finite numeric values.")
    predictions = model.predict(test_df, batch_size=batch_size)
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


def load_bert_year_regressor(path, device=None):
    """Load a BERT year regressor saved by ``save_pretrained``."""
    _, AutoModelForSequenceClassification, AutoTokenizer = (
        _transformer_dependencies()
    )
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    config = model.config
    required_config = ("year_target_mean", "year_target_std", "year_max_length")
    if any(not hasattr(config, name) for name in required_config):
        raise ValueError("Saved model is missing year-regression configuration.")
    return BertYearRegressor(
        model,
        tokenizer,
        config.year_target_mean,
        config.year_target_std,
        max_length=config.year_max_length,
        device=device,
    )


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


def _format_value(value):
    return "unknown" if pd.isna(value) else str(value).strip().lower()


def _validate_positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _transformer_dependencies():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "BERT year regression requires the 'torch' and 'transformers' packages."
        ) from error
    return torch, AutoModelForSequenceClassification, AutoTokenizer