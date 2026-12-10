import unittest
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from EDA import bert_year_prediction
from EDA.bert_year_prediction import build_bert_input_texts
from EDA.year_prediction import (
    FEATURE_COLUMNS,
    build_year_regressor,
    evaluate_year_regressor,
    plot_year_predictions,
    train_year_regressor,
)


def make_frame(years, texts):
    return pd.DataFrame(
        {
            "year": years,
            "decade": [year // 10 * 10 for year in years],
            "text": texts,
            "language_type": ["Written", "written"] * (len(years) // 2)
            + (["Spoken"] if len(years) % 2 else []),
            "category": [None, "book"] * (len(years) // 2)
            + (["article"] if len(years) % 2 else []),
            "text_length": [len(text) for text in texts],
            "abr": [False, True] * (len(years) // 2)
            + ([False] if len(years) % 2 else []),
            "dominant_tense": ["Past", "Present"] * (len(years) // 2)
            + (["Unknown"] if len(years) % 2 else []),
            "dominant_person": ["First", "Third"] * (len(years) // 2)
            + (["Unknown"] if len(years) % 2 else []),
        }
    )


class YearPredictionTests(unittest.TestCase):
    def setUp(self):
        self.train_df = make_frame(
            [1900, 1901, 1902, 1910, 1911, 1912, 2000, 2001],
            [
                "old book history",
                "old book past",
                "old story history",
                "modern web technology",
                "modern web current",
                "modern article technology",
                "digital internet system",
                "digital internet modern",
            ],
        )
        self.test_df = make_frame(
            [1903, 2002],
            ["old book story", "digital web internet"],
        )

    def test_features_use_text_and_metadata_but_not_derived_decade(self):
        self.assertEqual(
            set(FEATURE_COLUMNS),
            {
                "text",
                "language_type",
                "category",
                "text_length",
                "abr",
                "dominant_tense",
                "dominant_person",
            },
        )
        self.assertNotIn("decade", FEATURE_COLUMNS)

    def test_model_fits_and_reports_regression_metrics(self):
        model = train_year_regressor(
            self.train_df,
            max_features=100,
            min_df=1,
        )

        metrics = evaluate_year_regressor(
            model,
            self.test_df,
            baseline_year=self.train_df["year"].median(),
        )

        self.assertEqual(
            set(metrics), {"mae", "rmse", "r2", "baseline_mae"}
        )
        self.assertTrue(all(pd.notna(value) for value in metrics.values()))
        predictions = model.predict(self.test_df.loc[:, list(FEATURE_COLUMNS)])
        self.assertEqual(len(predictions), len(self.test_df))

    def test_training_requires_target_and_all_features(self):
        with self.assertRaises(ValueError):
            train_year_regressor(self.train_df.drop(columns="year"))
        with self.assertRaises(ValueError):
            train_year_regressor(self.train_df.drop(columns="text"))

    def test_year_regressor_supports_character_tfidf_and_ridge(self):
        model = train_year_regressor(
            self.train_df,
            max_features=100,
            min_df=1,
            text_analyzer="char_wb",
            ngram_range=(3, 5),
            regressor="ridge",
            alpha=1.0,
        )

        metrics = evaluate_year_regressor(model, self.test_df)

        self.assertEqual(set(metrics), {"mae", "rmse", "r2"})
        self.assertTrue(all(pd.notna(value) for value in metrics.values()))

    def test_year_regressor_rejects_unknown_estimator(self):
        with self.assertRaises(ValueError):
            build_year_regressor(regressor="unknown")

    def test_bert_input_contains_text_and_metadata_without_target_fields(self):
        bert_text = build_bert_input_texts(self.train_df.iloc[:1])[0]

        self.assertIn("language type: written", bert_text)
        self.assertIn("category: unknown", bert_text)
        self.assertIn("dominant tense: past", bert_text)
        self.assertIn("text: old book history", bert_text)
        self.assertNotIn("decade:", bert_text)
        self.assertNotIn("year:", bert_text)

    def test_prediction_plot_has_actual_and_residual_panels(self):
        figure, axes = plot_year_predictions(
            [1900, 1910, 1920], [1902, 1905, 1924]
        )

        self.assertEqual(len(axes), 2)
        plt.close(figure)

    def test_prediction_plot_rejects_mismatched_values(self):
        with self.assertRaises(ValueError):
            plot_year_predictions([1900], [1900, 1910])

    def test_bert_training_and_prediction_with_tiny_stub_model(self):
        import torch

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, model_name):
                return cls()

            def __call__(self, texts, **kwargs):
                token_counts = [len(text.split()) for text in texts]
                return {
                    "input_ids": torch.tensor(token_counts, dtype=torch.long).reshape(
                        -1, 1
                    )
                }

        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.0))
                self.config = SimpleNamespace()

            def forward(self, input_ids, labels=None):
                logits = self.weight.expand(input_ids.shape[0], 1)
                loss = (
                    None
                    if labels is None
                    else torch.nn.functional.mse_loss(logits.reshape(-1), labels)
                )
                return SimpleNamespace(logits=logits, loss=loss)

        class FakeAutoModel:
            @classmethod
            def from_pretrained(cls, model_name, **kwargs):
                return FakeModel()

        dependencies = (torch, FakeAutoModel, FakeTokenizer)
        with patch.object(
            bert_year_prediction,
            "_transformer_dependencies",
            return_value=dependencies,
        ):
            model = bert_year_prediction.train_bert_year_regressor(
                self.train_df,
                max_length=32,
                epochs=1,
                batch_size=4,
                max_train_rows=4,
                device="cpu",
            )
            predictions = model.predict(self.test_df, batch_size=1)
            metrics = bert_year_prediction.evaluate_bert_year_regressor(
                model, self.test_df, batch_size=1
            )

        self.assertEqual(predictions.shape, (len(self.test_df),))
        self.assertEqual(len(model.training_losses), 1)
        self.assertTrue(all(pd.notna(value) for value in metrics.values()))


if __name__ == "__main__":
    unittest.main()