import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image
import pandas as pd

from EDA.column_eda import (
    DEFAULT_COLUMNS_TO_ANALYZE,
    TFIDF_COLUMNS,
    generate_column_eda,
    generate_columns_eda,
)


class GenerateColumnEdaTests(unittest.TestCase):
    def test_numeric_column_creates_summary_and_distribution_outputs(self):
        dataframe = pd.DataFrame({"first": [0, 1, 2], "length": [2, 2, None]})
        with tempfile.TemporaryDirectory() as output_dir:
            results = generate_column_eda(
                dataframe,
                "length",
                description="Example length",
                scale="Ordinal",
                output_dir=output_dir,
                bins=2,
            )

            self.assertEqual(results["summary"].loc[2, "Value"], 1)
            self.assertEqual(results["summary"].loc[5, "Value"], "2 values; 1 unique")
            self.assertEqual(results["summary"].loc[7, "Value"], "2.0")
            for key in (
                "summary_image",
                "distribution_image",
                "summary_csv",
                "distribution_csv",
            ):
                self.assertTrue(Path(results[key]).is_file())
            for key in ("summary_image", "distribution_image"):
                image = matplotlib.image.imread(results[key])
                self.assertEqual(image.shape[-1], 4)
                self.assertEqual(float(image[0, 0, 3]), 0.0)
                self.assertGreater(float(image[:, :, 3].max()), 0.0)

            distribution = pd.read_csv(results["distribution_csv"])
            self.assertEqual(list(distribution.columns), ["bin_start", "bin_end", "count"])
            self.assertEqual(int(distribution["count"].sum()), 2)

    def test_categorical_column_creates_frequency_distribution(self):
        dataframe = pd.DataFrame(
            {"category": ["book", "YouTube comment", " youtube comment ", None]}
        )
        with tempfile.TemporaryDirectory() as output_dir:
            results = generate_column_eda(dataframe, "category", output_dir=output_dir)

            distribution = pd.read_csv(results["distribution_csv"])
            self.assertEqual(
                distribution.to_dict("records"),
                [{"value": "youtube", "count": 2}, {"value": "book", "count": 1}],
            )
            self.assertEqual(results["summary"].loc[7, "Value"], "youtube")
            self.assertEqual(dataframe.loc[1, "category"], "YouTube comment")
            self.assertTrue(Path(results["distribution_image"]).is_file())

    def test_decade_column_creates_a_sorted_count_distribution(self):
        dataframe = pd.DataFrame({"decade": [1910, 1900, 1900, 1920, None]})
        with tempfile.TemporaryDirectory() as output_dir:
            results = generate_column_eda(dataframe, "decade", output_dir=output_dir)

            distribution = pd.read_csv(results["distribution_csv"])
            self.assertEqual(
                distribution.to_dict("records"),
                [
                    {"value": 1900.0, "count": 2},
                    {"value": 1910.0, "count": 1},
                    {"value": 1920.0, "count": 1},
                ],
            )
            self.assertTrue(Path(results["distribution_image"]).is_file())

    def test_default_column_analysis_includes_all_tfidf_columns(self):
        dataframe = pd.DataFrame(
            {
                "category": ["book", "youtube", "reddit"],
                "decade": [1900, 1910, 1920],
                "tfidf_1860-1910_cosine": [0.1, 0.2, 0.3],
                "tfidf_1910-1950_cosine": [0.1, 0.2, 0.3],
                "tfidf_1950-1990_cosine": [0.1, 0.2, 0.3],
                "tfidf_1990-2030_cosine": [0.1, 0.2, 0.3],
            }
        )
        with tempfile.TemporaryDirectory() as output_dir:
            results = generate_columns_eda(dataframe, output_dir=output_dir)

            self.assertEqual(tuple(results), DEFAULT_COLUMNS_TO_ANALYZE)
            for column in TFIDF_COLUMNS:
                self.assertTrue(Path(results[column]["distribution_image"]).is_file())

    def test_rejects_missing_columns_and_invalid_bins(self):
        dataframe = pd.DataFrame({"length": [1, 2]})
        with self.assertRaises(KeyError):
            generate_column_eda(dataframe, "missing")
        with self.assertRaises(ValueError):
            generate_column_eda(dataframe, "length", bins=0)


if __name__ == "__main__":
    unittest.main()