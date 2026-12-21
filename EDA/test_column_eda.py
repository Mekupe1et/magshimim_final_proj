import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image
import pandas as pd

from EDA.column_eda import generate_column_eda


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
        dataframe = pd.DataFrame({"kind": ["book", "web", "book", None]})
        with tempfile.TemporaryDirectory() as output_dir:
            results = generate_column_eda(dataframe, "kind", output_dir=output_dir)

            distribution = pd.read_csv(results["distribution_csv"])
            self.assertEqual(distribution.to_dict("records"), [{"value": "book", "count": 2}, {"value": "web", "count": 1}])
            self.assertTrue(Path(results["distribution_image"]).is_file())

    def test_rejects_missing_columns_and_invalid_bins(self):
        dataframe = pd.DataFrame({"length": [1, 2]})
        with self.assertRaises(KeyError):
            generate_column_eda(dataframe, "missing")
        with self.assertRaises(ValueError):
            generate_column_eda(dataframe, "length", bins=0)


if __name__ == "__main__":
    unittest.main()