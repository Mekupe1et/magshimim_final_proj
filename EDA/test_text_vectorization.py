import unittest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from EDA.text_vectorization import score_texts_by_decade


class ScoreTextsByDecadeTests(unittest.TestCase):
    def setUp(self):
        self.vectorizers = {}
        self.matrices = {}
        for decade, training_texts in {
            1900: ["apple", "banana"],
            2000: ["car", "road"],
        }.items():
            vectorizer = TfidfVectorizer()
            self.vectorizers[decade] = vectorizer
            self.matrices[decade] = vectorizer.fit_transform(training_texts)

    def test_scores_all_texts_and_preserves_input_index(self):
        texts = pd.Series(["apple", "road"], index=[12, 34])

        scores = score_texts_by_decade(
            texts, self.vectorizers, self.matrices, batch_size=1
        )

        self.assertEqual(set(scores), {"mean_cosine", "centroid_cosine"})
        for method_scores in scores.values():
            self.assertEqual(list(method_scores.index), [12, 34])
            self.assertEqual(list(method_scores.columns), [1900, 2000])
        self.assertGreater(scores["mean_cosine"].loc[12, 1900], 0)
        self.assertEqual(scores["mean_cosine"].loc[12, 2000], 0)
        self.assertEqual(scores["mean_cosine"].loc[34, 1900], 0)
        self.assertGreater(scores["mean_cosine"].loc[34, 2000], 0)

    def test_mean_and_centroid_cosine_scores_are_distinct(self):
        scores = score_texts_by_decade(
            ["apple"], self.vectorizers, self.matrices
        )

        self.assertAlmostEqual(scores["mean_cosine"].iloc[0, 0], 0.5)
        self.assertAlmostEqual(
            scores["centroid_cosine"].iloc[0, 0], 2 ** -0.5
        )

    def test_batch_size_does_not_change_scores(self):
        texts = ["apple", "road", "banana"]

        small_batches = score_texts_by_decade(
            texts, self.vectorizers, self.matrices, batch_size=1
        )
        one_batch = score_texts_by_decade(
            texts, self.vectorizers, self.matrices, batch_size=10
        )

        for method in small_batches:
            pd.testing.assert_frame_equal(small_batches[method], one_batch[method])

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            score_texts_by_decade([], self.vectorizers, self.matrices)
        with self.assertRaises(ValueError):
            score_texts_by_decade([None], self.vectorizers, self.matrices)
        with self.assertRaises(TypeError):
            score_texts_by_decade([1], self.vectorizers, self.matrices)
        with self.assertRaises(ValueError):
            score_texts_by_decade(
                ["apple"], self.vectorizers, self.matrices, batch_size=0
            )
        with self.assertRaises(ValueError):
            score_texts_by_decade(["apple"], self.vectorizers, {})


if __name__ == "__main__":
    unittest.main()