import unittest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from EDA.text_vectorization import (
    add_decade_group_similarity_features,
    score_texts_by_decade,
)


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


class DecadeGroupSimilarityFeatureTests(unittest.TestCase):
    def setUp(self):
        group_texts = {
            1900: "apple orchard fruit",
            1910: "apple orchard harvest",
            1920: "river water stream",
            1930: "river water current",
            1940: "engine road car",
            1950: "engine road truck",
            1960: "computer data network",
            1970: "computer data software",
        }
        self.train_df = pd.DataFrame(
            [
                {"decade": decade, "text": text}
                for decade, text in group_texts.items()
                for _ in range(2)
            ],
            index=range(100, 116),
        )
        self.test_df = pd.DataFrame(
            {
                "decade": [1900, 1970],
                "text": ["apple orchard fruit", "computer data network"],
            },
            index=[201, 202],
        )
        self.vectorizers = {}
        self.matrices = {}
        for decade, text in group_texts.items():
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            self.vectorizers[decade] = vectorizer
            self.matrices[decade] = vectorizer.fit_transform([text, text])

    def test_builds_four_balanced_consecutive_groups_and_scores_rows(self):
        train_features, test_features, group_decades = (
            add_decade_group_similarity_features(
                self.train_df,
                self.test_df,
                self.vectorizers,
                self.matrices,
                batch_size=3,
            )
        )

        expected_columns = [
            "tfidf_1900-1920_cosine",
            "tfidf_1920-1940_cosine",
            "tfidf_1940-1960_cosine",
            "tfidf_1960-1980_cosine",
        ]
        self.assertEqual(list(group_decades), expected_columns)
        self.assertEqual(
            list(group_decades.values()),
            [[1900, 1910], [1920, 1930], [1940, 1950], [1960, 1970]],
        )
        self.assertEqual(list(train_features.index), list(self.train_df.index))
        self.assertEqual(list(test_features.index), list(self.test_df.index))
        self.assertTrue(set(expected_columns).issubset(train_features.columns))
        self.assertTrue(set(expected_columns).issubset(test_features.columns))
        self.assertGreater(
            test_features.loc[201, "tfidf_1900-1920_cosine"],
            test_features.loc[201, "tfidf_1960-1980_cosine"],
        )
        self.assertGreater(
            test_features.loc[202, "tfidf_1960-1980_cosine"],
            test_features.loc[202, "tfidf_1900-1920_cosine"],
        )
        scores = test_features[expected_columns].to_numpy()
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())

    def test_replaces_legacy_generic_feature_columns(self):
        legacy_train = self.train_df.assign(tfidf_group_1_cosine=0.1)
        legacy_test = self.test_df.assign(tfidf_group_1_cosine=0.1)

        train_features, test_features, _ = add_decade_group_similarity_features(
            legacy_train,
            legacy_test,
            self.vectorizers,
            self.matrices,
            batch_size=3,
        )

        self.assertNotIn("tfidf_group_1_cosine", train_features.columns)
        self.assertNotIn("tfidf_group_1_cosine", test_features.columns)
        self.assertIn("tfidf_1900-1920_cosine", train_features.columns)
        self.assertIn("tfidf_1900-1920_cosine", test_features.columns)

    def test_requires_at_least_one_decade_per_group(self):
        with self.assertRaises(ValueError):
            add_decade_group_similarity_features(
                self.train_df[self.train_df["decade"].isin([1900, 1910])],
                self.test_df,
                {
                    decade: self.vectorizers[decade]
                    for decade in [1900, 1910]
                },
                {
                    decade: self.matrices[decade]
                    for decade in [1900, 1910]
                },
            )


if __name__ == "__main__":
    unittest.main()