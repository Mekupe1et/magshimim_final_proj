# EDA Graph Review and Relationship Findings

## Scope and dataset

This review covers the existing visual analyses in `EDA.ipynb` and `Graphing.ipynb`, plus ten new relationship plots generated from the saved main dataframe. The dataframe contains 1,357,703 rows and 21 columns; decade buckets contain about 80,000 rows each (77,703 in the 1950s bucket). The new plots were saved under `EDA output/` using `styleizer.py`.

The EDA notebook was not rerun from its raw-data/cleaning cells: this analysis uses the existing dataframe and saved notebook outputs. Accordingly, figures that use the full dataframe are descriptive, not independent test-set results.

## Main conclusions

1. **Source composition is the strongest explanation for many apparent style differences.** There are 445,509 book rows, 4,701 Reddit rows, 1,739 tweet rows, 4,172 YouTube-comment rows, and 901,582 rows without a recognized origin label. Only about 33.6% of rows have a named origin, and the labeled share changes sharply by decade: about 0.2% in the 1860s, 100% in the 1900s, 15% in the 1950s, 1.9% in the 2000s, and 6.9% in the 2020s. Trends across time therefore also reflect which sources were collected in each period.
2. **Year counts are uneven within otherwise balanced decade buckets.** Most decade buckets have 80,000 rows, but annual counts peak at 26,526 in 1930, 25,490 in 1985, and 22,115 in 2022. The dataset is therefore close to balanced by decade, not by individual year; row counts should not be read as historical publication prevalence.
3. **The text unit is not consistent.** Median `text_length` is 518,204 characters for books, 76 for Reddit posts, 69 for tweets, and 49 for YouTube comments. The spoken/written comparison is also imbalanced: there are 9,113 spoken rows and 1,348,590 written rows, and every spoken row has an unlabeled origin. Every recognized origin is in the written group. Raw text length and format effects should not be interpreted independently of source and document type.
4. **Source-specific language patterns are large.** The abbreviation feature is positive for 3.7% of books, 39.1% of Reddit rows, 42.3% of tweets, and 16.2% of YouTube comments. Among texts with known tense labels, books are 63.6% past tense, while tweets are 80.2% present tense and YouTube comments 74.5% present tense. Known-person labels are 67.7% third person for books and 69.9% first person for tweets. These are associations with corpus/source, not evidence that language changed over time.
5. **There is a modest chronological signal in style features, but not a clean one.** Spearman correlations are `-0.43` between year and text length, `0.34` between year and average word length, and `-0.06` between year and average sentence length. The 20-year median text length drops from hundreds of thousands of characters in the 1860–1920 buckets to roughly 41–47 thousand in the 1940–1980 buckets, then varies again. Given the source mix and text-unit differences, the text-length trend is particularly likely to be compositional.
6. **The four decade-group TF-IDF features reflect broad periods better than precise years.** The existing dashboard reports 54.6% top-period accuracy versus a 29.5% majority baseline, 53.7% balanced accuracy, and Spearman correlation 0.640 for a score-weighted midpoint estimate; its year MAE is 35.1 years. However, these numbers were computed over the full dataframe, including training rows, so they are descriptive and likely optimistic rather than held-out performance. The four similarity scores are also strongly correlated with one another (up to about 0.92), and are not calibrated probabilities.
7. **Per-decade cosine matching is much weaker.** The saved test-evaluation output reports 15.6% exact-decade accuracy and a mean absolute error of 33.4 years (numeric decade-start labels) for `mean_cosine`; `centroid_cosine` reports 14.5% accuracy and 33.0 years MAE. These methods provide a noisy ranking, not a reliable exact-date predictor.
8. **The TF-IDF top-word plots mix language with document genre and formatting.** Words such as “one”, “said”, “would”, and “time” recur across many decades. Later-decade lists include domain/format terms such as “invention”, “claim”, “device”, “URL”, “cell”, “data”, and “study”. That pattern is consistent with different document collections (including technical/legal material and web text), not solely historical language change.

## New relationship plots

All ten plots are in `EDA output/` and are linked below.

| Plot | What it shows |
|---|---|
| [Numeric Spearman relationships](EDA%20output/relationship_numeric_spearman.png) | Confirms the weak year–sentence-length relationship and moderate year associations with text length, average word length, and TF-IDF period scores. The four TF-IDF features correlate strongly with one another. |
| [Text length by format](EDA%20output/relationship_text_length_by_format.png) | Median stored length is 2,256 characters for spoken versus 153,190 for written text (about 68×). This comparison is confounded because all spoken rows are unlabeled-origin rows. |
| [Word length vs. sentence length](EDA%20output/relationship_word_vs_sentence_length.png) | The two averages have only a very weak monotonic association (Spearman about 0.05); long texts do not simply have longer average words or sentences. The dense point cloud and extreme lengths warrant robust scales/sampling. |
| [Abbreviation by origin and format](EDA%20output/relationship_abbreviation_by_origin_and_format.png) | Makes the strong source contrast visible, including the larger abbreviation rates in Reddit and tweets. The named platform groups are much smaller than the book and unlabeled groups. |
| [Person mix by origin](EDA%20output/relationship_person_mix_by_origin.png) | Books are predominantly third person, while tweets are predominantly first person. The pattern is more naturally explained by genre than by chronology. |
| [Tense mix by origin](EDA%20output/relationship_tense_mix_by_origin.png) | Books skew past tense; social-media comments and tweets skew present tense. Only rows with known labels contribute, and label coverage differs by source. |
| [Text length by decade and origin](EDA%20output/relationship_text_length_by_decade_and_origin.png) | Shows that length trajectories vary by source and that book/unlabeled rows dominate the overall history. Sparse source-by-decade cells should not be read as stable estimates. |
| [TF-IDF profile scores by origin](EDA%20output/relationship_tfidf_profile_by_origin.png) | Books score highest against the 1910–1950 profile (mean 0.036); Reddit is highest against 1990–2030 (0.042), and tweets against that latest profile too (0.039). Similarities are descriptive and not comparable probabilities. |
| [Dialect confidence by text length](EDA%20output/relationship_dialect_confidence_by_text_length.png) | Relates the classifier's confidence to text length. This is a model diagnostic only: confidence is not validated dialect truth, and text length/source can influence classification. |
| [Coarse year-estimate error by origin](EDA%20output/relationship_coarse_year_error_by_origin.png) | The four-profile midpoint estimate has mean absolute error of about 24 years for books, 40 for unlabeled-origin rows, and 56–69 for social-media sources. It underestimates the social-media examples by about 56–69 years on average. |

The existing spoken/written punctuation plots add a similar source caveat: spoken rows have more question marks per 100 words on average (0.484 vs. 0.187), while the written group has more exclamation marks (0.146 vs. 0.002). Since the spoken group is entirely unlabeled-origin, these differences cannot be attributed to speaking versus writing alone.

## Existing model and dating results

The current saved regression outputs are encouraging but need a clean rerun before they are treated as final:

| Saved result | Reported metrics | Interpretation/caveat |
|---|---|---|
| TF-IDF + metadata, held-out test | MAE 21.53 years; RMSE 27.86; R² 0.677; baseline MAE 42.75 | The model cell also reports 15,088 exact-text overlaps between train and test. A later split output reports zero fit/validation overlap, so the saved cells/artifacts are inconsistent; verify and regenerate the splits before relying on this test score. |
| TF-IDF word Ridge, validation | MAE 27.68 years; RMSE 35.51; R² 0.474; baseline MAE 42.70 | Best of the saved TF-IDF validation configurations. |
| BERT + metadata, small validation benchmark | MAE 16.84 years; RMSE 24.06; R² 0.758 | The BERT benchmark used 5,000 training and 1,000 validation rows; it is not an apples-to-apples comparison with the full-data TF-IDF validation run and is not a full held-out test result. |

Treat the BERT result as a promising experiment, not evidence that it is definitively better. The dialect-classification plots likewise show model predictions, not independently verified dialect labels.

## Problems and recommended fixes

1. **Source and decade confounding:** recover/retain provenance for every row, report source coverage beside every temporal plot, and compare within-source trends (or use source-stratified/grouped evaluation). Do not fill missing source labels with a guessed source.
2. **Inconsistent text unit and extreme lengths:** distinguish whole books from excerpts/comments, compute document-normalized features (for example, rates per 100 words), and use log scales or robust summaries. Consider separate models for books and short-form text rather than treating a whole book and a tweet as equivalent rows.
3. **Missing and source-dependent annotations:** report label coverage with each grammar plot, preserve an explicit unknown category, and validate a stratified human-labeled sample before making linguistic or dialect claims. Do not equate classifier confidence with correctness.
4. **Split and metric inconsistency:** regenerate the saved splits from one deterministic, documented pipeline; group exact/near-duplicate texts and source/document IDs together; assert zero overlap; then recompute every baseline and model on the same held-out rows. Keep validation for tuning and use test only once for final metrics.
5. **Coarse, uncalibrated TF-IDF dating:** keep the four group scores as descriptive features, not probabilities. For year prediction, compare them against a calibrated supervised regressor on a clean holdout and report MAE by decade and source; the current coarse estimator's 56–69-year errors on social sources show that group midpoints are insufficient for exact dating.
6. **Lexical artifacts and collection changes:** inspect source-specific top terms, remove boilerplate/URLs where appropriate, and repeat temporal analysis after controlling for source. A temporal word shift is not evidence of language evolution if the underlying document genres changed.

## Bottom line

The dataset contains useful temporal signal, and the decade-group scores can separate broad periods better than a majority guess. But source labels, text lengths, annotation coverage, and the unresolved train/test overlap currently limit causal interpretation and confidence in model metrics. The next highest-value step is to rebuild and audit the splits, then repeat the key plots and model comparison within source groups on the same clean holdout.