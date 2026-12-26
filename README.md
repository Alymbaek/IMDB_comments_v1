
## Day - 1: Exploratory Data Analysis (EDA)
- 573,913 reviews, 1,572 movies, 26.3% spoilers (class imbalance)
- Spoilers are 44% longer (1,888 vs. 1,308 characters); need a length-only baseline
- Text duplicates exist, and some have conflicting labels
- Spoiler share varies strongly by movie (up to 65%) and moderately by genre (18–33%), so I plan to split by movie_id (effect of this on the metric is tested in Experiment 1 below)

- 78 texts have conflicting labels (200 rows, ~0.035%); e.g. one identical review
  posted by 16 different users, labeled spoiler by 3 and not spoiler by 13.
- Labels come from review authors, so some noise is unavoidable.
- Cleaned table `reviews_clean`: 573,307 rows (606 removed: 200 rows with conflicting labels + 406 exact duplicate copies). Spoiler share is still 26.3%.

## Day - 2: random split vs split grouped by movie

**Setup:** 100k random reviews, TF-IDF (unigrams, 50k features) + logistic regression
(class_weight="balanced"), 3-fold CV, metric: ROC-AUC. The vectorizer is fitted inside
the pipeline, so only on the training part of each fold.

| Split | Mean AUC | Per fold |
|---|---|---|
| Random (stratified) | 0.7628 | 0.7667 / 0.7624 / 0.7593 |
| Grouped by movie_id | 0.7573 | 0.7536 / 0.7545 / 0.7637 |

**Result:** the difference (0.0055) is within fold-to-fold noise (spread across folds
is about 0.007-0.010). I expected a clear leakage effect through movies, but it is not
visible here. Possible reasons (not tested): only ~64 reviews per movie in the sample,
and a simple bag-of-words model.

**Decision:** keep the grouped split as the default (it costs nothing), and re-check the
effect with a transformer model.

**Limitations:** experiment used `reviews`, not `reviews_clean`; one random seed;
only 3 folds.

**Next:** length-only baseline, then fine-tuning a multilingual model.