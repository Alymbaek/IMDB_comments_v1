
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

**Next:** length-only baseline, then fine-tuning a multilingual model. <- I've done 

| Run | Split / model | Mean AUC | Per fold |
|---|---|---|---|
| 1 | Random, TF-IDF + LR | 0.7628 | 0.7667 / 0.7624 / 0.7593 |
| 1 | Grouped by movie, TF-IDF + LR | 0.7573 | 0.7536 / 0.7545 / 0.7637 |
| 2 (new sample) | Random, TF-IDF + LR | 0.7601 | 0.7574 / 0.7609 / 0.7622 |
| 2 (new sample) | Grouped by movie, TF-IDF + LR | 0.7563 | 0.7544 / 0.7585 / 0.7560 |
| 2 | Length-only (log chars), grouped | 0.6660 | 0.6646 / 0.6679 / 0.6654 |

**Reading:** random split is slightly higher in both runs (by 0.0055 and 0.0038), so a small
leakage effect through movies is possible but not conclusive; fold ranges overlap.
Run-to-run variation from the random sample is about 0.001-0.003.
Words add about +0.09 AUC over a length-only baseline (0.666).

## Day - 3:  Reviewing 

| 3 (new sample) | Random, TF-IDF + LR | 0.7610 | 0.7622 / 0.7610 / 0.7599 |
| 3 (new sample) | Grouped by movie, TF-IDF + LR | 0.7548 | 0.7509 / 0.7574 / 0.7561 |
| 3 | Length-only (log chars), grouped | 0.6678 | 0.6649 / 0.6675 / 0.6710 |

**Reading:** random split is higher in all 3 runs (gap 0.0055, 0.0038, 0.0062, mean ~0.005),
so a small but consistent leakage effect through movies is likely. Runs share the same
source data, so this is not a formal significance test.
Applying log1p to the length feature does not change AUC (raw and log1p give identical
AUC), because AUC depends only on ranking and log is monotonic.