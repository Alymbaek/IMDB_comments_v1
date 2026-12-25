
## Day - 1: Exploratory Data Analysis (EDA)
- 573,913 reviews, 1,572 movies, 26.3% spoilers (class imbalance)
- Spoilers are 44% longer (1,888 vs. 1,308 characters); need a length-only baseline
- Text duplicates exist, and some have conflicting labels
- Spoiler share varies strongly by movie (up to 65%) and moderately by genre (18–33%), so we split by movie_id

- 78 texts have conflicting labels (200 rows, ~0.035%); e.g. one identical review
  posted by 16 different users, labeled spoiler by 3 and not spoiler by 13.
- Labels come from review authors, so some noise is unavoidable.
- Cleaned table `reviews_clean`: conflicting texts removed, exact copies collapsed.
