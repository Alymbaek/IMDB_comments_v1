import pandas as pd
from sqlalchemy import create_engine
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_score

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


engine = create_engine("postgresql+psycopg2://ml:ml_pass@localhost:5432/mlproject")
df = pd.read_sql("""
    SELECT movie_id, review_text, is_spoiler::int AS y
    FROM reviews ORDER BY RANDOM() LIMIT 100000
""", engine)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=50000, min_df=3, sublinear_tf=True)),
    ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

random_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
group_cv = GroupKFold(n_splits=3)

r = cross_val_score(pipe, df.review_text, df.y, cv=random_cv, scoring="roc_auc")
g = cross_val_score(pipe, df.review_text, df.y, groups=df.movie_id, cv=group_cv, scoring="roc_auc")
print("random split AUC:", r.mean().round(4), r.round(4))
print("group  split AUC:", g.mean().round(4), g.round(4))




X_len = np.log1p(df.review_text.str.len().to_frame("len"))
auc_len = cross_val_score(
    LogisticRegression(), X_len, df.y,
    groups=df.movie_id, cv=GroupKFold(n_splits=3), scoring="roc_auc"
)
print("length-only AUC:", auc_len.mean().round(4), auc_len.round(4))


L = df.review_text.str.len()
print("raw length AUC:  ", roc_auc_score(df.y, L))
print("log1p length AUC:", roc_auc_score(df.y, np.log1p(L)))

