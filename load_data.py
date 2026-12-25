import pandas as pd
from sqlalchemy import create_engine

engine = create_engine("postgresql+psycopg2://ml:ml_pass@localhost:5432/mlproject")

# 1. Фильмы (файл небольшой)
movies = pd.read_json("data/IMDB_movie_details.json", lines=True)
print(movies.shape, movies.columns.tolist())
movies["genre"] = movies["genre"].apply(
    lambda g: ", ".join(g) if isinstance(g, list) else g
)  # список -> строка, Postgres так проще
movies.to_sql("movies", engine, if_exists="replace", index=False)

# 2. Отзывы (большой файл) кусками по 50 000 строк
total = 0
first = True
for chunk in pd.read_json("data/IMDB_reviews.json", lines=True, chunksize=50_000):
    chunk.to_sql(
        "reviews", engine,
        if_exists="replace" if first else "append",
        index=False, method="multi", chunksize=2000,
    )
    first = False
    total += len(chunk)
    print("loaded", total)



