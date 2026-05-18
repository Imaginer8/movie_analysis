import pandas as pd
import os

data_dir = r'D:\workspace\VScode\data_analysis\movie_analysis\data\raw'

files = {
    'movies.csv': 'movies.csv',
    'rating.csv': 'rating.csv',
    'user.csv': 'user.csv',
    'tmdb_5000_movies.csv': 'tmdb_5000_movies.csv',
    'tmdb_5000_credits.csv': 'tmdb_5000_credits.csv'
}

for name, filename in files.items():
    path = os.path.join(data_dir, filename)
    try:
        df = pd.read_csv(path)
        print(f'=== {name} ===')
        print(f'Shape: {df.shape[0]} rows x {df.shape[1]} cols')
        print(f'Columns: {list(df.columns)}')
        print(f'Dtypes:\n{df.dtypes}')
        print(df.head(2).to_string())
        print()
    except Exception as e:
        print(f'=== {name} === ERROR: {e}')
        print()