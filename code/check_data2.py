import pandas as pd
import os

data_dir = r'D:\workspace\VScode\data_analysis\movie_analysis\data\raw'
out_path = r'D:\workspace\VScode\data_analysis\movie_analysis\code\data_summary.txt'

files = [
    ('movies.csv', 'movies.csv'),
    ('rating.csv', 'rating.csv'),
    ('user.csv', 'user.csv'),
    ('tmdb_5000_movies.csv', 'tmdb_5000_movies.csv'),
    ('tmdb_5000_credits.csv', 'tmdb_5000_credits.csv')
]

lines = []
for name, filename in files:
    path = os.path.join(data_dir, filename)
    try:
        df = pd.read_csv(path)
        lines.append(f'=== {name} ===')
        lines.append(f'Shape: {df.shape[0]} rows x {df.shape[1]} cols')
        lines.append(f'Columns: {list(df.columns)}')
        lines.append(f'Dtypes:\n{df.dtypes.to_string()}')
        lines.append(f'First 2 rows:\n{df.head(2).to_string()}')
        lines.append('')
    except Exception as e:
        lines.append(f'=== {name} === ERROR: {e}')
        lines.append('')

with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))

print(f'Saved to {out_path}')