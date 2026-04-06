import pandas as pd

df = pd.read_csv('inter_merged_enriched.csv')
print(f'Records: {len(df)}')
print(f'Users: {df["user_id"].nunique()}')
print(f'Books: {df["book_id"].nunique()}')
