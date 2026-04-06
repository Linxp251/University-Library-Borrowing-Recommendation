import pandas as pd

df = pd.read_csv('inter_merged_enriched.csv')

print("=" * 60)
print("✅ 数据清洗验证")
print("=" * 60)
print(f"\n总记录数: {len(df):,}")
print(f"inter_id唯一性: {df['inter_id'].is_unique}")
print(f"inter_id已排序: {df['inter_id'].is_monotonic_increasing}")
print(f"inter_id范围: {df['inter_id'].min()} ~ {df['inter_id'].max()}")

print(f"\n前10条记录的inter_id:")
print(df['inter_id'].head(10).tolist())

print(f"\n后10条记录的inter_id:")
print(df['inter_id'].tail(10).tolist())

print(f"\n数据样例（前5行）:")
print(df[['inter_id', 'user_id', 'book_id', '借阅时间']].head())
