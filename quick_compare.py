import pandas as pd

df1 = pd.read_csv('submission.csv')
df2 = pd.read_csv('submission1.csv')

merged = df1.merge(df2, on='user_id', suffixes=('_1', '_2'))
diff_count = (merged['book_id_1'] != merged['book_id_2']).sum()
total = len(merged)

print(f"总用户数: {total}")
print(f"推荐相同: {total - diff_count}")
print(f"推荐不同: {diff_count}")
print(f"差异比例: {diff_count/total*100:.2f}%")

# 显示前10个差异
diff_df = merged[merged['book_id_1'] != merged['book_id_2']].head(10)
print("\n前10个差异:")
for _, row in diff_df.iterrows():
    print(f"用户{int(row['user_id'])}: {int(row['book_id_1'])} vs {int(row['book_id_2'])}")
