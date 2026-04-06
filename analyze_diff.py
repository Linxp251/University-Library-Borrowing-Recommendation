# -*- coding: utf-8 -*-
import pandas as pd

# 读取两个文件
df1 = pd.read_csv('submission.csv')
df2 = pd.read_csv('submission1.csv')

# 合并
merged = df1.merge(df2, on='user_id', suffixes=('_1', '_2'))

# 计算差异
merged['is_different'] = merged['book_id_1'] != merged['book_id_2']
merged['diff'] = abs(merged['book_id_1'] - merged['book_id_2'])

# 统计
total_users = len(merged)
different_count = merged['is_different'].sum()
same_count = total_users - different_count

# 差值大于1000的
large_diff_count = (merged['diff'] >= 1000).sum()

print(f"总用户数: {total_users}")
print(f"推荐相同的用户数: {same_count} ({same_count/total_users*100:.2f}%)")
print(f"推荐不同的用户数: {different_count} ({different_count/total_users*100:.2f}%)")
print(f"差值>=1000的用户数: {large_diff_count} ({large_diff_count/total_users*100:.2f}%)")

# 显示差值分布
print("\n差值分布:")
print(f"差值=0 (相同): {same_count}")
print(f"差值<1000: {((merged['diff'] > 0) & (merged['diff'] < 1000)).sum()}")
print(f"差值>=1000: {large_diff_count}")

# 显示最大差异的几个例子
print("\n最大差异的10个用户:")
top_diff = merged.nlargest(10, 'diff')[['user_id', 'book_id_1', 'book_id_2', 'diff']]
for _, row in top_diff.iterrows():
    print(f"  用户 {int(row['user_id'])}: {int(row['book_id_1'])} -> {int(row['book_id_2'])} (差值: {int(row['diff'])})")
