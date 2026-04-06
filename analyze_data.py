# -*- coding: utf-8 -*-
"""数据深度分析脚本"""
import pandas as pd

# 加载数据
train = pd.read_csv('inter_merged_enriched.csv')
test = pd.read_csv('splits/inter_test.csv')

print("="*60)
print("数据集统计")
print("="*60)
print(f"Train用户数: {train['user_id'].nunique()}")
print(f"Test用户数: {test['user_id'].nunique()}")
print(f"\nTest记录数: {len(test)}")
print(f"Train记录数: {len(train)}")

print("\n" + "="*60)
print("Test中每个用户的记录数分布")
print("="*60)
test_user_counts = test.groupby('user_id').size()
print(test_user_counts.describe())
print("\n记录数分布:")
print(test_user_counts.value_counts().sort_index())

print("\n" + "="*60)
print("Test中的书是否都在Train中?")
print("="*60)
test_books = set(test['book_id'])
train_books = set(train['book_id'])
print(f"都在: {test_books.issubset(train_books)}")
print(f"Test独有书籍数: {len(test_books - train_books)}")

print("\n" + "="*60)
print("关键发现：Test集的时间范围")
print("="*60)
test['借阅时间'] = pd.to_datetime(test['借阅时间'])
train['借阅时间'] = pd.to_datetime(train['借阅时间'])
print(f"Test最早借阅: {test['借阅时间'].min()}")
print(f"Test最晚借阅: {test['借阅时间'].max()}")
print(f"Train最早: {train['借阅时间'].min()}")
print(f"Train最晚: {train['借阅时间'].max()}")

print("\n" + "="*60)
print("示例：随机3个用户在Test中的记录")
print("="*60)
sample_users = test['user_id'].unique()[:3]
for uid in sample_users:
    user_test = test[test['user_id']==uid]
    print(f"\nuser_id={uid}, Test中有{len(user_test)}条记录")
    print(f"书籍: {list(user_test['book_id'].values)}")

