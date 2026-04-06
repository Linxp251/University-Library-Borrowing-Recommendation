#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
分析submission.csv的推荐统计信息
"""

import pandas as pd
from collections import Counter

# 读取submission.csv
print("=" * 60)
print("Submission.csv 推荐数据分析")
print("=" * 60)

df = pd.read_csv('submission.csv')

print(f"\n📊 基本统计:")
print(f"  总推荐数: {len(df)} 条")
print(f"  用户数: {df['user_id'].nunique()} 个")
print(f"  不同图书数: {df['book_id'].nunique()} 本")

# 统计每本书被推荐的次数
book_counts = df['book_id'].value_counts()

print(f"\n📚 图书推荐频次分析:")
print(f"  最多被推荐的书: book_id={book_counts.index[0]}, 推荐了 {book_counts.iloc[0]} 次")
print(f"  最少被推荐的书: 推荐了 {book_counts.iloc[-1]} 次")
print(f"  平均每本书被推荐: {book_counts.mean():.2f} 次")

# 推荐次数的分布
print(f"\n📈 推荐次数分布:")
freq_distribution = book_counts.value_counts().sort_index()
for freq, count in freq_distribution.items():
    print(f"  推荐{freq}次的图书: {count} 本")

# Top 20 最热门推荐
print(f"\n🔥 Top 20 最热门推荐图书:")
for i, (book_id, count) in enumerate(book_counts.head(20).items(), 1):
    print(f"  {i:2d}. book_id={book_id:5d}, 推荐了 {count:3d} 次")

# 只推荐1次的书（独特推荐）
unique_books = book_counts[book_counts == 1]
print(f"\n💎 仅推荐1次的图书（独特推荐）:")
print(f"  数量: {len(unique_books)} 本")
if len(unique_books) > 0:
    print(f"  占比: {len(unique_books) / len(book_counts) * 100:.1f}%")

# 推荐集中度分析
print(f"\n📊 推荐集中度:")
top_10_count = book_counts.head(10).sum()
top_50_count = book_counts.head(50).sum()
top_100_count = book_counts.head(100).sum()
print(f"  Top 10 图书占总推荐: {top_10_count / len(df) * 100:.1f}%")
print(f"  Top 50 图书占总推荐: {top_50_count / len(df) * 100:.1f}%")
print(f"  Top 100 图书占总推荐: {top_100_count / len(df) * 100:.1f}%")

print("\n" + "=" * 60)
