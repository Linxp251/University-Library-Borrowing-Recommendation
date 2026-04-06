#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
分析submission.csv的推荐统计
"""
import pandas as pd
from collections import Counter

print("=" * 70)
print("📊 Submission.csv 推荐数据分析报告")
print("=" * 70)

# 读取数据
df = pd.read_csv('submission.csv')

# 基本统计
total_recs = len(df)
unique_users = df['user_id'].nunique()
unique_books = df['book_id'].nunique()

print(f"\n✅ 基本统计:")
print(f"  总推荐数:     {total_recs:,} 条")
print(f"  用户数:       {unique_users:,} 个")
print(f"  不同图书数:   {unique_books:,} 本")
print(f"  每用户推荐:   {total_recs / unique_users:.1f} 本")

# 统计每本书被推荐的次数
book_counts = df['book_id'].value_counts()

print(f"\n📚 图书推荐频次统计:")
print(f"  最多被推荐:   book_id={book_counts.index[0]}, 推荐 {book_counts.iloc[0]} 次")
print(f"  最少被推荐:   推荐 {book_counts.iloc[-1]} 次")
print(f"  平均推荐:     {book_counts.mean():.2f} 次/本")
print(f"  中位数:       {book_counts.median():.0f} 次/本")

# 推荐次数分布
print(f"\n📈 推荐次数分布:")
freq_dist = book_counts.value_counts().sort_index()
for freq in sorted(freq_dist.index):
    count = freq_dist[freq]
    pct = count / unique_books * 100
    print(f"  推荐 {freq:2d} 次: {count:4d} 本图书 ({pct:5.1f}%)")

# Top 20 热门图书
print(f"\n🔥 Top 20 最热门推荐图书:")
print(f"{'排名':>4} {'Book ID':>8} {'推荐次数':>8} {'占比':>6}")
print("-" * 30)
for i, (book_id, count) in enumerate(book_counts.head(20).items(), 1):
    pct = count / total_recs * 100
    print(f"{i:4d} {book_id:8d} {count:8d} {pct:5.1f}%")

# 独特推荐（只推荐1次的书）
unique_recs = book_counts[book_counts == 1]
print(f"\n💎 独特推荐（仅推荐1次的图书）:")
print(f"  数量: {len(unique_recs)} 本")
print(f"  占比: {len(unique_recs) / unique_books * 100:.1f}%")

# 推荐集中度
print(f"\n📊 推荐集中度分析:")
top10 = book_counts.head(10).sum()
top50 = book_counts.head(50).sum()
top100 = book_counts.head(100).sum()
top200 = book_counts.head(200).sum()

print(f"  Top 10  图书: {top10:4d} 次推荐 ({top10/total_recs*100:5.1f}%)")
print(f"  Top 50  图书: {top50:4d} 次推荐 ({top50/total_recs*100:5.1f}%)")
print(f"  Top 100 图书: {top100:4d} 次推荐 ({top100/total_recs*100:5.1f}%)")
print(f"  Top 200 图书: {top200:4d} 次推荐 ({top200/total_recs*100:5.1f}%)")

# 多样性评估
print(f"\n🎯 推荐多样性评估:")
coverage = unique_books / total_recs * 100
print(f"  覆盖率: {coverage:.1f}% (推荐了 {unique_books} 本不同的书)")
if coverage > 80:
    print(f"  评价: ⭐⭐⭐⭐⭐ 优秀！推荐非常多样化")
elif coverage > 60:
    print(f"  评价: ⭐⭐⭐⭐ 良好！推荐较为多样化")
elif coverage > 40:
    print(f"  评价: ⭐⭐⭐ 一般，有一定多样性")
elif coverage > 20:
    print(f"  评价: ⭐⭐ 较差，推荐集中度高")
else:
    print(f"  评价: ⭐ 很差，推荐过于集中")

print("\n" + "=" * 70)
