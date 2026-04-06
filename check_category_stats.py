import sys
import io

# 修复Windows控制台编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd

# 读取CSV文件中的分类统计
print("="*80)
print("CSV文件中的分类统计")
print("="*80)

items_path = 'processed_data/items.csv'
items_df = pd.read_csv(items_path)

# 按一级分类统计
category_stats = {}
for cat1, group in items_df.groupby('一级分类'):
    category_stats[cat1] = len(group)

# 按图书数量排序
sorted_categories = sorted(category_stats.items(), key=lambda x: x[1], reverse=True)

total_books = sum(category_stats.values())

print(f"\n总图书数: {total_books}")
print(f"分类数量: {len(category_stats)}")
print(f"\n前20个分类（按图书数量排序）:")
print("-"*80)

csv_total = 0
for i, (cat, count) in enumerate(sorted_categories[:20], 1):
    csv_total += count
    print(f"{i:2d}. {cat:30s}: {count:6d} 本图书")
    
print("-"*80)
print(f"前20个分类总计: {csv_total} 本图书")
print(f"占总图书比例: {csv_total/total_books*100:.2f}%")