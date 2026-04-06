# -*- coding: utf-8 -*-
"""
详细对比 submission_baseline.csv 和 submission.csv
"""

import pandas as pd
import numpy as np

print("=" * 80)
print("推荐结果详细对比分析")
print("=" * 80)

# 读取两个文件
baseline_df = pd.read_csv('submission_baseline.csv')
optimized_df = pd.read_csv('submission.csv')

print(f"\n基础信息:")
print(f"  baseline用户数: {len(baseline_df)}")
print(f"  optimized用户数: {len(optimized_df)}")

# 合并对比
merged = baseline_df.merge(
    optimized_df, 
    on='user_id', 
    how='outer',
    suffixes=('_baseline', '_optimized')
)

# 统计差异
merged['is_different'] = merged['book_id_baseline'] != merged['book_id_optimized']
different_count = merged['is_different'].sum()
same_count = len(merged) - different_count
different_percent = different_count / len(merged) * 100

print(f"\n" + "=" * 80)
print("总体差异统计")
print("=" * 80)
print(f"  总用户数: {len(merged)}")
print(f"  相同推荐: {same_count} ({100-different_percent:.2f}%)")
print(f"  不同推荐: {different_count} ({different_percent:.2f}%)")

# 详细差异列表
differences = merged[merged['is_different']].copy()

if len(differences) > 0:
    print(f"\n" + "=" * 80)
    print(f"详细差异列表（共{len(differences)}个用户）")
    print("=" * 80)
    print(f"{'序号':<6} {'用户ID':<8} {'Baseline书籍':<15} {'Optimized书籍':<15} {'变化':<10}")
    print("-" * 80)
    
    # 显示前100个差异
    display_count = min(100, len(differences))
    for idx, (i, row) in enumerate(differences.head(display_count).iterrows(), 1):
        user_id = int(row['user_id'])
        baseline_book = int(row['book_id_baseline']) if pd.notna(row['book_id_baseline']) else 'N/A'
        optimized_book = int(row['book_id_optimized']) if pd.notna(row['book_id_optimized']) else 'N/A'
        
        # 判断变化类型
        if pd.isna(row['book_id_baseline']):
            change_type = '新增'
        elif pd.isna(row['book_id_optimized']):
            change_type = '删除'
        else:
            change_type = '替换'
        
        print(f"{idx:<6} {user_id:<8} {baseline_book:<15} {optimized_book:<15} {change_type:<10}")
    
    if len(differences) > display_count:
        print(f"\n... 还有 {len(differences) - display_count} 个差异未显示 ...")

# 统计变化模式
print(f"\n" + "=" * 80)
print("变化模式分析")
print("=" * 80)

# 统计baseline中的书籍出现次数
baseline_book_counts = baseline_df['book_id'].value_counts()
optimized_book_counts = optimized_df['book_id'].value_counts()

print(f"\nBaseline中最常推荐的书籍（Top 10）:")
for idx, (book_id, count) in enumerate(baseline_book_counts.head(10).items(), 1):
    print(f"  {idx:2d}. 书籍ID {book_id:5d}: 推荐给 {count:3d} 个用户 ({count/len(baseline_df)*100:.1f}%)")

print(f"\nOptimized中最常推荐的书籍（Top 10）:")
for idx, (book_id, count) in enumerate(optimized_book_counts.head(10).items(), 1):
    print(f"  {idx:2d}. 书籍ID {book_id:5d}: 推荐给 {count:3d} 个用户 ({count/len(optimized_df)*100:.1f}%)")

# 统计推荐多样性
print(f"\n" + "=" * 80)
print("推荐多样性分析")
print("=" * 80)
print(f"  Baseline唯一书籍数: {baseline_df['book_id'].nunique()}")
print(f"  Optimized唯一书籍数: {optimized_df['book_id'].nunique()}")

# 分析变化的书籍
if len(differences) > 0:
    print(f"\n" + "=" * 80)
    print("被替换掉的书籍统计（Baseline → Optimized）")
    print("=" * 80)
    
    # 统计哪些书籍被替换掉最多
    replaced_books = differences['book_id_baseline'].value_counts()
    if len(replaced_books) > 0:
        print(f"\nBaseline中被替换最多的书籍（Top 10）:")
        for idx, (book_id, count) in enumerate(replaced_books.head(10).items(), 1):
            if pd.notna(book_id):
                print(f"  {idx:2d}. 书籍ID {int(book_id):5d}: 被替换 {count:3d} 次")
    
    # 统计哪些书籍被用来替换
    replacement_books = differences['book_id_optimized'].value_counts()
    if len(replacement_books) > 0:
        print(f"\nOptimized中用于替换的书籍（Top 10）:")
        for idx, (book_id, count) in enumerate(replacement_books.head(10).items(), 1):
            if pd.notna(book_id):
                print(f"  {idx:2d}. 书籍ID {int(book_id):5d}: 替换了 {count:3d} 次")

# 保存详细差异到CSV
if len(differences) > 0:
    output_file = 'submission_differences.csv'
    differences[['user_id', 'book_id_baseline', 'book_id_optimized']].to_csv(
        output_file, index=False
    )
    print(f"\n" + "=" * 80)
    print(f"详细差异已保存到: {output_file}")
    print("=" * 80)

# 总结
print(f"\n" + "=" * 80)
print("对比总结")
print("=" * 80)

if different_percent < 5:
    print(f"✓ 差异率很低（{different_percent:.2f}%），系统较为保守")
    print(f"  建议：可以尝试更激进的配置（aggressive）")
elif different_percent > 50:
    print(f"⚠️  差异率很高（{different_percent:.2f}%），系统较为激进")
    print(f"  建议：检查配置是否过于激进，或确认优化效果")
else:
    print(f"✓ 差异率适中（{different_percent:.2f}%），优化正常触发")
    print(f"  说明：Tier 1和Tier 2的高置信度优化已生效")

print(f"\n预期效果:")
print(f"  - 如果差异主要来自Tier 1/2，准确率应有提升")
print(f"  - 建议运行 evaluate.py 验证实际效果")
print(f"  - 如果F1分数提升，说明优化成功")

print("\n" + "=" * 80)

