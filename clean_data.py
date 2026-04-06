#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据清洗脚本：按inter_id排序并删除重复记录
"""

import pandas as pd
import numpy as np
from datetime import datetime

def clean_and_sort_data(input_file='inter_merged_enriched.csv', 
                        output_file='inter_merged_enriched.csv',
                        backup=True):
    """
    清理数据：按inter_id排序，删除重复的inter_id（随机保留一个）
    
    参数:
        input_file: 输入文件路径
        output_file: 输出文件路径
        backup: 是否备份原文件
    """
    
    print("=" * 60)
    print("🔧 数据清洗：去重并排序")
    print("=" * 60)
    
    # 1. 读取数据
    print(f"\n📖 正在读取文件: {input_file}")
    df = pd.read_csv(input_file)
    
    print(f"✅ 读取完成")
    print(f"   - 原始记录数: {len(df):,}")
    print(f"   - 列数: {len(df.columns)}")
    print(f"   - inter_id范围: {df['inter_id'].min()} ~ {df['inter_id'].max()}")
    
    # 2. 检查重复
    duplicates = df['inter_id'].duplicated().sum()
    if duplicates > 0:
        print(f"\n⚠️  发现重复的inter_id: {duplicates:,} 条")
        dup_ids = df[df['inter_id'].duplicated(keep=False)]['inter_id'].unique()
        print(f"   - 重复的inter_id数量: {len(dup_ids)}")
        print(f"   - 示例重复ID: {dup_ids[:10].tolist()}")
    else:
        print(f"\n✅ 没有发现重复的inter_id")
    
    # 3. 备份原文件
    if backup and input_file == output_file:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file = f"inter_merged_enriched_backup_{timestamp}.csv"
        print(f"\n💾 正在备份原文件: {backup_file}")
        df.to_csv(backup_file, index=False)
        print(f"✅ 备份完成")
    
    # 4. 删除重复（随机保留一个）
    if duplicates > 0:
        print(f"\n🔄 正在删除重复记录（随机保留）...")
        # 打乱顺序以实现随机保留
        df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
        # 保留第一次出现的（由于已打乱，相当于随机保留）
        df_cleaned = df_shuffled.drop_duplicates(subset='inter_id', keep='first')
        print(f"✅ 删除完成")
        print(f"   - 删除记录数: {len(df) - len(df_cleaned):,}")
        print(f"   - 保留记录数: {len(df_cleaned):,}")
    else:
        df_cleaned = df.copy()
    
    # 5. 按inter_id排序
    print(f"\n📊 正在按inter_id排序...")
    df_sorted = df_cleaned.sort_values('inter_id').reset_index(drop=True)
    print(f"✅ 排序完成")
    
    # 6. 验证结果
    print(f"\n✅ 数据清洗完成统计:")
    print(f"   - 最终记录数: {len(df_sorted):,}")
    print(f"   - inter_id范围: {df_sorted['inter_id'].min()} ~ {df_sorted['inter_id'].max()}")
    print(f"   - 是否有重复: {'否' if df_sorted['inter_id'].is_unique else '是'}")
    print(f"   - 是否已排序: {'是' if df_sorted['inter_id'].is_monotonic_increasing else '否'}")
    
    # 7. 保存结果
    print(f"\n💾 正在保存清洗后的数据: {output_file}")
    df_sorted.to_csv(output_file, index=False)
    print(f"✅ 保存完成")
    
    # 8. 统计信息
    print(f"\n" + "=" * 60)
    print("📊 清洗前后对比:")
    print("=" * 60)
    print(f"原始记录数:   {len(df):>12,}")
    print(f"清洗后记录数: {len(df_sorted):>12,}")
    print(f"删除记录数:   {len(df) - len(df_sorted):>12,}")
    print(f"保留率:       {len(df_sorted)/len(df)*100:>11.2f}%")
    print("=" * 60)
    
    return df_sorted


if __name__ == "__main__":
    # 执行清洗
    df_cleaned = clean_and_sort_data(
        input_file='inter_merged_enriched.csv',
        output_file='inter_merged_enriched.csv',
        backup=True
    )
    
    print("\n✨ 数据清洗完成！")
    print("\n📝 下一步操作:")
    print("   1. 检查备份文件（如果需要恢复）")
    print("   2. 重新运行预处理: python preprocess.py")
    print("   3. 重新训练模型: python train.py")
