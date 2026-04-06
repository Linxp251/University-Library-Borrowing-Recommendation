#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
比较两个提交文件的差异
"""

import pandas as pd

def compare_submissions(file1, file2):
    print("=" * 60)
    print("提交文件比较工具")
    print("=" * 60)
    
    # 读取两个文件
    print(f"\n读取文件1: {file1}")
    df1 = pd.read_csv(file1)
    print(f"  记录数: {len(df1)}")
    
    print(f"\n读取文件2: {file2}")
    df2 = pd.read_csv(file2)
    print(f"  记录数: {len(df2)}")
    
    # 按user_id合并
    merged = df1.merge(df2, on='user_id', suffixes=('_file1', '_file2'), how='outer')
    
    # 统计差异
    total_users = len(merged)
    diff_mask = merged['book_id_file1'] != merged['book_id_file2']
    diff_count = diff_mask.sum()
    same_count = total_users - diff_count
    
    print(f"\n" + "=" * 60)
    print("比较结果")
    print("=" * 60)
    print(f"总用户数: {total_users}")
    print(f"推荐相同的用户数: {same_count} ({same_count/total_users*100:.2f}%)")
    print(f"推荐不同的用户数: {diff_count} ({diff_count/total_users*100:.2f}%)")
    
    # 显示部分差异示例
    if diff_count > 0:
        print(f"\n差异示例（前10个）:")
        diff_samples = merged[diff_mask].head(10)
        for idx, row in diff_samples.iterrows():
            print(f"  用户 {int(row['user_id'])}: {int(row['book_id_file1'])} -> {int(row['book_id_file2'])}")
    
    # 检查是否有缺失用户
    only_in_file1 = merged[merged['book_id_file2'].isna()]
    only_in_file2 = merged[merged['book_id_file1'].isna()]
    
    if len(only_in_file1) > 0:
        print(f"\n仅在文件1中存在的用户: {len(only_in_file1)}")
        print(f"  示例: {only_in_file1['user_id'].head(5).tolist()}")
    
    if len(only_in_file2) > 0:
        print(f"\n仅在文件2中存在的用户: {len(only_in_file2)}")
        print(f"  示例: {only_in_file2['user_id'].head(5).tolist()}")
    
    print("\n" + "=" * 60)
    return diff_count, total_users

if __name__ == '__main__':
    file1 = 'submission.csv'
    file2 = 'submission1.csv'
    
    compare_submissions(file1, file2)
