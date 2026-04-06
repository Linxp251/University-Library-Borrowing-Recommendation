#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证数据集更新是否正确完成
检查所有关键文件的路径配置
"""

import os
import re

print("=" * 80)
print("数据集更新验证脚本")
print("=" * 80)

# 1. 检查数据文件
print("\n1. 检查数据文件...")
data_files = {
    'inter_merged_enriched.csv': '新训练数据（enriched版本）',
    'inter_reevaluation_merge.csv': '旧训练数据（1000用户，应该还在）',
    'data/item.csv': '图书数据'
}

for file_path, desc in data_files.items():
    if os.path.exists(file_path):
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"  ✓ {file_path:35s} - {desc:25s} ({size_mb:.2f} MB)")
    else:
        print(f"  ✗ {file_path:35s} - {desc:25s} [缺失]")

# 2. 检查关键脚本中的路径配置
print("\n2. 检查脚本配置...")

scripts_to_check = [
    'preprocess.py',
    'run_all.py',
    'predict.py',
    'user_profiling.py',
    'user_pattern_analysis.py',
    'test_setup.py',
    'test_optimizations.py',
    'temporal_user_profile.py',
    'run_advanced_optimization.py',
    'preprocess_optimized.py',
    'deep_analysis.py',
    'analyze_submission.py',
    'analyze_data.py'
]

results = {
    'correct': [],
    'old_path': [],
    'not_found': []
}

for script in scripts_to_check:
    if not os.path.exists(script):
        results['not_found'].append(script)
        continue
    
    with open(script, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # 检查是否包含新路径
    has_new = 'inter_merged_enriched.csv' in content
    # 检查是否还有旧路径
    has_old = 'inter_reevaluation_merge.csv' in content
    
    if has_new and not has_old:
        results['correct'].append(script)
    elif has_old:
        results['old_path'].append(script)
    else:
        results['not_found'].append(script)

print(f"\n  ✓ 已正确更新: {len(results['correct'])} 个文件")
for script in results['correct']:
    print(f"    - {script}")

if results['old_path']:
    print(f"\n  ⚠️ 仍包含旧路径: {len(results['old_path'])} 个文件")
    for script in results['old_path']:
        print(f"    - {script}")
        # 显示行号
        with open(script, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f, 1):
                if 'inter_reevaluation_merge.csv' in line:
                    print(f"      第{i}行: {line.strip()[:70]}")

if results['not_found']:
    print(f"\n  ⚠️ 文件不存在: {len(results['not_found'])} 个")
    for script in results['not_found']:
        print(f"    - {script}")

# 3. 检查 predict.py 中的用户数配置
print("\n3. 检查 predict.py 用户数配置...")
if os.path.exists('predict.py'):
    with open('predict.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查 load_inference_data 函数定义
    match = re.search(r'def load_inference_data\([^)]*num_target_users\s*=\s*([^,)]+)', content)
    if match:
        default_value = match.group(1).strip()
        if default_value == 'None':
            print(f"  ✓ 默认用户数: {default_value} (所有用户)")
        else:
            print(f"  ⚠️ 默认用户数: {default_value} (建议改为 None)")
    
    # 检查 main 函数中的调用
    if 'num_target_users=None' in content:
        print(f"  ✓ main() 调用: 使用所有用户")
    elif 'num_target_users=1000' in content:
        print(f"  ⚠️ main() 调用: 仍使用1000用户（建议改为None）")

# 4. 统计结果
print("\n" + "=" * 80)
print("验证结果总结")
print("=" * 80)

total_scripts = len(scripts_to_check)
correct_count = len(results['correct'])
error_count = len(results['old_path']) + len(results['not_found'])

print(f"\n总计检查: {total_scripts} 个脚本")
print(f"  ✓ 正确: {correct_count} 个 ({correct_count/total_scripts*100:.1f}%)")
print(f"  ✗ 需要修正: {error_count} 个 ({error_count/total_scripts*100:.1f}%)")

if error_count == 0:
    print("\n🎉 所有脚本已正确更新！可以开始运行流程。")
else:
    print(f"\n⚠️ 还有 {error_count} 个文件需要检查或修正。")

# 5. 快速数据统计
print("\n5. 数据统计（如果文件存在）...")
if os.path.exists('inter_merged_enriched.csv'):
    try:
        import pandas as pd
        df = pd.read_csv('inter_merged_enriched.csv')
        print(f"  ✓ 新数据集:")
        print(f"    - 总记录数: {len(df)}")
        print(f"    - 用户数: {df['user_id'].nunique()}")
        print(f"    - 图书数: {df['book_id'].nunique()}")
    except Exception as e:
        print(f"  ⚠️ 无法读取数据: {e}")

if os.path.exists('inter_reevaluation_merge.csv'):
    try:
        import pandas as pd
        df_old = pd.read_csv('inter_reevaluation_merge.csv')
        print(f"\n  对比旧数据集:")
        print(f"    - 总记录数: {len(df_old)}")
        print(f"    - 用户数: {df_old['user_id'].nunique()}")
        print(f"    - 图书数: {df_old['book_id'].nunique()}")
    except:
        pass

print("\n" + "=" * 80)
print("验证完成！")
print("=" * 80)
