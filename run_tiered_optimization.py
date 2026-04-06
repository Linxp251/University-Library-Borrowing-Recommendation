# -*- coding: utf-8 -*-
"""
分层推荐系统 - 快速启动脚本

功能：
1. 备份当前submission.csv（作为baseline）
2. 运行测试验证
3. 生成优化后的推荐结果
4. 评估并对比效果
"""

import os
import shutil
import sys


def backup_current_submission():
    """备份当前的submission.csv"""
    if os.path.exists('submission.csv'):
        print("正在备份当前submission.csv为submission_baseline.csv...")
        shutil.copy('submission.csv', 'submission_baseline.csv')
        print("✓ 备份完成")
    else:
        print("⚠️  未找到submission.csv，跳过备份")


def run_tier_tests():
    """运行分层推荐测试"""
    print("\n" + "=" * 60)
    print("步骤1: 测试分层推荐覆盖率")
    print("=" * 60)
    
    import test_tiered_recommender
    test_tiered_recommender.main()


def generate_optimized_submission():
    """生成优化后的推荐结果"""
    print("\n" + "=" * 60)
    print("步骤2: 生成优化后的推荐结果")
    print("=" * 60)
    
    # 运行predict.py中的main函数
    print("\n正在运行推荐生成...")
    print("（这可能需要几分钟，请耐心等待）\n")
    
    os.system('python predict.py')
    
    if os.path.exists('submission.csv'):
        print("\n✓ 推荐结果已生成: submission.csv")
    else:
        print("\n✗ 推荐结果生成失败")
        return False
    
    return True


def evaluate_results():
    """评估推荐结果"""
    print("\n" + "=" * 60)
    print("步骤3: 评估推荐效果")
    print("=" * 60)
    
    if os.path.exists('evaluate.py'):
        print("\n正在评估推荐结果...\n")
        os.system('python evaluate.py')
    else:
        print("⚠️  未找到evaluate.py，跳过评估")


def compare_with_baseline():
    """对比优化前后效果"""
    if not os.path.exists('submission_baseline.csv'):
        print("\n⚠️  未找到baseline文件，无法对比")
        return
    
    print("\n" + "=" * 60)
    print("步骤4: 对比优化前后效果")
    print("=" * 60)
    
    import pandas as pd
    
    optimized_df = pd.read_csv('submission.csv')
    baseline_df = pd.read_csv('submission_baseline.csv')
    
    merged = optimized_df.merge(
        baseline_df, on='user_id', how='inner',
        suffixes=('_opt', '_base')
    )
    
    different_count = (merged['book_id_opt'] != merged['book_id_base']).sum()
    different_percent = different_count / len(merged) * 100
    
    print(f"\n推荐结果对比:")
    print(f"  总用户数: {len(merged)}")
    print(f"  相同推荐: {len(merged) - different_count} ({100-different_percent:.1f}%)")
    print(f"  不同推荐: {different_count} ({different_percent:.1f}%)")
    
    if different_percent < 5:
        print("\n⚠️  差异率过低，可能配置过于保守")
    elif different_percent > 50:
        print("\n⚠️  差异率过高，可能配置过于激进")
    else:
        print("\n✓ 差异率在合理范围内")
    
    # 分析策略分布
    if os.path.exists('submission_strategy.csv'):
        strategy_df = pd.read_csv('submission_strategy.csv')
        
        tier1_count = strategy_df['source'].str.contains('tier1').sum()
        tier2_count = strategy_df['source'].str.contains('tier2').sum()
        
        print(f"\n分层推荐触发情况:")
        print(f"  Tier 1 (极高置信度): {tier1_count} ({tier1_count/len(strategy_df)*100:.1f}%)")
        print(f"  Tier 2 (高置信度): {tier2_count} ({tier2_count/len(strategy_df)*100:.1f}%)")
        print(f"  Tier 3 (标准推荐): {len(strategy_df)-tier1_count-tier2_count} ({(len(strategy_df)-tier1_count-tier2_count)/len(strategy_df)*100:.1f}%)")


def print_final_summary():
    """打印最终总结"""
    print("\n" + "=" * 60)
    print("优化完成总结")
    print("=" * 60)
    
    print("\n✓ 分层推荐系统已成功集成到predict.py")
    print("✓ 优化后的推荐结果已生成: submission.csv")
    
    if os.path.exists('submission_baseline.csv'):
        print("✓ Baseline已备份: submission_baseline.csv")
    
    print("\n文件说明:")
    print("  - submission.csv: 优化后的推荐结果（当前版本）")
    print("  - submission_baseline.csv: 优化前的推荐结果（对比用）")
    print("  - submission_strategy.csv: 推荐策略详情")
    print("  - evaluation_metrics.csv: 评估指标")
    
    print("\n配置调整:")
    print("  - 编辑 config_tiered.py 可调整各层阈值")
    print("  - 预设配置: 'default', 'aggressive', 'conservative'")
    print("  - 修改 PRESET 变量可切换预设")
    
    print("\n下一步:")
    print("  1. 查看 evaluation_metrics.csv 确认F1分数提升")
    print("  2. 如果效果不理想，调整 config_tiered.py 中的阈值")
    print("  3. 如果效果满意，可以提交 submission.csv")
    
    print("\n回滚方案:")
    print("  - 如需回滚，将 submission_baseline.csv 改名为 submission.csv")
    print("  - 或在 config_tiered.py 中设置 enable_tier1=False, enable_tier2=False")
    
    print("=" * 60)


def main():
    """主流程"""
    print("=" * 60)
    print("分层推荐系统优化 - 自动化流程")
    print("=" * 60)
    
    # 询问用户是否继续
    print("\n本脚本将执行以下操作:")
    print("  1. 备份当前submission.csv")
    print("  2. 测试分层推荐覆盖率")
    print("  3. 生成优化后的推荐结果")
    print("  4. 评估并对比效果")
    
    response = input("\n是否继续？(y/n): ").strip().lower()
    
    if response != 'y':
        print("已取消")
        return
    
    # 步骤0: 备份
    backup_current_submission()
    
    # 步骤1: 测试
    try:
        run_tier_tests()
    except Exception as e:
        print(f"\n⚠️  测试过程中出现错误: {e}")
        print("继续执行推荐生成...")
    
    # 步骤2: 生成推荐
    success = generate_optimized_submission()
    
    if not success:
        print("\n✗ 推荐生成失败，请检查错误信息")
        return
    
    # 步骤3: 评估
    try:
        evaluate_results()
    except Exception as e:
        print(f"\n⚠️  评估过程中出现错误: {e}")
    
    # 步骤4: 对比
    try:
        compare_with_baseline()
    except Exception as e:
        print(f"\n⚠️  对比过程中出现错误: {e}")
    
    # 最终总结
    print_final_summary()


if __name__ == '__main__':
    main()

