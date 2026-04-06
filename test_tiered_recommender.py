# -*- coding: utf-8 -*-
"""
分层推荐系统测试脚本

功能：
1. 测试各层的覆盖率和触发情况
2. 对比优化前后的指标
3. 分析分层推荐的效果
"""

import pandas as pd
import numpy as np
import pickle
import os
from collections import Counter


def load_test_data():
    """加载测试所需数据"""
    print("正在加载数据...")
    
    # 加载图书信息
    items_df = pd.read_csv('processed_data/items.csv')
    
    # 加载交互数据
    interactions_df = pd.read_csv('processed_data/interactions.csv')
    
    # 加载编码器
    with open('processed_data/encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    
    print(f"图书数量: {len(items_df)}")
    print(f"交互记录数: {len(interactions_df)}")
    print(f"用户数量: {interactions_df['user_id'].nunique()}")
    
    return items_df, interactions_df, encoders


def test_tier1_coverage(items_df, interactions_df, encoders):
    """测试Tier 1的覆盖率"""
    from tiered_recommender import TieredRecommender
    from config_tiered import get_config
    
    print("\n" + "=" * 60)
    print("测试 Tier 1 覆盖率（极高置信度层）")
    print("=" * 60)
    
    config = get_config()
    tiered_rec = TieredRecommender(items_df, interactions_df, encoders, config)
    
    all_users = interactions_df['user_id'].unique()
    tier1_hits = []
    strategy_counts = Counter()
    
    for user_id in all_users[:200]:  # 测试前200个用户
        user_interactions = interactions_df[interactions_df['user_id'] == user_id]
        user_interactions = user_interactions.sort_values('timestamp', ascending=False)
        
        result = tiered_rec.tier1_recommend(user_id, user_interactions)
        
        if result:
            tier1_hits.append(user_id)
            strategy_counts[result['strategy']] += 1
    
    coverage = len(tier1_hits) / 200 * 100
    
    print(f"\n覆盖率: {coverage:.2f}% ({len(tier1_hits)}/200 用户)")
    print("\n各策略命中数:")
    for strategy, count in strategy_counts.most_common():
        print(f"  {strategy:30s}: {count:3d} ({count/len(tier1_hits)*100:.1f}%)")
    
    return coverage, strategy_counts


def test_tier2_coverage(items_df, interactions_df, encoders):
    """测试Tier 2的覆盖率（需要模型预测分数，这里模拟）"""
    from tiered_recommender import TieredRecommender
    from config_tiered import get_config
    
    print("\n" + "=" * 60)
    print("测试 Tier 2 覆盖率（高置信度层）")
    print("=" * 60)
    
    config = get_config()
    tiered_rec = TieredRecommender(items_df, interactions_df, encoders, config)
    
    # 加载用户画像（如果存在）
    user_profiles = None
    try:
        with open('processed_data/user_profiles.pkl', 'rb') as f:
            profile_data = pickle.load(f)
            user_profiles = profile_data['profiles']
    except FileNotFoundError:
        print("警告：未找到用户画像文件，跳过策略2.2测试")
    
    all_users = interactions_df['user_id'].unique()
    tier2_hits = []
    strategy_counts = Counter()
    
    for user_id in all_users[:200]:
        user_interactions = interactions_df[interactions_df['user_id'] == user_id]
        user_interactions = user_interactions.sort_values('timestamp', ascending=False)
        
        # 检查是否被Tier 1命中（如果是，跳过Tier 2测试）
        tier1_result = tiered_rec.tier1_recommend(user_id, user_interactions)
        if tier1_result:
            continue
        
        # 模拟特征DataFrame（包含预测分数）
        borrowed_books = list(user_interactions['book_id'].unique())
        if len(borrowed_books) > 0:
            # 创建模拟的features_df
            features_df = pd.DataFrame({
                'book_id': borrowed_books,
                'pred_score': np.random.rand(len(borrowed_books))  # 模拟预测分数
            })
            
            user_profile = user_profiles.get(user_id) if user_profiles else None
            
            result = tiered_rec.tier2_recommend(
                user_id, user_interactions, features_df, user_profile
            )
            
            if result:
                tier2_hits.append(user_id)
                strategy_counts[result['strategy']] += 1
    
    # 计算覆盖率（在非Tier1用户中的占比）
    non_tier1_users = 200 - len([u for u in all_users[:200] 
                                  if tiered_rec.tier1_recommend(user_id, 
                                      interactions_df[interactions_df['user_id']==u].sort_values('timestamp', ascending=False))])
    
    if non_tier1_users > 0:
        coverage = len(tier2_hits) / non_tier1_users * 100
        print(f"\n覆盖率: {coverage:.2f}% ({len(tier2_hits)}/{non_tier1_users} 非Tier1用户)")
    else:
        coverage = 0
        print("\n所有用户都被Tier 1覆盖")
    
    if len(tier2_hits) > 0:
        print("\n各策略命中数:")
        for strategy, count in strategy_counts.most_common():
            print(f"  {strategy:30s}: {count:3d} ({count/len(tier2_hits)*100:.1f}%)")
    
    return coverage, strategy_counts


def analyze_submission_tiers(submission_path='submission.csv', 
                              strategy_path='submission_strategy.csv'):
    """分析提交结果中各层的分布"""
    print("\n" + "=" * 60)
    print("分析推荐结果中的分层分布")
    print("=" * 60)
    
    if not os.path.exists(strategy_path):
        print(f"警告：未找到策略文件 {strategy_path}")
        print("请先运行推荐生成脚本")
        return
    
    submission_df = pd.read_csv(submission_path)
    strategy_df = pd.read_csv(strategy_path)
    
    print(f"\n总推荐数: {len(submission_df)}")
    
    # 统计各层的分布
    tier_counts = Counter()
    for source in strategy_df['source']:
        if 'tier1' in source:
            tier_counts['Tier 1'] += 1
        elif 'tier2' in source:
            tier_counts['Tier 2'] += 1
        elif 'tier4' in source or 'fallback' in source:
            tier_counts['Tier 4'] += 1
        else:
            tier_counts['Tier 3'] += 1
    
    print("\n各层推荐分布:")
    for tier in ['Tier 1', 'Tier 2', 'Tier 3', 'Tier 4']:
        count = tier_counts[tier]
        percent = count / len(submission_df) * 100
        print(f"  {tier}: {count:4d} ({percent:5.1f}%)")
    
    # 详细策略分布
    print("\n详细策略分布（Top 10）:")
    strategy_counts = strategy_df['source'].value_counts()
    for strategy, count in strategy_counts.head(10).items():
        percent = count / len(strategy_df) * 100
        print(f"  {strategy:40s}: {count:4d} ({percent:5.1f}%)")
    
    return tier_counts


def compare_with_baseline(optimized_path='submission.csv',
                          baseline_path='submission_baseline.csv'):
    """对比优化前后的效果"""
    print("\n" + "=" * 60)
    print("对比优化前后效果")
    print("=" * 60)
    
    if not os.path.exists(baseline_path):
        print(f"警告：未找到baseline文件 {baseline_path}")
        print("请先备份当前submission.csv为submission_baseline.csv")
        return
    
    optimized_df = pd.read_csv(optimized_path)
    baseline_df = pd.read_csv(baseline_path)
    
    # 统计差异
    merged = optimized_df.merge(
        baseline_df, on='user_id', how='inner', 
        suffixes=('_opt', '_base')
    )
    
    different_count = (merged['book_id_opt'] != merged['book_id_base']).sum()
    different_percent = different_count / len(merged) * 100
    
    print(f"\n推荐结果差异:")
    print(f"  相同推荐: {len(merged) - different_count:4d} ({100-different_percent:5.1f}%)")
    print(f"  不同推荐: {different_count:4d} ({different_percent:5.1f}%)")
    
    print("\n说明:")
    print("  - 不同推荐主要来自Tier 1和Tier 2的高置信度优化")
    print("  - 如果差异率在15-30%之间，说明优化正常触发")
    print("  - 如果差异率>50%，需要检查配置是否过于激进")
    
    return different_count, different_percent


def main():
    """主测试流程"""
    print("=" * 60)
    print("分层推荐系统测试")
    print("=" * 60)
    
    # 1. 加载数据
    items_df, interactions_df, encoders = load_test_data()
    
    # 2. 测试Tier 1覆盖率
    tier1_coverage, tier1_strategies = test_tier1_coverage(
        items_df, interactions_df, encoders
    )
    
    # 3. 测试Tier 2覆盖率
    tier2_coverage, tier2_strategies = test_tier2_coverage(
        items_df, interactions_df, encoders
    )
    
    # 4. 分析提交结果（如果存在）
    if os.path.exists('submission_strategy.csv'):
        tier_distribution = analyze_submission_tiers()
    
    # 5. 对比baseline（如果存在）
    if os.path.exists('submission_baseline.csv'):
        compare_with_baseline()
    
    # 6. 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    print(f"\nTier 1 覆盖率: {tier1_coverage:.1f}%")
    print(f"Tier 2 覆盖率: {tier2_coverage:.1f}%")
    print(f"预期总覆盖率: {tier1_coverage + tier2_coverage:.1f}%")
    
    print("\n建议:")
    if tier1_coverage < 10:
        print("  ⚠️  Tier 1覆盖率较低，可以考虑使用 'aggressive' 配置")
    elif tier1_coverage > 30:
        print("  ℹ️  Tier 1覆盖率较高，当前配置较为激进")
    else:
        print("  ✓ Tier 1覆盖率在合理范围内")
    
    if tier1_coverage + tier2_coverage < 30:
        print("  ⚠️  总覆盖率较低，建议调整阈值或启用更多策略")
    elif tier1_coverage + tier2_coverage > 60:
        print("  ⚠️  总覆盖率较高，可能需要验证准确率是否达标")
    else:
        print("  ✓ 总覆盖率在合理范围内")
    
    print("\n下一步:")
    print("  1. 运行 'python predict.py' 生成优化后的推荐结果")
    print("  2. 运行 'python evaluate.py' 评估效果")
    print("  3. 对比优化前后的F1分数和Hit Rate")
    print("=" * 60)


if __name__ == '__main__':
    main()

