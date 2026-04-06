# -*- coding: utf-8 -*-
"""
协同特征集成脚本
将 collaborative_features.pkl 中的特征注入到训练样本中
"""

import pandas as pd
import pickle
import os
from tqdm import tqdm


def load_collaborative_features(feature_path='processed_data/collaborative_features.pkl'):
    """加载协同特征"""
    print(f"加载协同特征: {feature_path}")
    
    if not os.path.exists(feature_path):
        print(f"⚠️  协同特征文件不存在: {feature_path}")
        print("   请先运行: python run_all.py --mode advanced-only --advanced-opts 3")
        return None
    
    with open(feature_path, 'rb') as f:
        collab_features = pickle.load(f)
    
    print(f"✓ 加载完成")
    print(f"  - dept_similarity: {len(collab_features.get('dept_similarity', {}))} 条")
    print(f"  - dept_book_pop: {len(collab_features.get('dept_book_pop', {}))} 条")
    print(f"  - cf_scores: {len(collab_features.get('cf_scores', {}))} 条")
    
    return collab_features


def add_collaborative_features_to_samples(samples_df, collab_features):
    """
    将协同特征添加到训练样本中
    
    新增特征：
    - user_dept_similarity: 用户在其专业的相似度（与同专业其他用户）
    - book_dept_popularity: 图书在用户专业的流行度
    - book_cf_score: 图书的协同过滤得分（与用户历史的平均相似度）
    """
    print("\n将协同特征添加到训练样本...")
    
    dept_similarity = collab_features.get('dept_similarity', {})
    dept_book_pop = collab_features.get('dept_book_pop', {})
    cf_scores = collab_features.get('cf_scores', {})
    
    # 初始化新特征列
    samples_df['user_dept_similarity'] = 0.0
    samples_df['book_dept_popularity'] = 0.0
    samples_df['book_cf_score'] = 0.0
    
    print("  处理协同特征...")
    for idx in tqdm(range(len(samples_df)), desc="  添加协同特征"):
        row = samples_df.iloc[idx]
        user_id = row['user_id']
        book_id = row['book_id']
        dept = row.get('dept', 'Unknown')
        
        # 1. 用户在专业内的相似度
        user_sim = dept_similarity.get((user_id, dept), 0.0)
        samples_df.at[idx, 'user_dept_similarity'] = user_sim
        
        # 2. 图书在专业的流行度
        book_pop = dept_book_pop.get((dept, book_id), 0)
        samples_df.at[idx, 'book_dept_popularity'] = book_pop
        
        # 3. 图书的协同过滤得分
        # 这里简化处理：取该书的平均相似度得分
        if book_id in cf_scores and len(cf_scores[book_id]) > 0:
            avg_cf_score = sum(cf_scores[book_id].values()) / len(cf_scores[book_id])
        else:
            avg_cf_score = 0.0
        samples_df.at[idx, 'book_cf_score'] = avg_cf_score
    
    print("✓ 协同特征添加完成")
    print(f"  新增 3 个连续特征：")
    print(f"  - user_dept_similarity")
    print(f"  - book_dept_popularity")
    print(f"  - book_cf_score")
    
    return samples_df


def integrate_collaborative_features(
    samples_path='processed_data/train_samples.csv',
    output_path='processed_data/train_samples_with_collab.csv',
    collab_feature_path='processed_data/collaborative_features.pkl'
):
    """
    主函数：集成协同特征到训练样本
    """
    print("=" * 80)
    print("协同特征集成")
    print("=" * 80)
    
    # 1. 加载协同特征
    collab_features = load_collaborative_features(collab_feature_path)
    if collab_features is None:
        return False
    
    # 2. 加载训练样本
    print(f"\n加载训练样本: {samples_path}")
    samples_df = pd.read_csv(samples_path)
    print(f"  样本数: {len(samples_df)}")
    print(f"  原有特征数: {len(samples_df.columns)}")
    
    # 3. 添加协同特征
    samples_df = add_collaborative_features_to_samples(samples_df, collab_features)
    
    # 4. 保存增强后的样本
    print(f"\n保存增强后的样本: {output_path}")
    samples_df.to_csv(output_path, index=False)
    print(f"  新特征数: {len(samples_df.columns)}")
    
    print("\n=" * 80)
    print("✓ 协同特征集成完成！")
    print("=" * 80)
    print("\n下一步：")
    print("  1. 更新 train.py 和 train_multitask.py 中的连续特征列表")
    print("  2. 将 num_continuous_features 增加 3")
    print("  3. 重新训练模型")
    
    return True


if __name__ == '__main__':
    integrate_collaborative_features()
