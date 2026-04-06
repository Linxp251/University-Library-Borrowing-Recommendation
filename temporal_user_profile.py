# -*- coding: utf-8 -*-
"""
带时间衰减的用户画像
计算用户近期偏好并与历史偏好加权融合
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm


class TemporalUserProfile:
    """带时间衰减的用户画像生成器"""
    
    def __init__(self, inter_df, decay_window_days=30, recent_weight=0.7):
        """
        参数:
        - inter_df: 交互数据（需包含 timestamp）
        - decay_window_days: 衰减窗口（天数）
        - recent_weight: 近期偏好权重（0-1之间，默认0.7）
        """
        self.inter_df = inter_df.copy()
        self.decay_window = decay_window_days * 86400  # 转为秒
        self.recent_weight = recent_weight
        self.history_weight = 1.0 - recent_weight
        
        # 确保有 timestamp
        if 'timestamp' not in self.inter_df.columns:
            if '借阅时间' in self.inter_df.columns:
                self.inter_df['timestamp'] = pd.to_datetime(
                    self.inter_df['借阅时间'], errors='coerce'
                ).astype(np.int64) // 10**9
        
        self.current_max_time = self.inter_df['timestamp'].max()
    
    def compute_category_preferences_with_decay(self):
        """
        计算带时间衰减的类别偏好
        
        返回:
        - user_cat1_pref_temporal: 融合后的一级分类偏好
        - user_cat2_pref_temporal: 融合后的二级分类偏好
        """
        print("\n计算带时间衰减的类别偏好...")
        
        unique_users = self.inter_df['user_id'].unique()
        
        user_cat1_pref_temporal = defaultdict(dict)
        user_cat2_pref_temporal = defaultdict(dict)
        
        for user_id in tqdm(unique_users, desc="  时间衰减偏好"):
            user_data = self.inter_df[self.inter_df['user_id'] == user_id]
            
            # 近期数据（最近 decay_window 天）
            recent_data = user_data[
                self.current_max_time - user_data['timestamp'] <= self.decay_window
            ]
            
            # 历史数据（全部）
            history_data = user_data
            
            # 一级分类偏好
            # 近期偏好
            recent_cat1 = recent_data.groupby('一级分类').size()
            # 历史偏好
            history_cat1 = history_data.groupby('一级分类').size()
            
            # 融合（归一化后加权）
            all_cat1 = set(recent_cat1.index) | set(history_cat1.index)
            for cat1 in all_cat1:
                recent_count = recent_cat1.get(cat1, 0)
                history_count = history_cat1.get(cat1, 0)
                
                # 归一化
                recent_norm = recent_count / recent_cat1.sum() if len(recent_cat1) > 0 else 0
                history_norm = history_count / history_cat1.sum() if len(history_cat1) > 0 else 0
                
                # 加权融合
                temporal_score = (
                    self.recent_weight * recent_norm + 
                    self.history_weight * history_norm
                )
                
                user_cat1_pref_temporal[user_id][cat1] = temporal_score * 100  # 放大到合理范围
            
            # 二级分类偏好（同样逻辑）
            recent_cat2 = recent_data.groupby('二级分类').size()
            history_cat2 = history_data.groupby('二级分类').size()
            
            all_cat2 = set(recent_cat2.index) | set(history_cat2.index)
            for cat2 in all_cat2:
                recent_count = recent_cat2.get(cat2, 0)
                history_count = history_cat2.get(cat2, 0)
                
                recent_norm = recent_count / recent_cat2.sum() if len(recent_cat2) > 0 else 0
                history_norm = history_count / history_cat2.sum() if len(history_cat2) > 0 else 0
                
                temporal_score = (
                    self.recent_weight * recent_norm + 
                    self.history_weight * history_norm
                )
                
                user_cat2_pref_temporal[user_id][cat2] = temporal_score * 100
        
        print("✓ 时间衰减偏好计算完成")
        return user_cat1_pref_temporal, user_cat2_pref_temporal
    
    def compute_author_publisher_preferences_with_decay(self):
        """
        计算带时间衰减的作者/出版社偏好
        
        返回:
        - user_author_pref_temporal: 融合后的作者偏好
        - user_publisher_pref_temporal: 融合后的出版社偏好
        """
        print("\n计算带时间衰减的作者/出版社偏好...")
        
        unique_users = self.inter_df['user_id'].unique()
        
        user_author_pref_temporal = defaultdict(dict)
        user_publisher_pref_temporal = defaultdict(dict)
        
        for user_id in tqdm(unique_users, desc="  时间衰减偏好"):
            user_data = self.inter_df[self.inter_df['user_id'] == user_id]
            
            # 近期数据
            recent_data = user_data[
                self.current_max_time - user_data['timestamp'] <= self.decay_window
            ]
            
            # 作者偏好
            recent_author = recent_data.groupby('作者').size()
            history_author = user_data.groupby('作者').size()
            
            all_authors = set(recent_author.index) | set(history_author.index)
            for author in all_authors:
                recent_count = recent_author.get(author, 0)
                history_count = history_author.get(author, 0)
                
                recent_norm = recent_count / recent_author.sum() if len(recent_author) > 0 else 0
                history_norm = history_count / history_author.sum() if len(history_author) > 0 else 0
                
                temporal_score = (
                    self.recent_weight * recent_norm + 
                    self.history_weight * history_norm
                )
                
                user_author_pref_temporal[user_id][author] = temporal_score * 100
            
            # 出版社偏好
            recent_publisher = recent_data.groupby('出版社').size()
            history_publisher = user_data.groupby('出版社').size()
            
            all_publishers = set(recent_publisher.index) | set(history_publisher.index)
            for publisher in all_publishers:
                recent_count = recent_publisher.get(publisher, 0)
                history_count = history_publisher.get(publisher, 0)
                
                recent_norm = recent_count / recent_publisher.sum() if len(recent_publisher) > 0 else 0
                history_norm = history_count / history_publisher.sum() if len(history_publisher) > 0 else 0
                
                temporal_score = (
                    self.recent_weight * recent_norm + 
                    self.history_weight * history_norm
                )
                
                user_publisher_pref_temporal[user_id][publisher] = temporal_score * 100
        
        print("✓ 作者/出版社时间衰减偏好计算完成")
        return user_author_pref_temporal, user_publisher_pref_temporal
    
    def generate_temporal_profile(self):
        """
        生成完整的时间衰减用户画像
        
        返回: dict with keys:
        - user_cat1_pref_temporal
        - user_cat2_pref_temporal
        - user_author_pref_temporal
        - user_publisher_pref_temporal
        """
        print("=" * 80)
        print("生成带时间衰减的用户画像")
        print("=" * 80)
        print(f"  衰减窗口: {self.decay_window / 86400:.0f} 天")
        print(f"  近期权重: {self.recent_weight:.1%}")
        print(f"  历史权重: {self.history_weight:.1%}")
        
        # 计算类别偏好
        cat1_pref, cat2_pref = self.compute_category_preferences_with_decay()
        
        # 计算作者/出版社偏好
        author_pref, publisher_pref = self.compute_author_publisher_preferences_with_decay()
        
        temporal_profile = {
            'user_cat1_pref_temporal': cat1_pref,
            'user_cat2_pref_temporal': cat2_pref,
            'user_author_pref_temporal': author_pref,
            'user_publisher_pref_temporal': publisher_pref,
            'config': {
                'decay_window_days': self.decay_window / 86400,
                'recent_weight': self.recent_weight,
                'history_weight': self.history_weight
            }
        }
        
        print("\n✓ 时间衰减用户画像生成完成！")
        print(f"  用户数: {len(cat1_pref)}")
        
        return temporal_profile


def integrate_temporal_profile_to_samples(
    samples_df, 
    temporal_profile,
    replace_original=False
):
    """
    将时间衰减画像集成到训练样本
    
    参数:
    - samples_df: 训练样本
    - temporal_profile: 时间衰减画像
    - replace_original: 是否替换原有的偏好特征（默认False，添加新特征）
    
    返回:
    - 增强后的样本
    """
    print("\n将时间衰减画像集成到训练样本...")
    
    cat1_pref = temporal_profile['user_cat1_pref_temporal']
    cat2_pref = temporal_profile['user_cat2_pref_temporal']
    author_pref = temporal_profile['user_author_pref_temporal']
    publisher_pref = temporal_profile['user_publisher_pref_temporal']
    
    if replace_original:
        # 替换原有特征
        print("  模式: 替换原有偏好特征")
        
        for idx in tqdm(range(len(samples_df)), desc="  更新偏好"):
            row = samples_df.iloc[idx]
            user_id = row['user_id']
            category1 = row.get('category1', 'Unknown')
            category2 = row.get('category2', 'Unknown')
            author = row.get('author', 'Unknown')
            publisher = row.get('publisher', 'Unknown')
            
            # 替换
            samples_df.at[idx, 'user_cat1_pref'] = cat1_pref.get(user_id, {}).get(category1, 0)
            samples_df.at[idx, 'user_cat2_pref'] = cat2_pref.get(user_id, {}).get(category2, 0)
            samples_df.at[idx, 'user_author_match'] = author_pref.get(user_id, {}).get(author, 0)
            samples_df.at[idx, 'user_publisher_match'] = publisher_pref.get(user_id, {}).get(publisher, 0)
        
        print("✓ 偏好特征已替换为时间衰减版本")
        
    else:
        # 添加新特征
        print("  模式: 添加新的时间衰减特征")
        
        samples_df['user_cat1_pref_temporal'] = 0.0
        samples_df['user_cat2_pref_temporal'] = 0.0
        samples_df['user_author_match_temporal'] = 0.0
        samples_df['user_publisher_match_temporal'] = 0.0
        
        for idx in tqdm(range(len(samples_df)), desc="  添加时间衰减特征"):
            row = samples_df.iloc[idx]
            user_id = row['user_id']
            category1 = row.get('category1', 'Unknown')
            category2 = row.get('category2', 'Unknown')
            author = row.get('author', 'Unknown')
            publisher = row.get('publisher', 'Unknown')
            
            # 添加
            samples_df.at[idx, 'user_cat1_pref_temporal'] = cat1_pref.get(user_id, {}).get(category1, 0)
            samples_df.at[idx, 'user_cat2_pref_temporal'] = cat2_pref.get(user_id, {}).get(category2, 0)
            samples_df.at[idx, 'user_author_match_temporal'] = author_pref.get(user_id, {}).get(author, 0)
            samples_df.at[idx, 'user_publisher_match_temporal'] = publisher_pref.get(user_id, {}).get(publisher, 0)
        
        print("✓ 时间衰减特征已添加（+4个特征）")
        print("  新特征: user_cat1_pref_temporal, user_cat2_pref_temporal,")
        print("         user_author_match_temporal, user_publisher_match_temporal")
    
    return samples_df


def main():
    """主函数：生成并集成时间衰减用户画像"""
    import pickle
    
    print("=" * 80)
    print("时间衰减用户画像生成与集成")
    print("=" * 80)
    
    # 1. 加载数据
    print("\n1. 加载交互数据...")
    inter_df = pd.read_csv('inter_merged_enriched.csv')
    print(f"   交互记录数: {len(inter_df)}")
    
    # 2. 生成时间衰减画像
    print("\n2. 生成时间衰减画像...")
    profiler = TemporalUserProfile(
        inter_df, 
        decay_window_days=30,  # 30天衰减窗口
        recent_weight=0.7       # 70%近期 + 30%历史
    )
    temporal_profile = profiler.generate_temporal_profile()
    
    # 3. 保存画像
    print("\n3. 保存时间衰减画像...")
    with open('processed_data/temporal_user_profile.pkl', 'wb') as f:
        pickle.dump(temporal_profile, f)
    print("   ✓ 已保存到: processed_data/temporal_user_profile.pkl")
    
    # 4. 集成到训练样本（可选）
    integrate = input("\n是否集成到训练样本？(y/n): ").strip().lower()
    if integrate == 'y':
        print("\n4. 集成到训练样本...")
        
        samples_df = pd.read_csv('processed_data/train_samples.csv')
        print(f"   原始样本数: {len(samples_df)}")
        
        mode = input("   模式选择 - (1)替换原有偏好 (2)添加新特征: ").strip()
        replace = (mode == '1')
        
        samples_df = integrate_temporal_profile_to_samples(
            samples_df, 
            temporal_profile,
            replace_original=replace
        )
        
        # 保存
        if replace:
            output_path = 'processed_data/train_samples_temporal_replaced.csv'
        else:
            output_path = 'processed_data/train_samples_with_temporal.csv'
        
        samples_df.to_csv(output_path, index=False)
        print(f"   ✓ 已保存到: {output_path}")
        print(f"   特征数: {len(samples_df.columns)}")
    
    print("\n=" * 80)
    print("✓ 完成！")
    print("=" * 80)
    
    print("\n下一步:")
    if integrate != 'y':
        print("  运行此脚本并选择集成，或手动调用 integrate_temporal_profile_to_samples()")
    print("  更新 train.py 中的连续特征列表（如果添加了新特征）")
    print("  重新训练模型")


if __name__ == '__main__':
    main()
