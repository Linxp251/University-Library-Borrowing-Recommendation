# -*- coding: utf-8 -*-
"""
用户画像分析模块
分析每个用户的借阅行为特征，识别用户类型
"""

import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import pickle
from tqdm import tqdm


class UserProfiler:
    """用户画像分析器"""
    
    def __init__(self):
        self.user_profiles = {}
        self.user_types = {}
        
    def analyze_all_users(self, interactions_df, items_df):
        """
        分析所有用户的借阅行为
        
        返回：用户画像字典
        """
        print("\n" + "=" * 60)
        print("开始用户画像分析")
        print("=" * 60)
        
        all_users = interactions_df['user_id'].unique()
        
        for user_id in tqdm(all_users, desc="分析用户行为"):
            profile = self.analyze_single_user(user_id, interactions_df, items_df)
            self.user_profiles[user_id] = profile
            
        # 识别用户类型
        print("\n识别用户类型...")
        for user_id in tqdm(all_users, desc="用户分类"):
            user_type = self.identify_user_type(self.user_profiles[user_id])
            self.user_types[user_id] = user_type
        
        # 统计用户类型分布
        self.print_statistics()
        
        print(f"\n✅ 用户画像分析完成：共分析了 {len(self.user_profiles)} 个用户")
        
        return self.user_profiles, self.user_types
    
    def analyze_single_user(self, user_id, interactions_df, items_df):
        """分析单个用户的详细特征"""
        
        # 获取用户的所有借阅记录
        user_records = interactions_df[interactions_df['user_id'] == user_id].sort_values('timestamp')
        
        if len(user_records) == 0:
            return self._default_profile()
        
        profile = {}
        
        # ========== 基础统计 ==========
        profile['total_borrows'] = len(user_records)
        profile['unique_books'] = user_records['book_id'].nunique()
        profile['avg_renew'] = user_records['续借次数'].mean()
        profile['total_renews'] = user_records['续借次数'].sum()
        
        # ========== 复借行为分析 ==========
        book_borrow_counts = user_records['book_id'].value_counts()
        profile['reborrow_rate'] = len(book_borrow_counts[book_borrow_counts > 1]) / len(book_borrow_counts)
        profile['max_reborrow_times'] = book_borrow_counts.max()
        profile['reborrow_books'] = book_borrow_counts[book_borrow_counts > 1].to_dict()
        
        # 高频复借的书（借阅3次以上）
        profile['high_frequency_books'] = book_borrow_counts[book_borrow_counts >= 3].index.tolist()
        
        # ========== 分类偏好分析 ==========
        category1_counts = user_records['一级分类'].value_counts()
        category2_counts = user_records['二级分类'].value_counts()
        
        profile['category1_distribution'] = category1_counts.to_dict()
        profile['category2_distribution'] = category2_counts.to_dict()
        
        # 类别集中度（熵）
        cat1_probs = category1_counts / category1_counts.sum()
        profile['category1_entropy'] = -sum(cat1_probs * np.log2(cat1_probs + 1e-10))
        
        # 主要偏好类别
        profile['primary_category1'] = category1_counts.index[0] if len(category1_counts) > 0 else None
        profile['primary_category2'] = category2_counts.index[0] if len(category2_counts) > 0 else None
        
        # 类别专注度（最常见类别占比）
        profile['category_focus'] = category1_counts.iloc[0] / len(user_records) if len(category1_counts) > 0 else 0
        
        # ========== 系列书追踪分析 ==========
        # 检测是否在追系列书（同一作者或同一丛书）
        author_counts = user_records['作者'].value_counts()
        profile['series_tracking'] = {}
        
        for author, count in author_counts.items():
            if count >= 2:  # 同一作者至少2本
                author_books = user_records[user_records['作者'] == author]['book_id'].tolist()
                profile['series_tracking'][author] = {
                    'count': count,
                    'books': author_books
                }
        
        profile['has_series_tracking'] = len(profile['series_tracking']) > 0
        
        # ========== 探索行为分析 ==========
        # 新书探索倾向（借阅较新的书的比例）
        # 借阅多样性
        profile['diversity_score'] = profile['unique_books'] / profile['total_borrows']
        
        # 类别探索（尝试不同类别的程度）
        profile['category_exploration'] = len(category1_counts) / profile['total_borrows']
        
        # ========== 时间模式分析 ==========
        if len(user_records) > 1:
            # 借阅间隔
            timestamps = user_records['timestamp'].values
            intervals = np.diff(timestamps) / 86400  # 转为天
            profile['avg_interval'] = intervals.mean()
            profile['interval_std'] = intervals.std()
            
            # 借阅频率稳定性
            profile['reading_regularity'] = 1 / (profile['interval_std'] + 1) if profile['interval_std'] > 0 else 1
        else:
            profile['avg_interval'] = 0
            profile['interval_std'] = 0
            profile['reading_regularity'] = 0
        
        # ========== 最近借阅趋势 ==========
        recent_count = max(5, int(len(user_records) * 0.2))  # 最近20%或至少5条
        recent_records = user_records.tail(recent_count)
        
        # 最近的类别偏好
        recent_cat2 = recent_records['二级分类'].value_counts()
        profile['recent_categories'] = recent_cat2.head(3).index.tolist()
        
        # 最近的作者偏好
        recent_authors = recent_records['作者'].value_counts()
        profile['recent_authors'] = recent_authors.head(3).index.tolist()
        
        # 最近是否有重复借阅
        recent_books = recent_records['book_id'].tolist()
        profile['recent_has_reborrow'] = len(recent_books) != len(set(recent_books))
        
        return profile
    
    def identify_user_type(self, profile):
        """
        识别用户类型
        
        类型包括：
        1. 复借型 (Reborrower)：经常重复借阅同一本书
        2. 系列追踪型 (Series Tracker)：追踪特定作者或系列
        3. 专注型 (Focused)：只读特定类别
        4. 探索型 (Explorer)：喜欢尝试不同类别和新书
        5. 混合型 (Mixed)：以上特征的组合
        """
        
        scores = {
            'reborrower': 0,
            'series_tracker': 0,
            'focused': 0,
            'explorer': 0
        }
        
        # ========== 复借型评分 ==========
        if profile['reborrow_rate'] > 0.3:
            scores['reborrower'] += 3
        if profile['max_reborrow_times'] >= 3:
            scores['reborrower'] += 2
        if len(profile['high_frequency_books']) > 0:
            scores['reborrower'] += 2
        if profile['recent_has_reborrow']:
            scores['reborrower'] += 1
        
        # ========== 系列追踪型评分 ==========
        if profile['has_series_tracking']:
            scores['series_tracker'] += 3
            # 有多个追踪的系列
            if len(profile['series_tracking']) >= 2:
                scores['series_tracker'] += 2
        
        # ========== 专注型评分 ==========
        if profile['category_focus'] > 0.6:
            scores['focused'] += 3
        if profile['category1_entropy'] < 1.5:
            scores['focused'] += 2
        if profile['category_exploration'] < 0.3:
            scores['focused'] += 1
        
        # ========== 探索型评分 ==========
        if profile['diversity_score'] > 0.7:
            scores['explorer'] += 3
        if profile['category_exploration'] > 0.5:
            scores['explorer'] += 2
        if len(profile['category1_distribution']) >= 3:
            scores['explorer'] += 1
        if profile['reborrow_rate'] < 0.2:
            scores['explorer'] += 1
        
        # ========== 确定主要类型 ==========
        max_score = max(scores.values())
        
        if max_score == 0:
            return 'casual'  # 随机型（借阅太少，模式不明显）
        
        # 找出得分最高的类型
        primary_types = [k for k, v in scores.items() if v == max_score]
        
        if len(primary_types) == 1:
            return primary_types[0]
        else:
            # 混合型，返回得分最高的几个类型
            return 'mixed_' + '_'.join(sorted(primary_types))
    
    def _default_profile(self):
        """默认画像（无借阅记录）"""
        return {
            'total_borrows': 0,
            'unique_books': 0,
            'avg_renew': 0,
            'total_renews': 0,
            'reborrow_rate': 0,
            'max_reborrow_times': 0,
            'reborrow_books': {},
            'high_frequency_books': [],
            'category1_distribution': {},
            'category2_distribution': {},
            'category1_entropy': 0,
            'primary_category1': None,
            'primary_category2': None,
            'category_focus': 0,
            'series_tracking': {},
            'has_series_tracking': False,
            'diversity_score': 0,
            'category_exploration': 0,
            'avg_interval': 0,
            'interval_std': 0,
            'reading_regularity': 0,
            'recent_categories': [],
            'recent_authors': [],
            'recent_has_reborrow': False
        }
    
    def print_statistics(self):
        """打印用户类型统计"""
        print("\n" + "=" * 60)
        print("用户类型分布")
        print("=" * 60)
        
        type_counts = Counter(self.user_types.values())
        total_users = len(self.user_types)
        
        # 定义类型的中文名称
        type_names = {
            'reborrower': '复借型',
            'series_tracker': '系列追踪型',
            'focused': '专注型',
            'explorer': '探索型',
            'casual': '随机型'
        }
        
        for user_type, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
            # 处理混合型
            if user_type.startswith('mixed_'):
                display_name = f"混合型({user_type.replace('mixed_', '')})"
            else:
                display_name = type_names.get(user_type, user_type)
            
            percentage = count / total_users * 100
            print(f"  {display_name:20s}: {count:4d} 人 ({percentage:5.1f}%)")
        
        print(f"\n  总用户数: {total_users}")
    
    def save_profiles(self, output_path='processed_data/user_profiles.pkl'):
        """保存用户画像"""
        with open(output_path, 'wb') as f:
            pickle.dump({
                'profiles': self.user_profiles,
                'types': self.user_types
            }, f)
        print(f"\n✓ 用户画像已保存到: {output_path}")
    
    def get_user_summary(self, user_id):
        """获取单个用户的画像摘要"""
        if user_id not in self.user_profiles:
            return None
        
        profile = self.user_profiles[user_id]
        user_type = self.user_types[user_id]
        
        summary = {
            'user_id': user_id,
            'type': user_type,
            'total_borrows': profile['total_borrows'],
            'unique_books': profile['unique_books'],
            'reborrow_rate': profile['reborrow_rate'],
            'primary_category': profile['primary_category2'],
            'diversity': profile['diversity_score'],
            'series_tracking': profile['has_series_tracking']
        }
        
        return summary


def main():
    """
    主函数
    
    注意：此脚本分析 processed_data/interactions.csv 中的所有用户
    该文件由 preprocess.py 从 inter_merged_enriched.csv 生成
    确保已运行最新的预处理步骤以包含所有训练集用户
    """
    print("\n" + "=" * 80)
    print(" " * 25 + "用户画像分析系统")
    print("=" * 80)
    
    # 加载数据（从预处理后的数据加载，包含训练集的所有用户）
    print("\n加载数据...")
    print("⚠️  注意：分析的是训练集中的所有用户（来自 inter_merged_enriched.csv）")
    interactions_df = pd.read_csv('processed_data/interactions.csv')
    items_df = pd.read_csv('processed_data/items.csv')
    print(f"  交互记录: {len(interactions_df)} 条")
    print(f"  用户数量: {interactions_df['user_id'].nunique()} 个")
    print(f"  图书数据: {len(items_df)} 本")
    
    # 创建分析器
    profiler = UserProfiler()
    
    # 分析所有用户
    profiles, types = profiler.analyze_all_users(interactions_df, items_df)
    
    # 保存结果
    profiler.save_profiles()
    
    # 展示几个示例
    print("\n" + "=" * 60)
    print("用户画像示例")
    print("=" * 60)
    
    sample_users = list(types.keys())[:5]
    for user_id in sample_users:
        summary = profiler.get_user_summary(user_id)
        print(f"\n用户 {user_id}:")
        print(f"  类型: {summary['type']}")
        print(f"  总借阅: {summary['total_borrows']} 本")
        print(f"  不同书籍: {summary['unique_books']} 本")
        print(f"  复借率: {summary['reborrow_rate']:.2%}")
        print(f"  主要类别: {summary['primary_category']}")
        print(f"  多样性: {summary['diversity']:.2f}")
        print(f"  追系列: {'是' if summary['series_tracking'] else '否'}")
    
    print("\n" + "=" * 80)
    print("✓ 用户画像分析完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()

