# -*- coding: utf-8 -*-
"""
高级特征工程模块
包含时序特征、协同信号、负样本优化等
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from datetime import datetime


class TemporalFeatureExtractor:
    """时序特征提取器"""
    
    def __init__(self, inter_df):
        self.inter_df = inter_df
        self.current_max_time = inter_df['timestamp'].max()
    
    def extract_semester_features(self):
        """提取学期周期特征"""
        print("提取学期周期特征...")
        
        # 转换为datetime
        if 'datetime' not in self.inter_df.columns:
            self.inter_df['datetime'] = pd.to_datetime(self.inter_df['timestamp'], unit='s')
        
        # 学期开始（9月、2-3月）
        self.inter_df['is_semester_start'] = self.inter_df['datetime'].dt.month.isin([2, 3, 9]).astype(int)
        
        # 考试期（1月、6-7月）
        self.inter_df['is_exam_period'] = self.inter_df['datetime'].dt.month.isin([1, 6, 7]).astype(int)
        
        # 星期几
        self.inter_df['weekday'] = self.inter_df['datetime'].dt.dayofweek
        
        # 是否周末
        self.inter_df['is_weekend'] = (self.inter_df['weekday'] >= 5).astype(int)
        
        return self
    
    def extract_recent_activity(self, user_ids=None):
        """提取用户最近活跃度特征"""
        print("提取用户最近活跃度...")
        
        if user_ids is None:
            user_ids = self.inter_df['user_id'].unique()
        
        user_recent_activity = {}
        
        for user_id in tqdm(user_ids, desc="  最近活跃度"):
            user_data = self.inter_df[self.inter_df['user_id'] == user_id].sort_values('timestamp')
            
            if len(user_data) == 0:
                user_recent_activity[user_id] = {
                    'recent_30d_borrows': 0,
                    'recent_7d_borrows': 0,
                    'days_since_last_borrow': 999,
                    'borrow_acceleration': 0,
                    'recent_diversity': 0
                }
                continue
            
            # 最近30天借阅数
            recent_30d = user_data[self.current_max_time - user_data['timestamp'] <= 30*86400]
            recent_30d_count = len(recent_30d)
            
            # 最近7天借阅数
            recent_7d = user_data[self.current_max_time - user_data['timestamp'] <= 7*86400]
            recent_7d_count = len(recent_7d)
            
            # 距上次借阅天数
            days_since_last = (self.current_max_time - user_data.iloc[-1]['timestamp']) / 86400
            
            # 借阅加速度（最近趋势）
            if len(user_data) >= 3:
                recent_intervals = user_data['timestamp'].diff().tail(3).dropna() / 86400
                acceleration = -recent_intervals.diff().mean() if len(recent_intervals) > 1 else 0
            else:
                acceleration = 0
            
            # 最近借阅多样性
            recent_diversity = len(recent_30d['一级分类'].unique()) if len(recent_30d) > 0 else 0
            
            user_recent_activity[user_id] = {
                'recent_30d_borrows': recent_30d_count,
                'recent_7d_borrows': recent_7d_count,
                'days_since_last_borrow': days_since_last,
                'borrow_acceleration': acceleration,
                'recent_diversity': recent_diversity
            }
        
        return user_recent_activity


class CollaborativeFeatureExtractor:
    """协同特征提取器"""
    
    def __init__(self, inter_df, items_df):
        self.inter_df = inter_df
        self.items_df = items_df
    
    def compute_dept_similarity(self):
        """计算同专业用户相似度"""
        print("计算同专业相似度...")
        
        dept_similarity = {}
        
        # 按专业分组
        for dept, group in tqdm(self.inter_df.groupby('DEPT'), desc="  专业相似度"):
            users = group['user_id'].unique()
            
            # 构建用户-图书矩阵
            user_books = {}
            for user_id in users:
                user_books[user_id] = set(group[group['user_id'] == user_id]['book_id'])
            
            # 计算每个用户与同专业其他用户的平均相似度
            for user_id in users:
                similarities = []
                user_set = user_books[user_id]
                
                for other_user in users:
                    if other_user == user_id:
                        continue
                    other_set = user_books[other_user]
                    
                    # Jaccard相似度
                    if len(user_set | other_set) > 0:
                        jaccard = len(user_set & other_set) / len(user_set | other_set)
                        similarities.append(jaccard)
                
                dept_similarity[(user_id, dept)] = np.mean(similarities) if similarities else 0.0
        
        return dept_similarity
    
    def compute_dept_book_popularity(self):
        """计算图书在各专业的流行度"""
        print("计算专业级图书流行度...")
        
        dept_book_pop = {}
        
        for (dept, book_id), count in tqdm(
            self.inter_df.groupby(['DEPT', 'book_id']).size().items(),
            desc="  专业流行度"
        ):
            dept_book_pop[(dept, book_id)] = count
        
        return dept_book_pop
    
    def compute_item_cf_scores(self, top_k=20):
        """计算item-item协同过滤得分"""
        print("计算item-item协同过滤...")
        
        # 构建共现矩阵
        user_books = self.inter_df.groupby('user_id')['book_id'].apply(list).to_dict()
        
        book_cooccur = defaultdict(lambda: defaultdict(int))
        book_count = defaultdict(int)
        
        for user_id, books in tqdm(user_books.items(), desc="  构建共现矩阵"):
            books = list(set(books))  # 去重
            for i, book1 in enumerate(books):
                book_count[book1] += 1
                for book2 in books[i+1:]:
                    book_cooccur[book1][book2] += 1
                    book_cooccur[book2][book1] += 1
        
        # 计算相似度（Jaccard）
        book_similarity = {}
        
        for book1 in tqdm(book_cooccur.keys(), desc="  计算相似度"):
            similarities = []
            for book2, cooccur_count in book_cooccur[book1].items():
                union_count = book_count[book1] + book_count[book2] - cooccur_count
                if union_count > 0:
                    sim = cooccur_count / union_count
                    similarities.append((book2, sim))
            
            # 保留top-k
            similarities.sort(key=lambda x: x[1], reverse=True)
            book_similarity[book1] = dict(similarities[:top_k])
        
        return book_similarity


class NegativeSampler:
    """高级负样本采样器"""
    
    def __init__(self, inter_df, items_df, encoders):
        self.inter_df = inter_df
        self.items_df = items_df
        self.encoders = encoders
    
    def sample_hard_negatives(self, user_id, user_history, neg_count, strategy='mixed'):
        """
        采样硬负样本
        
        strategy:
        - 'mixed': 混合策略（30%同类别 + 20%热门 + 50%随机）
        - 'same_category': 同类别负样本
        - 'popular': 热门负样本
        - 'random': 随机负样本
        """
        all_books = set(self.items_df['book_id'])
        borrowed_books = set(user_history['book_id'])
        available_books = list(all_books - borrowed_books)
        
        if len(available_books) == 0:
            return []
        
        if strategy == 'random':
            return np.random.choice(available_books, min(neg_count, len(available_books)), replace=False).tolist()
        
        negatives = []
        
        if strategy in ['mixed', 'same_category']:
            # 硬负样本1：同类别但未借
            user_cats = user_history['一级分类'].value_counts().index[:3].tolist()
            same_cat_books = self.items_df[
                (self.items_df['一级分类'].isin(user_cats)) &
                (self.items_df['book_id'].isin(available_books))
            ]['book_id'].tolist()
            
            if strategy == 'same_category':
                n_same = min(neg_count, len(same_cat_books))
                return np.random.choice(same_cat_books, n_same, replace=False).tolist() if n_same > 0 else []
            
            n_same = min(int(0.3 * neg_count), len(same_cat_books))
            if n_same > 0:
                negatives.extend(np.random.choice(same_cat_books, n_same, replace=False))
        
        if strategy in ['mixed', 'popular']:
            # 硬负样本2：热门但未借
            book_popularity = self.encoders.get('book_borrow_count', {})
            popular_books = sorted(book_popularity.items(), key=lambda x: x[1], reverse=True)
            popular_not_borrowed = [b for b, _ in popular_books if b in available_books][:100]
            
            if strategy == 'popular':
                n_pop = min(neg_count, len(popular_not_borrowed))
                return popular_not_borrowed[:n_pop]
            
            n_pop = min(int(0.2 * neg_count), len(popular_not_borrowed))
            if n_pop > 0:
                negatives.extend(np.random.choice(popular_not_borrowed, n_pop, replace=False))
        
        # 补充随机负样本
        remaining = neg_count - len(negatives)
        if remaining > 0:
            remaining_books = list(set(available_books) - set(negatives))
            if len(remaining_books) > 0:
                n_random = min(remaining, len(remaining_books))
                negatives.extend(np.random.choice(remaining_books, n_random, replace=False))
        
        return negatives[:neg_count]
    
    def get_dynamic_neg_ratio(self, user_borrow_count):
        """根据用户活跃度返回负样本比例"""
        if user_borrow_count < 5:
            return 1.0  # 1:1
        elif user_borrow_count < 20:
            return 1.5  # 1:1.5
        else:
            return 2.0  # 1:2


def add_temporal_features_to_samples(samples_df, temporal_features):
    """将时序特征添加到样本中"""
    print("添加时序特征到样本...")
    
    for user_id, features in tqdm(temporal_features.items(), desc="  注入特征"):
        mask = samples_df['user_id'] == user_id
        for feat_name, feat_value in features.items():
            samples_df.loc[mask, feat_name] = feat_value
    
    return samples_df


def add_collaborative_features_to_samples(samples_df, dept_similarity, dept_book_pop, cf_scores, encoders):
    """将协同特征添加到样本中"""
    print("添加协同特征到样本...")
    
    # 专业相似度
    samples_df['dept_similarity'] = 0.0
    for (user_id, dept), sim in tqdm(dept_similarity.items(), desc="  专业相似度"):
        mask = (samples_df['user_id'] == user_id) & (samples_df['dept'] == dept)
        samples_df.loc[mask, 'dept_similarity'] = sim
    
    # 专业流行度
    samples_df['dept_book_popularity'] = 0
    for (dept, book_id), pop in tqdm(dept_book_pop.items(), desc="  专业流行度"):
        mask = (samples_df['dept'] == dept) & (samples_df['book_id'] == book_id)
        samples_df.loc[mask, 'dept_book_popularity'] = pop
    
    # CF得分
    samples_df['cf_score'] = 0.0
    user_history = encoders.get('user_history', {})
    
    for idx, row in tqdm(samples_df.iterrows(), total=len(samples_df), desc="  CF得分"):
        user_id = row['user_id']
        book_id = row['book_id']
        
        if user_id not in user_history:
            continue
        
        borrowed_books = user_history[user_id]
        cf_score = 0.0
        
        for borrowed_book in borrowed_books:
            if borrowed_book in cf_scores and book_id in cf_scores[borrowed_book]:
                cf_score = max(cf_score, cf_scores[borrowed_book][book_id])
        
        samples_df.at[idx, 'cf_score'] = cf_score
    
    return samples_df
