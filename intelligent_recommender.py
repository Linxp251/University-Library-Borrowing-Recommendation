# -*- coding: utf-8 -*-
"""
基于用户画像的智能推荐系统
根据用户类型采用不同的推荐策略
"""

import pandas as pd
import numpy as np
import pickle
import torch
from collections import defaultdict
from tqdm import tqdm


class IntelligentRecommender:
    """智能推荐器 - 基于用户画像的个性化推荐"""
    
    def __init__(self, model, encoders, norm_params, user_profiles, user_types,
                 items_df, interactions_df, user_history, text_features=None):
        """
        初始化推荐器
        
        参数:
        - model: 训练好的DeepFM模型
        - encoders: 特征编码器
        - norm_params: 归一化参数
        - user_profiles: 用户画像字典
        - user_types: 用户类型字典
        - items_df: 图书数据
        - interactions_df: 交互数据
        - user_history: 用户历史
        - text_features: 文本特征（可选）
        """
        self.model = model
        self.encoders = encoders
        self.norm_params = norm_params
        self.user_profiles = user_profiles
        self.user_types = user_types
        self.items_df = items_df
        self.interactions_df = interactions_df
        self.user_history = user_history
        self.text_features = text_features
        
        # 预处理：构建辅助数据结构
        self._build_auxiliary_structures()
    
    def _build_auxiliary_structures(self):
        """构建辅助数据结构"""
        print("构建辅助数据结构...")
        
        # 按类别索引图书
        self.books_by_category2 = defaultdict(list)
        for _, row in self.items_df.iterrows():
            self.books_by_category2[row['二级分类']].append(row['book_id'])
        
        # 按作者索引图书
        self.books_by_author = defaultdict(list)
        for _, row in self.items_df.iterrows():
            self.books_by_author[row['作者']].append(row['book_id'])
        
        # 新书集合
        if 'new_books' in self.encoders:
            self.new_books = set(self.encoders['new_books'])
        else:
            # 从interactions推断
            borrowed_books = set(self.interactions_df['book_id'].unique())
            all_books = set(self.items_df['book_id'].unique())
            self.new_books = all_books - borrowed_books
        
        print(f"  类别数: {len(self.books_by_category2)}")
        print(f"  作者数: {len(self.books_by_author)}")
        print(f"  新书数: {len(self.new_books)}")
    
    def recommend_for_user(self, user_id):
        """
        为单个用户生成推荐
        
        返回: (推荐的book_id, 推荐原因, 候选来源)
        """
        # 获取用户画像和类型
        profile = self.user_profiles.get(user_id, {})
        user_type = self.user_types.get(user_id, 'casual')
        
        # 根据用户类型选择推荐策略
        if user_type == 'reborrower' or user_type.startswith('mixed_reborrower'):
            return self._recommend_for_reborrower(user_id, profile)
        
        elif user_type == 'series_tracker' or user_type.startswith('mixed_series'):
            return self._recommend_for_series_tracker(user_id, profile)
        
        elif user_type == 'focused':
            return self._recommend_for_focused(user_id, profile)
        
        elif user_type == 'explorer':
            return self._recommend_for_explorer(user_id, profile)
        
        else:
            # 混合型或随机型，使用综合策略
            return self._recommend_综合策略(user_id, profile)
    
    def _recommend_for_reborrower(self, user_id, profile):
        """复借型用户推荐策略（优化版：增加候选数量，平衡权重）"""
        candidates = []
        
        # 策略1：推荐高频复借的书（60%权重，增加数量）
        if len(profile['high_frequency_books']) > 0:
            for book_id in profile['high_frequency_books'][:10]:  # 5 → 10
                reborrow_count = profile["reborrow_books"].get(book_id, 0)
                candidates.append({
                    'book_id': book_id,
                    'reason': f'您已借阅{reborrow_count}次，继续推荐',
                    'source': 'high_frequency_reborrow',
                    'weight': 0.60  # 0.8 → 0.60（降低过拟合）
                })
        
        # 策略2：推荐最近复借的书（25%权重，增加数量）
        if profile.get('recent_has_reborrow'):
            recent_records = self.interactions_df[
                self.interactions_df['user_id'] == user_id
            ].tail(20)  # 10 → 20
            recent_reborrow = recent_records[
                recent_records['book_id'].duplicated(keep='last')
            ]['book_id'].unique()
            
            for book_id in recent_reborrow[:8]:  # 3 → 8
                if book_id not in [c['book_id'] for c in candidates]:
                    candidates.append({
                        'book_id': book_id,
                        'reason': '您最近重复借阅此书',
                        'source': 'recent_reborrow',
                        'weight': 0.25  # 0.15 → 0.25
                    })
        
        # 策略3：推荐同类别的高复借率书籍（10%权重，增加数量）
        primary_cat = profile.get('primary_category2')
        if primary_cat and primary_cat in self.books_by_category2:
            cat_books = self.books_by_category2[primary_cat]
            book_borrow_counts = self.encoders.get('book_borrow_count', {})
            read_books = set(self.user_history.get(user_id, []))
            unread_cat_books = [bid for bid in cat_books if bid not in read_books]
            
            popular_in_cat = sorted(
                [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_cat_books],
                key=lambda x: x[1],
                reverse=True
            )[:8]  # 3 → 8
            
            for book_id, _ in popular_in_cat:
                if book_id not in [c['book_id'] for c in candidates]:
                    candidates.append({
                        'book_id': book_id,
                        'reason': f'{primary_cat}类别推荐',
                        'source': 'category_match',
                        'weight': 0.10  # 0.05 → 0.10
                    })
        
        # 策略4：新增 - 推荐同一作者的书（5%权重）
        primary_authors = profile.get('primary_authors', [])
        if len(primary_authors) > 0:
            read_books = set(self.user_history.get(user_id, []))
            for author in primary_authors[:2]:
                if author in self.books_by_author:
                    author_books = self.books_by_author[author]
                    unread_author_books = [bid for bid in author_books if bid not in read_books]
                    for book_id in unread_author_books[:5]:
                        if book_id not in [c['book_id'] for c in candidates]:
                            candidates.append({
                                'book_id': book_id,
                                'reason': f'您喜欢的作者"{author}"',
                                'source': 'author_match',
                                'weight': 0.05
                            })
        
        return self._select_best_from_candidates(user_id, candidates)
    
    def _recommend_for_series_tracker(self, user_id, profile):
        """系列追踪型用户推荐策略"""
        candidates = []
        
        # 策略1：推荐追踪作者的未读新书（70%权重）
        for author, info in profile['series_tracking'].items():
            if author in self.books_by_author:
                author_books = self.books_by_author[author]
                read_books = set(info['books'])
                unread_books = [bid for bid in author_books if bid not in read_books]
                
                # 优先推荐新书
                unread_new_books = [bid for bid in unread_books if bid in self.new_books]
                
                for book_id in (unread_new_books + unread_books)[:3]:
                    candidates.append({
                        'book_id': book_id,
                        'reason': f'您追踪的作者"{author}"的系列作品',
                        'source': 'series_continuation',
                        'weight': 0.7
                    })
        
        # 策略2：推荐最近关注作者的书（20%权重）
        recent_authors = profile.get('recent_authors', [])
        for author in recent_authors[:2]:
            if author in self.books_by_author:
                author_books = self.books_by_author[author]
                read_books = set(self.user_history.get(user_id, []))
                unread_books = [bid for bid in author_books if bid not in read_books]
                
                for book_id in unread_books[:2]:
                    if book_id not in [c['book_id'] for c in candidates]:
                        candidates.append({
                            'book_id': book_id,
                            'reason': f'您最近关注的作者"{author}"',
                            'source': 'recent_author',
                            'weight': 0.2
                        })
        
        # 策略3：推荐相似用户喜欢的系列（10%权重）
        # （简化实现：推荐同类别的高分书籍）
        primary_cat = profile.get('primary_category2')
        if primary_cat:
            candidates.extend(
                self._get_category_recommendations(user_id, primary_cat, limit=2, weight=0.1)
            )
        
        return self._select_best_from_candidates(user_id, candidates)
    
    def _recommend_for_focused(self, user_id, profile):
        """专注型用户推荐策略（深度优化版：复借检查+平衡探索）"""
        candidates = []
        
        # 先检查是否有复借倾向
        reborrow_books = profile.get('reborrow_books', {})
        total_borrows = profile.get('total_borrows', 1)
        
        primary_cat2 = profile.get('primary_category2')
        primary_cat1 = profile.get('primary_category1')
        
        # 专注型用户也可能有复借倾向
        if len(reborrow_books) >= 2:
            # 专注型+明显复借：55%复借 + 30%专注类别 + 15%新书
            sorted_reborrow = sorted(reborrow_books.items(), 
                                    key=lambda x: x[1], reverse=True)
            for book_id, count in sorted_reborrow[:12]:
                candidates.append({
                    'book_id': book_id,
                    'reason': f'您已借阅{count}次（专注领域）',
                    'source': 'reborrow',
                    'weight': 0.55
                })
            
            # 专注类别推荐
            if primary_cat2:
                candidates.extend(
                    self._get_category_recommendations(
                        user_id, primary_cat2, limit=8, weight=0.30
                    )
                )
            
            # 类别新书
            if primary_cat2 and primary_cat2 in self.books_by_category2:
                cat_books = self.books_by_category2[primary_cat2]
                new_in_cat = [bid for bid in cat_books if bid in self.new_books]
                read_books = set(self.user_history.get(user_id, []))
                unread_new = [bid for bid in new_in_cat if bid not in read_books]
                for book_id in unread_new[:5]:
                    candidates.append({
                        'book_id': book_id,
                        'reason': f'{primary_cat2}类别新书',
                        'source': 'category_new',
                        'weight': 0.15
                    })
            
            return self._select_best_from_candidates(user_id, candidates)
        
        elif len(reborrow_books) == 1:
            # 专注型+轻度复借：35%复借 + 40%专注类别 + 25%新书
            for book_id, count in reborrow_books.items():
                candidates.append({
                    'book_id': book_id,
                    'reason': f'您已借阅{count}次',
                    'source': 'reborrow',
                    'weight': 0.35
                })
            
            if primary_cat2:
                candidates.extend(
                    self._get_category_recommendations(
                        user_id, primary_cat2, limit=10, weight=0.40
                    )
                )
            
            if primary_cat2 and primary_cat2 in self.books_by_category2:
                cat_books = self.books_by_category2[primary_cat2]
                new_in_cat = [bid for bid in cat_books if bid in self.new_books]
                read_books = set(self.user_history.get(user_id, []))
                unread_new = [bid for bid in new_in_cat if bid not in read_books]
                for book_id in unread_new[:7]:
                    candidates.append({
                        'book_id': book_id,
                        'reason': f'{primary_cat2}类别新书',
                        'source': 'category_new',
                        'weight': 0.25
                    })
            
            return self._select_best_from_candidates(user_id, candidates)
        
        # 纯专注型（无复借）：原有逻辑
        
        # 策略1：推荐主要二级类别的未读书（50%权重，增加数量）
        if primary_cat2:
            cat_candidates = self._get_category_recommendations(
                user_id, primary_cat2, limit=10, weight=0.50  # 5→10, 0.6→0.50
            )
            candidates.extend(cat_candidates)
        
        # 策略2：推荐该类别的新书（25%权重，增加数量）
        if primary_cat2 and primary_cat2 in self.books_by_category2:
            cat_books = self.books_by_category2[primary_cat2]
            new_in_cat = [bid for bid in cat_books if bid in self.new_books]
            read_books = set(self.user_history.get(user_id, []))
            unread_new = [bid for bid in new_in_cat if bid not in read_books]
            
            for book_id in unread_new[:6]:  # 3 → 6
                candidates.append({
                    'book_id': book_id,
                    'reason': f'{primary_cat2}类别的新书',
                    'source': 'category_new',
                    'weight': 0.25  # 0.3 → 0.25
                })
        
        # 策略3：推荐该类别的经典书籍（15%权重，增加数量）
        if primary_cat2:
            candidates.extend(
                self._get_category_classics(user_id, primary_cat2, limit=5, weight=0.15)  # 2→5, 0.1→0.15
            )
        
        # 策略4：新增 - 推荐一级分类中的相关二级分类（10%权重）
        if primary_cat1:
            # 找到同一一级分类下的其他二级分类
            all_cat2_in_cat1 = set()
            for _, row in self.items_df.iterrows():
                if row['一级分类'] == primary_cat1 and row['二级分类'] != primary_cat2:
                    all_cat2_in_cat1.add(row['二级分类'])
            
            for other_cat2 in list(all_cat2_in_cat1)[:2]:
                if other_cat2 in self.books_by_category2:
                    other_cat_candidates = self._get_category_recommendations(
                        user_id, other_cat2, limit=3, weight=0.10
                    )
                    candidates.extend(other_cat_candidates)
        
        return self._select_best_from_candidates(user_id, candidates)
    
    def _recommend_for_explorer(self, user_id, profile):
        """探索型用户推荐策略（优化版：相关探索而非随机探索）"""
        candidates = []
        
        read_books = set(self.user_history.get(user_id, []))
        read_categories = set(profile.get('category2_distribution', {}).keys())
        
        # 先检查是否有复借
        reborrow_books = profile.get('reborrow_books', {})
        if len(reborrow_books) >= 1:
            # 探索型也有复借：25%复借 + 50%相关探索 + 25%新书
            for book_id, count in list(reborrow_books.items())[:5]:
                candidates.append({
                    'book_id': book_id,
                    'reason': f'您已借阅{count}次',
                    'source': 'reborrow',
                    'weight': 0.25
                })
        
        # 策略1：基于一级分类的相关探索（50%权重）
        # 不是随机探索，而是在用户已有一级分类下探索新的二级分类
        primary_cat1 = profile.get('primary_category1')
        if primary_cat1:
            # 找到同一一级分类下用户未读过的二级分类
            related_cat2_in_cat1 = []
            for _, row in self.items_df.iterrows():
                if row['一级分类'] == primary_cat1 and row['二级分类'] not in read_categories:
                    related_cat2_in_cat1.append(row['二级分类'])
            
            # 去重
            related_cat2_in_cat1 = list(set(related_cat2_in_cat1))[:3]
            
            for category in related_cat2_in_cat1:
                if category in self.books_by_category2:
                    cat_books = self.books_by_category2[category]
                    book_borrow_counts = self.encoders.get('book_borrow_count', {})
                    popular_books = sorted(
                        [(bid, book_borrow_counts.get(bid, 0)) for bid in cat_books],
                        key=lambda x: x[1],
                        reverse=True
                    )[:2]
                    
                    for book_id, _ in popular_books:
                        if book_id not in read_books:
                            candidates.append({
                                'book_id': book_id,
                                'reason': f'相关探索：{category}（{primary_cat1}领域）',
                                'source': 'related_exploration',
                                'weight': 0.50  # 0.4 → 0.50
                            })
        
        # 策略2：推荐用户偏好类别的新书（25%权重，更精准）
        primary_cat2 = profile.get('primary_category2')
        if primary_cat2 and primary_cat2 in self.books_by_category2:
            cat_books = self.books_by_category2[primary_cat2]
            new_in_cat = [bid for bid in cat_books if bid in self.new_books and bid not in read_books]
            for book_id in new_in_cat[:4]:  # 只推荐4本，更精准
                candidates.append({
                    'book_id': book_id,
                    'reason': f'{primary_cat2}类别新书',
                    'source': 'category_new_book',
                    'weight': 0.25  # 0.4 → 0.25，更精准
                })
        
        # 策略3：推荐最近关注类别中的未读书（20%权重）
        recent_cats = profile.get('recent_categories', [])
        for category in recent_cats[:2]:
            if category in self.books_by_category2:
                cat_books = self.books_by_category2[category]
                unread = [bid for bid in cat_books if bid not in read_books]
                for book_id in unread[:2]:
                    candidates.append({
                        'book_id': book_id,
                        'reason': f'延续最近兴趣：{category}',
                        'source': 'recent_interest',
                        'weight': 0.2
                    })
        
        return self._select_best_from_candidates(user_id, candidates)
    
    def _recommend_综合策略(self, user_id, profile):
        """综合推荐策略（深度优化版：动态权重+复借优先）"""
        candidates = []
        read_books = set(self.user_history.get(user_id, []))
        
        # 先判断是否有隐藏的复借倾向
        reborrow_books = profile.get('reborrow_books', {})
        total_borrows = profile.get('total_borrows', 1)
        reborrow_rate = len(reborrow_books) / total_borrows if total_borrows > 0 else 0
        
        # 分支1：有明显复借倾向（大幅放宽：2本或15%）
        if len(reborrow_books) >= 2 or reborrow_rate > 0.15:
            # 50%复借 + 28%类别 + 12%新书 + 10%作者
            sorted_reborrow = sorted(reborrow_books.items(), 
                                    key=lambda x: x[1], reverse=True)
            for book_id, count in sorted_reborrow[:15]:  # 12 → 15
                candidates.append({
                    'book_id': book_id,
                    'reason': f'您已借阅{count}次，强烈推荐',
                    'source': 'reborrow',
                    'weight': 0.50  # 45% → 50%
                })
            
            # 类别推荐（降低权重）
            primary_cat = profile.get('primary_category2')
            if primary_cat:
                candidates.extend(
                    self._get_category_recommendations(
                        user_id, primary_cat, limit=8, weight=0.28  # 10→8, 0.30→0.28
                    )
                )
            
            # 类别新书（降低权重）
            if primary_cat and primary_cat in self.books_by_category2:
                cat_books = self.books_by_category2[primary_cat]
                new_in_cat = [bid for bid in cat_books if bid in self.new_books and bid not in read_books]
                for book_id in new_in_cat[:4]:  # 6→4
                    candidates.append({
                        'book_id': book_id,
                        'reason': f'{primary_cat}类别新书',
                        'source': 'category_new',
                        'weight': 0.12  # 0.15→0.12
                    })
            
            # 作者匹配
            primary_authors = profile.get('primary_authors', [])
            if len(primary_authors) > 0:
                for author in primary_authors[:2]:
                    if author in self.books_by_author:
                        author_books = self.books_by_author[author]
                        unread_author = [bid for bid in author_books if bid not in read_books]
                        for book_id in unread_author[:5]:
                            if book_id not in [c['book_id'] for c in candidates]:
                                candidates.append({
                                    'book_id': book_id,
                                    'reason': f'您喜欢的作者"{author}"',
                                    'source': 'author_match',
                                    'weight': 0.10
                                })
        
        # 分支2：少量复借（1-2本或复借率10-20%）
        elif len(reborrow_books) > 0:
            # 30%复借 + 40%类别 + 20%新书 + 10%作者
            sorted_reborrow = sorted(reborrow_books.items(), 
                                    key=lambda x: x[1], reverse=True)
            for book_id, count in sorted_reborrow[:8]:
                candidates.append({
                    'book_id': book_id,
                    'reason': f'您已借阅{count}次',
                    'source': 'reborrow',
                    'weight': 0.30
                })
            
            primary_cat = profile.get('primary_category2')
            if primary_cat:
                candidates.extend(
                    self._get_category_recommendations(
                        user_id, primary_cat, limit=12, weight=0.40
                    )
                )
                
                # 类别新书
                if primary_cat in self.books_by_category2:
                    cat_books = self.books_by_category2[primary_cat]
                    new_in_cat = [bid for bid in cat_books if bid in self.new_books and bid not in read_books]
                    for book_id in new_in_cat[:7]:
                        candidates.append({
                            'book_id': book_id,
                            'reason': f'{primary_cat}类别新书',
                            'source': 'category_new',
                            'weight': 0.20
                        })
            
            # 作者匹配
            primary_authors = profile.get('primary_authors', [])
            if len(primary_authors) > 0:
                for author in primary_authors[:2]:
                    if author in self.books_by_author:
                        author_books = self.books_by_author[author]
                        unread_author = [bid for bid in author_books if bid not in read_books]
                        for book_id in unread_author[:4]:
                            if book_id not in [c['book_id'] for c in candidates]:
                                candidates.append({
                                    'book_id': book_id,
                                    'reason': f'您喜欢的作者"{author}"',
                                    'source': 'author_match',
                                    'weight': 0.10
                                })
        
        # 分支3：无复借历史
        else:
            # 50%类别 + 30%新书 + 15%作者 + 5%个性化热门
            primary_cat = profile.get('primary_category2')
            if primary_cat:
                candidates.extend(
                    self._get_category_recommendations(
                        user_id, primary_cat, limit=15, weight=0.50
                    )
                )
                
                # 类别新书
                if primary_cat in self.books_by_category2:
                    cat_books = self.books_by_category2[primary_cat]
                    new_in_cat = [bid for bid in cat_books if bid in self.new_books and bid not in read_books]
                    for book_id in new_in_cat[:10]:
                        candidates.append({
                            'book_id': book_id,
                            'reason': f'{primary_cat}类别新书',
                            'source': 'category_new',
                            'weight': 0.30
                        })
            
            # 作者匹配
            primary_authors = profile.get('primary_authors', [])
            if len(primary_authors) > 0:
                for author in primary_authors[:3]:
                    if author in self.books_by_author:
                        author_books = self.books_by_author[author]
                        unread_author = [bid for bid in author_books if bid not in read_books]
                        for book_id in unread_author[:5]:
                            if book_id not in [c['book_id'] for c in candidates]:
                                candidates.append({
                                    'book_id': book_id,
                                    'reason': f'您喜欢的作者"{author}"',
                                    'source': 'author_match',
                                    'weight': 0.15
                                })
            
            # 只对极低活跃用户推热门（且是类别热门，不是全局热门）
            if total_borrows < 5 and primary_cat and primary_cat in self.books_by_category2:
                cat_books = self.books_by_category2[primary_cat]
                book_borrow_counts = self.encoders.get('book_borrow_count', {})
                cat_popular = sorted(
                    [(bid, book_borrow_counts.get(bid, 0)) for bid in cat_books],
                    key=lambda x: x[1],
                    reverse=True
                )[:10]
                
                for book_id, _ in cat_popular:
                    if book_id not in read_books and book_id not in [c['book_id'] for c in candidates]:
                        candidates.append({
                            'book_id': book_id,
                            'reason': f'{primary_cat}类别热门',
                            'source': 'category_popular',
                            'weight': 0.05
                        })
        
        return self._select_best_from_candidates(user_id, candidates)
    
    def _get_category_recommendations(self, user_id, category, limit=3, weight=0.5):
        """获取某个类别的推荐"""
        candidates = []
        
        if category not in self.books_by_category2:
            return candidates
        
        cat_books = self.books_by_category2[category]
        read_books = set(self.user_history.get(user_id, []))
        unread = [bid for bid in cat_books if bid not in read_books]
        
        # 按热度排序
        book_borrow_counts = self.encoders.get('book_borrow_count', {})
        unread_sorted = sorted(
            [(bid, book_borrow_counts.get(bid, 0)) for bid in unread],
            key=lambda x: x[1],
            reverse=True
        )
        
        for book_id, _ in unread_sorted[:limit]:
            candidates.append({
                'book_id': book_id,
                'reason': f'{category}类别推荐',
                'source': 'category_match',
                'weight': weight
            })
        
        return candidates
    
    def _get_category_classics(self, user_id, category, limit=2, weight=0.1):
        """获取某个类别的经典书籍"""
        candidates = []
        
        if category not in self.books_by_category2:
            return candidates
        
        cat_books = self.books_by_category2[category]
        read_books = set(self.user_history.get(user_id, []))
        
        # 找到高借阅率的书
        book_borrow_counts = self.encoders.get('book_borrow_count', {})
        classics = sorted(
            [(bid, book_borrow_counts.get(bid, 0)) for bid in cat_books],
            key=lambda x: x[1],
            reverse=True
        )
        
        unread_classics = [(bid, cnt) for bid, cnt in classics if bid not in read_books]
        
        for book_id, _ in unread_classics[:limit]:
            candidates.append({
                'book_id': book_id,
                'reason': f'{category}类别经典',
                'source': 'category_classic',
                'weight': weight
            })
        
        return candidates
    
    def _select_best_from_candidates(self, user_id, candidates):
        """从候选中选择最佳推荐（优化版：确定性选择最高权重）"""
        
        if len(candidates) == 0:
            # 降级：推荐热门书
            return self._fallback_recommendation(user_id)
        
        # 确定性选择最高权重的候选（不再随机）
        # 这确保高权重候选不会被低权重替换
        candidates_sorted = sorted(candidates, key=lambda x: x['weight'], reverse=True)
        selected = candidates_sorted[0]
        
        return selected['book_id'], selected['reason'], selected['source']
    
    def _fallback_recommendation(self, user_id):
        """降级推荐策略"""
        # 推荐全局热门书
        book_borrow_counts = self.encoders.get('book_borrow_count', {})
        read_books = set(self.user_history.get(user_id, []))
        
        all_books = list(self.items_df['book_id'].unique())
        unread_books = [bid for bid in all_books if bid not in read_books]
        
        if len(unread_books) > 0:
            # 按热度排序
            sorted_books = sorted(
                [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_books],
                key=lambda x: x[1],
                reverse=True
            )
            book_id = sorted_books[0][0]
            return book_id, '热门推荐（降级）', 'fallback_popular'
        else:
            # 最后的降级：随机推荐
            book_id = np.random.choice(all_books)
            return book_id, '随机推荐（降级）', 'fallback_random'


def load_data_and_model():
    """加载所有必要的数据和模型"""
    print("\n加载数据和模型...")
    
    # 加载用户画像
    with open('processed_data/user_profiles.pkl', 'rb') as f:
        profile_data = pickle.load(f)
        user_profiles = profile_data['profiles']
        user_types = profile_data['types']
    print(f"✓ 用户画像: {len(user_profiles)} 个用户")
    
    # 加载编码器
    with open('processed_data/encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    print("✓ 编码器加载完成")
    
    # 加载归一化参数
    with open('processed_data/norm_params.pkl', 'rb') as f:
        norm_params = pickle.load(f)
    print("✓ 归一化参数加载完成")
    
    # 加载用户历史
    with open('processed_data/user_history.pkl', 'rb') as f:
        user_history = pickle.load(f)
    print(f"✓ 用户历史: {len(user_history)} 个用户")
    
    # 加载数据
    items_df = pd.read_csv('processed_data/items.csv')
    interactions_df = pd.read_csv('processed_data/interactions.csv')
    print(f"✓ 图书数据: {len(items_df)} 本")
    print(f"✓ 交互数据: {len(interactions_df)} 条")
    
    # 尝试加载文本特征
    text_features = None
    try:
        with open('processed_data/text_features.pkl', 'rb') as f:
            text_features = pickle.load(f)
        print(f"✓ 文本特征: {len(text_features)} 本书")
    except:
        print("⚠️  未找到文本特征")
    
    # 加载模型（可选）
    model = None
    
    return {
        'model': model,
        'encoders': encoders,
        'norm_params': norm_params,
        'user_profiles': user_profiles,
        'user_types': user_types,
        'items_df': items_df,
        'interactions_df': interactions_df,
        'user_history': user_history,
        'text_features': text_features
    }


def generate_intelligent_recommendations(data, output_path='submission.csv'):
    """生成智能推荐"""
    print("\n" + "=" * 60)
    print("基于用户画像的智能推荐")
    print("=" * 60)
    
    # 创建推荐器
    recommender = IntelligentRecommender(**data)
    
    # 为所有用户生成推荐
    all_users = sorted(data['user_history'].keys())
    print(f"\n用户数量: {len(all_users)}")
    
    recommendations = []
    recommendation_details = []
    
    for user_id in tqdm(all_users, desc="智能推荐生成"):
        book_id, reason, source = recommender.recommend_for_user(user_id)
        
        recommendations.append({
            'user_id': user_id,
            'book_id': book_id
        })
        
        recommendation_details.append({
            'user_id': user_id,
            'book_id': book_id,
            'user_type': data['user_types'][user_id],
            'reason': reason,
            'source': source
        })
    
    # 保存推荐结果（与原流程一致的格式）
    result_df = pd.DataFrame(recommendations)
    result_df.to_csv(output_path, index=False)
    print(f"\n✓ 推荐结果已保存到: {output_path}")
    
    # 保存详细信息（用于分析）
    details_df = pd.DataFrame(recommendation_details)
    details_df.to_csv('recommendation_details.csv', index=False)
    print(f"✓ 推荐详情已保存到: recommendation_details.csv")
    
    return result_df, details_df


def main():
    """主函数"""
    print("\n" + "=" * 80)
    print(" " * 20 + "智能推荐系统")
    print("=" * 80)
    
    # 加载数据
    data = load_data_and_model()
    
    # 生成推荐
    result_df, details_df = generate_intelligent_recommendations(data)
    
    # 统计推荐来源
    print("\n" + "=" * 60)
    print("推荐来源统计")
    print("=" * 60)
    source_counts = details_df['source'].value_counts()
    for source, count in source_counts.items():
        print(f"  {source:30s}: {count:4d} ({count/len(details_df)*100:.1f}%)")
    
    print("\n✓ 智能推荐完成！")


if __name__ == '__main__':
    main()

