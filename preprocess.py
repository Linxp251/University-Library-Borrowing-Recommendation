# -*- coding: utf-8 -*-
"""
高校图书馆借阅预测推荐系统 - 数据预处理和特征工程
"""

import pandas as pd
import numpy as np
from datetime import datetime
from collections import defaultdict
import pickle
import os
from tqdm import tqdm

class DataPreprocessor:
    """数据预处理和特征工程类"""
    
    def __init__(self):
        self.user_encoder = {}
        self.book_encoder = {}
        self.category1_encoder = {}
        self.category2_encoder = {}
        self.dept_encoder = {}
        self.gender_encoder = {}
        self.grade_encoder = {}
        self.type_encoder = {}
        self.publisher_encoder = {}
        self.author_encoder = {}
        
        self.feature_sizes = []
        self.feature_names = []
        
    def load_data(self, inter_path='inter_merged_enriched.csv', 
                  item_path='data/item.csv'):
        """加载数据"""
        print("正在加载数据...")
        self.inter_df = pd.read_csv(inter_path)
        self.item_df = pd.read_csv(item_path)
        
        print(f"借阅记录数: {len(self.inter_df)}")
        print(f"图书数量: {len(self.item_df)}")
        print(f"用户数量: {self.inter_df['user_id'].nunique()}")
        
        return self
    
    def clean_data(self):
        """数据清洗"""
        print("\n正在清洗数据...")
        
        # 1. 删除缺失的关键字段
        print(f"清洗前记录数: {len(self.inter_df)}")
        self.inter_df = self.inter_df.dropna(subset=['user_id', 'book_id'])
        print(f"删除缺失user_id/book_id后: {len(self.inter_df)}")
        
        # 2. 统一数据类型
        self.inter_df['user_id'] = self.inter_df['user_id'].astype(int)
        self.inter_df['book_id'] = self.inter_df['book_id'].astype(int)
        self.item_df['book_id'] = self.item_df['book_id'].astype(int)
        
        # 3. 处理续借次数缺失（用0填充）
        self.inter_df['续借次数'] = self.inter_df['续借次数'].fillna(0).astype(int)
        
        # 4. 填充类别特征缺失值
        self.inter_df['性别'] = self.inter_df['性别'].fillna('Unknown')
        self.inter_df['DEPT'] = self.inter_df['DEPT'].fillna('Unknown')
        if '年级' in self.inter_df.columns:
            self.inter_df['年级'] = self.inter_df['年级'].astype(str).fillna('Unknown')
        if '类型' in self.inter_df.columns:
            self.inter_df['类型'] = self.inter_df['类型'].astype(str).fillna('Unknown')
        self.inter_df['一级分类'] = self.inter_df['一级分类'].fillna('Unknown')
        self.inter_df['二级分类'] = self.inter_df['二级分类'].fillna('Unknown')
        self.inter_df['作者'] = self.inter_df['作者'].fillna('Unknown')
        self.inter_df['出版社'] = self.inter_df['出版社'].fillna('Unknown')
        
        self.item_df['一级分类'] = self.item_df['一级分类'].fillna('Unknown')
        self.item_df['二级分类'] = self.item_df['二级分类'].fillna('Unknown')
        self.item_df['作者'] = self.item_df['作者'].fillna('Unknown')
        self.item_df['出版社'] = self.item_df['出版社'].fillna('Unknown')
        
        # 5. 删除重复记录（同一用户同一本书同一时间）
        before_dedup = len(self.inter_df)
        self.inter_df = self.inter_df.drop_duplicates(
            subset=['user_id', 'book_id', '借阅时间']
        )
        print(f"删除重复记录: {before_dedup - len(self.inter_df)}条")
        
        print(f"清洗后记录数: {len(self.inter_df)}")
        
        return self
    
    def parse_datetime(self):
        """解析时间特征"""
        print("\n正在解析时间特征...")
        
        # 转换为datetime
        self.inter_df['借阅时间'] = pd.to_datetime(
            self.inter_df['借阅时间'], errors='coerce'
        )
        
        # 删除时间异常的记录
        valid_time_mask = self.inter_df['借阅时间'].notna()
        self.inter_df = self.inter_df[valid_time_mask]
        
        # 提取时间戳（用于排序）
        self.inter_df['timestamp'] = self.inter_df['借阅时间'].astype(np.int64) // 10**9
        
        # 按时间排序
        self.inter_df = self.inter_df.sort_values('timestamp')
        
        print(f"有效时间记录数: {len(self.inter_df)}")
        
        return self
    
    def user_behavior_analysis(self):
        """用户行为分析（生成用户特征）"""
        print("\n正在进行用户行为分析...")
        
        # 1. 用户总借阅次数
        user_borrow_count = self.inter_df.groupby('user_id').size()
        
        # 2. 用户复借统计
        user_renew_count = self.inter_df.groupby('user_id')['续借次数'].sum()
        
        # 3. 用户平均续借次数
        user_avg_renew = self.inter_df.groupby('user_id')['续借次数'].mean()
        
        # ========== 新增高级特征 ==========
        
        # 4. 用户活跃度（借阅频率）
        user_active_days = self.inter_df.groupby('user_id')['timestamp'].agg(
            lambda x: (x.max() - x.min()) / 86400 if len(x) > 1 else 1  # 天数
        )
        user_borrow_freq = user_borrow_count / (user_active_days + 1)  # 每天借阅数
        
        # 5. 用户借阅多样性（熵）
        user_diversity = {}
        unique_users = self.inter_df['user_id'].unique()
        print("  计算用户借阅多样性...")
        for user_id in tqdm(unique_users, desc="  多样性分析"):
            user_books = self.inter_df[self.inter_df['user_id'] == user_id]['一级分类']
            category_counts = user_books.value_counts(normalize=True)
            entropy = -sum(category_counts * np.log2(category_counts + 1e-10))
            user_diversity[user_id] = entropy
        
        # 6. 用户借阅间隔方差（稳定性）
        user_interval_std = {}
        print("  计算用户借阅间隔方差...")
        for user_id in tqdm(unique_users, desc="  间隔分析"):
            user_times = self.inter_df[self.inter_df['user_id'] == user_id]['timestamp'].sort_values()
            if len(user_times) > 1:
                intervals = user_times.diff().dropna() / 86400  # 转为天
                user_interval_std[user_id] = intervals.std()
            else:
                user_interval_std[user_id] = 0
        
        # 4. 用户-图书复借次数
        user_book_renew = self.inter_df.groupby(['user_id', 'book_id'])['续借次数'].sum()
        
        # 5. 用户类别偏好（一级分类）
        user_category1_pref = self.inter_df.groupby(
            ['user_id', '一级分类']
        ).size().reset_index(name='count')
        
        # 6. 用户类别偏好（二级分类）
        user_category2_pref = self.inter_df.groupby(
            ['user_id', '二级分类']
        ).size().reset_index(name='count')
        
        # 7. 用户作者偏好
        user_author_pref = self.inter_df.groupby(
            ['user_id', '作者']
        ).size().reset_index(name='count')
        
        # 8. 用户出版社偏好
        user_publisher_pref = self.inter_df.groupby(
            ['user_id', '出版社']
        ).size().reset_index(name='count')
        
        # 保存行为分析结果
        self.user_borrow_count = user_borrow_count.to_dict()
        self.user_renew_count = user_renew_count.to_dict()
        self.user_avg_renew = user_avg_renew.to_dict()
        self.user_book_renew = user_book_renew.to_dict()
        self.user_borrow_freq = user_borrow_freq.to_dict()
        self.user_diversity = user_diversity
        self.user_interval_std = user_interval_std  # 🔥 修复：添加遗漏的属性
        # 转换为字典便于查询
        self.user_category1_pref = defaultdict(dict)
        for _, row in user_category1_pref.iterrows():
            self.user_category1_pref[row['user_id']][row['一级分类']] = row['count']

        self.user_category2_pref = defaultdict(dict)
        for _, row in user_category2_pref.iterrows():
            self.user_category2_pref[row['user_id']][row['二级分类']] = row['count']

        
        self.user_author_pref = defaultdict(dict)
        for _, row in user_author_pref.iterrows():
            self.user_author_pref[row['user_id']][row['作者']] = row['count']
        
        self.user_publisher_pref = defaultdict(dict)
        for _, row in user_publisher_pref.iterrows():
            self.user_publisher_pref[row['user_id']][row['出版社']] = row['count']

        # 9. 用户-院系 × 一级分类偏好（院系定制）
        self.user_dept_cat_pref = defaultdict(lambda: defaultdict(int))
        if 'DEPT' in self.inter_df.columns:
            print("  计算用户-院系 × 一级分类偏好...")
            dept_cat_counts = self.inter_df.groupby(['user_id', 'DEPT', '一级分类']).size().reset_index(name='count')
            for _, row in dept_cat_counts.iterrows():
                key = (row['user_id'], row['DEPT'])
                self.user_dept_cat_pref[key][row['一级分类']] = row['count']
        
        # 10. 用户-院系 × 二级分类偏好（更细粒度）
        self.user_dept_cat2_pref = defaultdict(lambda: defaultdict(int))
        if 'DEPT' in self.inter_df.columns:
            print("  计算用户-院系 × 二级分类偏好...")
            dept_cat2_counts = self.inter_df.groupby(['user_id', 'DEPT', '二级分类']).size().reset_index(name='count')
            for _, row in dept_cat2_counts.iterrows():
                key = (row['user_id'], row['DEPT'])
                self.user_dept_cat2_pref[key][row['二级分类']] = row['count']
        
        # 11. 用户-年级 × 一级分类偏好（学习阶段影响）
        self.user_grade_cat_pref = defaultdict(lambda: defaultdict(int))
        if '年级' in self.inter_df.columns:
            print("  计算用户-年级 × 分类偏好...")
            grade_cat_counts = self.inter_df.groupby(['user_id', '年级', '一级分类']).size().reset_index(name='count')
            for _, row in grade_cat_counts.iterrows():
                key = (row['user_id'], row['年级'])
                self.user_grade_cat_pref[key][row['一级分类']] = row['count']
        
        # 12. 时序特征：最近借阅活跃度
        print("  计算时序特征...")
        self.user_recent_activity = {}
        current_max_time = self.inter_df['timestamp'].max()
        
        for user_id in tqdm(unique_users, desc="  时序分析"):
            user_data = self.inter_df[self.inter_df['user_id'] == user_id].sort_values('timestamp')
            
            # 最近30天借阅数
            recent_30d = user_data[current_max_time - user_data['timestamp'] <= 30*86400]
            recent_30d_count = len(recent_30d)
            
            # 最近7天借阅数
            recent_7d = user_data[current_max_time - user_data['timestamp'] <= 7*86400]
            recent_7d_count = len(recent_7d)
            
            # 距上次借阅天数
            if len(user_data) > 0:
                days_since_last = (current_max_time - user_data.iloc[-1]['timestamp']) / 86400
            else:
                days_since_last = 999
            
            # 借阅加速度（最近趋势）
            if len(user_data) >= 3:
                recent_intervals = user_data['timestamp'].diff().tail(3).dropna() / 86400
                acceleration = -recent_intervals.diff().mean() if len(recent_intervals) > 1 else 0
            else:
                acceleration = 0
            
            self.user_recent_activity[user_id] = {
                'recent_30d_borrows': recent_30d_count,
                'recent_7d_borrows': recent_7d_count,
                'days_since_last_borrow': days_since_last,
                'borrow_acceleration': acceleration
            }

        print("用户行为分析完成")

        return self

    def build_category_transitions(self):
        """构建全局类别转移矩阵（一级/二级），用于序列下一类别预测。"""
        print("\n正在构建类别转移统计...")
        # 确保按时间排序
        df = self.inter_df.sort_values(['user_id', 'timestamp']).copy()
        cat1_trans = {}
        cat2_trans = {}
        for uid, group in df.groupby('user_id'):
            prev_c1 = None
            prev_c2 = None
            for _, row in group.iterrows():
                c1 = row.get('一级分类', 'Unknown')
                c2 = row.get('二级分类', 'Unknown')
                if prev_c1 is not None:
                    cat1_trans.setdefault(prev_c1, {})[c1] = cat1_trans.get(prev_c1, {}).get(c1, 0) + 1
                if prev_c2 is not None:
                    cat2_trans.setdefault(prev_c2, {})[c2] = cat2_trans.get(prev_c2, {}).get(c2, 0) + 1
                prev_c1 = c1
                prev_c2 = c2

        # 存储
        self.cat1_transitions = cat1_trans
        self.cat2_transitions = cat2_trans
        print("类别转移统计完成")
        return self

    def build_next_book_transitions(self, top_k: int = 20):
        """构建基于时间序列的图书下一本转移统计（Markov 一阶），保存每本书的Top-K下一本。

        参数:
        - top_k: 为每本书保留的下一本候选上限
        """
        print("\n正在构建图书下一本转移统计...")
        df = self.inter_df.sort_values(['user_id', 'timestamp']).copy()
        transitions = {}
        prev_by_user = {}
        for _, row in df.iterrows():
            uid = row['user_id']
            bid = int(row['book_id'])
            if uid in prev_by_user:
                prev_bid = prev_by_user[uid]
                if prev_bid is not None and prev_bid != bid:
                    if prev_bid not in transitions:
                        transitions[prev_bid] = {}
                    transitions[prev_bid][bid] = transitions[prev_bid].get(bid, 0) + 1
            prev_by_user[uid] = bid

        # 截取Top-K
        next_book_transitions = {}
        for prev_bid, next_counts in transitions.items():
            sorted_next = sorted(next_counts.items(), key=lambda x: x[1], reverse=True)[:top_k]
            next_book_transitions[int(prev_bid)] = [int(b) for b, _ in sorted_next]

        self.next_book_transitions = next_book_transitions
        print("图书下一本转移统计完成")
        return self
    
    def build_book_similarity_matrix(self):
        """构建图书相似度矩阵（基于用户共现）"""
        print("\n正在构建图书相似度矩阵...")
        
        from collections import defaultdict
        
        # 构建用户-图书倒排索引
        user_books = defaultdict(set)
        for _, row in self.inter_df.iterrows():
            user_books[row['user_id']].add(row['book_id'])
        
        # 计算图书共现次数
        book_cooccurrence = defaultdict(lambda: defaultdict(int))
        
        for user_id, books in user_books.items():
            books_list = list(books)
            for i, book1 in enumerate(books_list):
                for book2 in books_list[i+1:]:
                    book_cooccurrence[book1][book2] += 1
                    book_cooccurrence[book2][book1] += 1
        
        # 计算Jaccard相似度（只保存每本书最相似的TOP 20）
        book_similar = {}
        all_books = self.inter_df['book_id'].unique()
        
        print("  计算图书相似度（Jaccard）...")
        for book_id in tqdm(all_books, desc="  相似度计算"):
            if book_id not in book_cooccurrence:
                book_similar[book_id] = []
                continue
            
            # 该书的共现统计
            cooccur_books = book_cooccurrence[book_id]
            
            # 计算Jaccard相似度
            similarities = []
            for other_book, cooccur_count in cooccur_books.items():
                # 借过book_id的用户数
                users_book1 = len([u for u, books in user_books.items() if book_id in books])
                # 借过other_book的用户数
                users_book2 = len([u for u, books in user_books.items() if other_book in books])
                
                # Jaccard = 交集 / 并集
                jaccard = cooccur_count / (users_book1 + users_book2 - cooccur_count + 1e-10)
                similarities.append((other_book, jaccard))
            
            # 保存TOP 20相似图书
            similarities.sort(key=lambda x: x[1], reverse=True)
            book_similar[book_id] = [bid for bid, _ in similarities[:20]]
        
        self.book_similar = book_similar
        print(f"图书相似度矩阵构建完成")
        
        return self
    
    def item_statistics(self):
        """图书统计特征"""
        print("\n正在计算图书统计特征...")
        
        # 1. 图书被借阅次数
        book_borrow_count = self.inter_df.groupby('book_id').size()
        
        # 2. 图书总续借次数
        book_renew_count = self.inter_df.groupby('book_id')['续借次数'].sum()
        
        # 3. 图书被多少不同用户借阅
        book_unique_users = self.inter_df.groupby('book_id')['user_id'].nunique()
        
        # ========== 新增高级特征 ==========
        
        # 4. 图书流行度趋势（最近是否越来越热）
        book_popularity_trend = {}
        current_time = self.inter_df['timestamp'].max()
        unique_books = self.inter_df['book_id'].unique()
        print("  计算图书流行度趋势...")
        for book_id in tqdm(unique_books, desc="  流行度趋势"):
            book_times = self.inter_df[self.inter_df['book_id'] == book_id]['timestamp']
            if len(book_times) > 2:
                # 最近30天的借阅次数 vs 更早的借阅次数
                recent_count = sum(book_times > (current_time - 30*86400))
                old_count = len(book_times) - recent_count
                trend = recent_count / (old_count + 1) if old_count > 0 else 1.0
                book_popularity_trend[book_id] = trend
            else:
                book_popularity_trend[book_id] = 1.0
        
        # 5. 图书平均续借率
        book_avg_renew_rate = {}
        for book_id in book_borrow_count.index:
            total_borrows = book_borrow_count[book_id]
            total_renews = book_renew_count.get(book_id, 0)
            book_avg_renew_rate[book_id] = total_renews / total_borrows if total_borrows > 0 else 0
        
        # 计算类别级平均统计（用于纯新书）
        category_stats = self.inter_df.groupby('一级分类').agg({
            'book_id': 'count',
            '续借次数': 'sum'
        }).rename(columns={'book_id': 'total_borrows'})
        
        category_avg_popularity = (category_stats['total_borrows'] / 
                                   self.inter_df['一级分类'].value_counts()).to_dict()
        category_avg_renew_rate = {}
        for category in category_stats.index:
            total_borrows = category_stats.loc[category, 'total_borrows']
            total_renews = category_stats.loc[category, '续借次数']
            category_avg_renew_rate[category] = total_renews / total_borrows if total_borrows > 0 else 0
        
        # ========== 新增：二级分类级别统计（更细粒度）==========
        category2_stats = self.inter_df.groupby('二级分类').agg({
            'book_id': 'count',
            '续借次数': 'sum'
        }).rename(columns={'book_id': 'total_borrows'})
        
        category2_avg_popularity = {}
        category2_avg_renew_rate = {}
        for category2 in category2_stats.index:
            total_borrows = category2_stats.loc[category2, 'total_borrows']
            total_renews = category2_stats.loc[category2, '续借次数']
            category2_avg_popularity[category2] = total_borrows / max(1, self.inter_df[self.inter_df['二级分类']==category2]['book_id'].nunique())
            category2_avg_renew_rate[category2] = total_renews / total_borrows if total_borrows > 0 else 0
        
        # ========== 新增：作者级别统计（用于新书作者匹配）==========
        author_stats = self.inter_df.groupby('作者').agg({
            'book_id': 'count',
            '续借次数': 'sum'
        }).rename(columns={'book_id': 'total_borrows'})
        
        author_avg_popularity = (author_stats['total_borrows'] / 
                                author_stats['total_borrows'].count()).to_dict()
        author_total_borrows = author_stats['total_borrows'].to_dict()
        
        # ========== 新增：出版社级别统计 ==========
        publisher_stats = self.inter_df.groupby('出版社').agg({
            'book_id': 'count',
            '续借次数': 'sum'
        }).rename(columns={'book_id': 'total_borrows'})
        
        publisher_avg_popularity = (publisher_stats['total_borrows'] / 
                                   publisher_stats['total_borrows'].count()).to_dict()
        publisher_total_borrows = publisher_stats['total_borrows'].to_dict()
        
        # 保存结果
        self.book_borrow_count = book_borrow_count.to_dict()
        self.book_renew_count = book_renew_count.to_dict()
        self.book_unique_users = book_unique_users.to_dict()
        self.book_popularity_trend = book_popularity_trend
        self.book_avg_renew_rate = book_avg_renew_rate
        self.category_avg_popularity = category_avg_popularity
        self.category_avg_renew_rate = category_avg_renew_rate
        self.category2_avg_popularity = category2_avg_popularity
        self.category2_avg_renew_rate = category2_avg_renew_rate
        self.author_avg_popularity = author_avg_popularity
        self.author_total_borrows = author_total_borrows
        self.publisher_avg_popularity = publisher_avg_popularity
        self.publisher_total_borrows = publisher_total_borrows
        
        print("图书统计特征计算完成")
        
        return self
    
    def build_encoders(self):
        """构建编码器"""
        print("\n正在构建特征编码器...")
        
        # 用户编码（从1开始，0留给padding）
        unique_users = sorted(self.inter_df['user_id'].unique())
        self.user_encoder = {uid: idx + 1 for idx, uid in enumerate(unique_users)}
        
        # 图书编码
        unique_books = sorted(self.item_df['book_id'].unique())
        self.book_encoder = {bid: idx + 1 for idx, bid in enumerate(unique_books)}
        
        # 类别编码
        all_category1 = pd.concat([
            self.inter_df['一级分类'], 
            self.item_df['一级分类']
        ]).unique()
        self.category1_encoder = {c: idx + 1 for idx, c in enumerate(all_category1)}
        
        all_category2 = pd.concat([
            self.inter_df['二级分类'], 
            self.item_df['二级分类']
        ]).unique()
        self.category2_encoder = {c: idx + 1 for idx, c in enumerate(all_category2)}
        
        # 其他类别特征编码
        unique_depts = self.inter_df['DEPT'].unique()
        self.dept_encoder = {d: idx + 1 for idx, d in enumerate(unique_depts)}
        
        unique_genders = self.inter_df['性别'].unique()
        self.gender_encoder = {g: idx + 1 for idx, g in enumerate(unique_genders)}
        
        # 年级/类型编码（若存在）
        if '年级' in self.inter_df.columns:
            unique_grades = self.inter_df['年级'].astype(str).unique()
            self.grade_encoder = {g: idx + 1 for idx, g in enumerate(unique_grades)}
        else:
            self.grade_encoder = {'Unknown': 1}
        if '类型' in self.inter_df.columns:
            unique_types = self.inter_df['类型'].astype(str).unique()
            self.type_encoder = {t: idx + 1 for idx, t in enumerate(unique_types)}
        else:
            self.type_encoder = {'Unknown': 1}
        
        all_publishers = pd.concat([
            self.inter_df['出版社'], 
            self.item_df['出版社']
        ]).unique()
        self.publisher_encoder = {p: idx + 1 for idx, p in enumerate(all_publishers)}
        
        all_authors = pd.concat([
            self.inter_df['作者'], 
            self.item_df['作者']
        ]).unique()
        self.author_encoder = {a: idx + 1 for idx, a in enumerate(all_authors)}
        
        # 特征维度
        self.feature_sizes = [
            len(self.user_encoder) + 1,      # user_id
            len(self.book_encoder) + 1,      # book_id
            len(self.gender_encoder) + 1,    # gender
            len(self.dept_encoder) + 1,      # dept
            len(self.grade_encoder) + 1,     # grade (年级)
            len(self.type_encoder) + 1,      # type (类型)
            len(self.category1_encoder) + 1, # category1
            len(self.category2_encoder) + 1, # category2
            len(self.publisher_encoder) + 1, # publisher
            len(self.author_encoder) + 1,    # author
        ]
        
        self.feature_names = [
            'user_id', 'book_id', 'gender', 'dept', 'grade', 'type',
            'category1', 'category2', 'publisher', 'author'
        ]
        
        print(f"特征维度: {self.feature_sizes}")
        
        return self
    
    def identify_new_books(self):
        """识别新书（item.csv中存在但训练集中不存在的书）"""
        print("\n正在识别新书...")
        
        # 训练集中出现过的书
        trained_books = set(self.inter_df['book_id'].unique())
        
        # 全部图书
        all_books = set(self.item_df['book_id'].unique())
        
        # 新书 = 全部图书 - 训练集中的书
        new_books = all_books - trained_books
        
        self.new_books = new_books
        self.trained_books = trained_books
        
        print(f"新书数量: {len(new_books)}")
        print(f"训练集书籍数量: {len(trained_books)}")
        print(f"新书占比: {len(new_books) / len(all_books) * 100:.2f}%")
        
        return self
    
    def generate_training_samples(self, negative_ratio=4, hard_negative_ratio=0.5, 
                                  newbook_sample_ratio=0.2):
        """生成训练样本（改进的负采样策略 + 新书伪样本）
        
        参数:
        - negative_ratio: 负样本比例
        - hard_negative_ratio: 硬负样本比例（暂未使用）
        - newbook_sample_ratio: 新书伪样本占总负样本的比例
        """
        print(f"\n正在生成训练样本（负采样比例 1:{negative_ratio}，新书样本比例: {newbook_sample_ratio}）...")
        
        # 收集每个用户的历史借阅
        user_history = defaultdict(set)
        for _, row in self.inter_df.iterrows():
            user_history[row['user_id']].add(row['book_id'])
        
        # 所有图书集合
        all_books = set(self.item_df['book_id'].unique())
        
        samples = []
        
        # 正样本：实际借阅记录
        print("生成正样本...")
        for _, row in tqdm(self.inter_df.iterrows(), total=len(self.inter_df), desc="  正样本生成"):
            user_id = row['user_id']
            book_id = row['book_id']
            
            # 用户特征
            gender = row['性别']
            dept = row['DEPT']
            grade = row.get('年级', 'Unknown')  # 🔥 修复：添加grade处理
            
            # 图书特征（从item_df获取）
            book_info = self.item_df[self.item_df['book_id'] == book_id]
            if len(book_info) == 0:
                continue
            
            book_info = book_info.iloc[0]
            category1 = book_info['一级分类']
            category2 = book_info['二级分类']
            publisher = book_info['出版社']
            author = book_info['作者']
            
            # 数值特征
            renew_count = row['续借次数']
            user_total_borrows = self.user_borrow_count.get(user_id, 0)
            user_total_renews = self.user_renew_count.get(user_id, 0)
            book_popularity = self.book_borrow_count.get(book_id, 0)
            user_book_renews = self.user_book_renew.get((user_id, book_id), 0)
            
            # 用户-图书匹配特征
            user_cat1_pref = self.user_category1_pref[user_id].get(category1, 0)
            user_cat2_pref = self.user_category2_pref[user_id].get(category2, 0)
            user_author_match = self.user_author_pref[user_id].get(author, 0)
            user_publisher_match = self.user_publisher_pref[user_id].get(publisher, 0)
            
            # 新增高级特征
            user_freq = self.user_borrow_freq.get(user_id, 0)
            user_div = self.user_diversity.get(user_id, 0)
            user_std = self.user_interval_std.get(user_id, 0)
            book_trend = self.book_popularity_trend.get(book_id, 1.0)
            book_renew_rate = self.book_avg_renew_rate.get(book_id, 0)
            
            # 🔥 新增：时序特征
            user_temporal = self.user_recent_activity.get(user_id, {})
            recent_30d_borrows = user_temporal.get('recent_30d_borrows', 0)
            recent_7d_borrows = user_temporal.get('recent_7d_borrows', 0)
            days_since_last = user_temporal.get('days_since_last_borrow', 999)
            borrow_accel = user_temporal.get('borrow_acceleration', 0)
            
            sample = {
                'user_id': user_id,
                'book_id': book_id,
                'gender': gender,
                'dept': dept,
                'category1': category1,
                'category2': category2,
                'publisher': publisher,
                'author': author,
                'renew_count': renew_count,
                'user_total_borrows': user_total_borrows,
                'user_total_renews': user_total_renews,
                'book_popularity': book_popularity,
                'user_book_renews': user_book_renews,
                'user_cat1_pref': user_cat1_pref,
                'user_cat2_pref': user_cat2_pref,
                'user_author_match': user_author_match,
                'user_publisher_match': user_publisher_match,
                'user_borrow_freq': user_freq,
                'user_diversity': user_div,
                'user_interval_std': user_std,
                'book_trend': book_trend,
                'book_renew_rate': book_renew_rate,
                'dept_cat_pref': self.user_dept_cat_pref.get((user_id, dept), {}).get(category1, 0),
                'dept_cat2_pref': self.user_dept_cat2_pref.get((user_id, dept), {}).get(category2, 0),
                'grade_cat_pref': self.user_grade_cat_pref.get((user_id, grade), {}).get(category1, 0),
                # 🔥 新增：时序特征
                'recent_30d_borrows': recent_30d_borrows,
                'recent_7d_borrows': recent_7d_borrows,
                'days_since_last_borrow': days_since_last,
                'borrow_acceleration': borrow_accel,
                'label': 1
            }
            samples.append(sample)
        
        positive_count = len(samples)
        print(f"正样本数量: {positive_count}")
        
        # 负样本：用户未借阅的图书
        print("生成旧书负样本...")
        for user_id in tqdm(user_history.keys(), desc="  旧书负样本"):
            borrowed_books = user_history[user_id]
            unborrowed_books = list(all_books - borrowed_books)
            
            # 随机采样负样本
            num_negatives = min(
                len(borrowed_books) * negative_ratio, 
                len(unborrowed_books)
            )
            negative_books = np.random.choice(
                unborrowed_books, 
                size=num_negatives, 
                replace=False
            )
            
            # 获取用户特征
            user_info = self.inter_df[self.inter_df['user_id'] == user_id].iloc[0]
            gender = user_info['性别']
            dept = user_info['DEPT']
            grade = user_info.get('年级', 'Unknown')  # 🔥 修复：添加grade
            user_total_borrows = self.user_borrow_count.get(user_id, 0)
            user_total_renews = self.user_renew_count.get(user_id, 0)
            
            # 🔥 新增：时序特征
            user_temporal = self.user_recent_activity.get(user_id, {})
            recent_30d_borrows = user_temporal.get('recent_30d_borrows', 0)
            recent_7d_borrows = user_temporal.get('recent_7d_borrows', 0)
            days_since_last = user_temporal.get('days_since_last_borrow', 999)
            borrow_accel = user_temporal.get('borrow_acceleration', 0)
            
            for book_id in negative_books:
                # 图书特征
                book_info = self.item_df[self.item_df['book_id'] == book_id]
                if len(book_info) == 0:
                    continue
                
                book_info = book_info.iloc[0]
                category1 = book_info['一级分类']
                category2 = book_info['二级分类']
                publisher = book_info['出版社']
                author = book_info['作者']
                
                book_popularity = self.book_borrow_count.get(book_id, 0)
                
                # 用户-图书匹配特征
                user_cat1_pref = self.user_category1_pref[user_id].get(category1, 0)
                user_cat2_pref = self.user_category2_pref[user_id].get(category2, 0)
                user_author_match = self.user_author_pref[user_id].get(author, 0)
                user_publisher_match = self.user_publisher_pref[user_id].get(publisher, 0)
                
                # 新增高级特征
                user_freq = self.user_borrow_freq.get(user_id, 0)
                user_div = self.user_diversity.get(user_id, 0)
                user_std = self.user_interval_std.get(user_id, 0)
                book_trend = self.book_popularity_trend.get(book_id, 1.0)
                book_renew_rate = self.book_avg_renew_rate.get(book_id, 0)
                
                sample = {
                    'user_id': user_id,
                    'book_id': book_id,
                    'gender': gender,
                    'dept': dept,
                    'category1': category1,
                    'category2': category2,
                    'publisher': publisher,
                    'author': author,
                    'renew_count': 0,
                    'user_total_borrows': user_total_borrows,
                    'user_total_renews': user_total_renews,
                    'book_popularity': book_popularity,
                    'user_book_renews': 0,
                    'user_cat1_pref': user_cat1_pref,
                    'user_cat2_pref': user_cat2_pref,
                    'user_author_match': user_author_match,
                    'user_publisher_match': user_publisher_match,
                    'user_borrow_freq': user_freq,
                    'user_diversity': user_div,
                    'user_interval_std': user_std,
                    'book_trend': book_trend,
                    'book_renew_rate': book_renew_rate,
                    'dept_cat_pref': self.user_dept_cat_pref.get((user_id, dept), {}).get(category1, 0),
                    'dept_cat2_pref': self.user_dept_cat2_pref.get((user_id, dept), {}).get(category2, 0),
                    'grade_cat_pref': self.user_grade_cat_pref.get((user_id, grade), {}).get(category1, 0),
                    # 🔥 新增：时序特征
                    'recent_30d_borrows': recent_30d_borrows,
                    'recent_7d_borrows': recent_7d_borrows,
                    'days_since_last_borrow': days_since_last,
                    'borrow_acceleration': borrow_accel,
                    'label': 0
                }
                samples.append(sample)
        
        negative_count = len(samples) - positive_count
        print(f"旧书负样本数量: {negative_count}")
        
        # ========== 新增：生成新书伪样本 ==========
        print("\n生成新书伪样本（帮助模型学习新书特征）...")
        newbook_samples_generated = 0
        
        if hasattr(self, 'new_books') and len(self.new_books) > 0:
            # ===== 优化1：预先构建新书信息字典（避免重复DataFrame查询）=====
            print("  预处理：构建新书信息索引...")
            newbook_info_dict = {}
            newbook_by_cat1 = defaultdict(list)
            newbook_by_cat2 = defaultdict(list)
            
            for book_id in self.new_books:
                book_info = self.item_df[self.item_df['book_id'] == book_id]
                if len(book_info) == 0:
                    continue
                book_row = book_info.iloc[0]
                
                # 保存新书信息到字典
                newbook_info_dict[book_id] = {
                    'category1': book_row['一级分类'],
                    'category2': book_row['二级分类'],
                    'publisher': book_row['出版社'],
                    'author': book_row['作者']
                }
                
                # 按类别建立索引
                newbook_by_cat1[book_row['一级分类']].append(book_id)
                newbook_by_cat2[book_row['二级分类']].append(book_id)
            
            print(f"  新书信息索引构建完成，共 {len(newbook_info_dict)} 本新书")
            
            # ===== 优化2：预先构建用户信息字典 =====
            print("  预处理：构建用户信息索引...")
            user_info_dict = {}
            for user_id in user_history.keys():
                user_info = self.inter_df[self.inter_df['user_id'] == user_id].iloc[0]
                user_info_dict[user_id] = {
                    'gender': user_info['性别'],
                    'dept': user_info['DEPT'],
                    'total_borrows': self.user_borrow_count.get(user_id, 0),
                    'total_renews': self.user_renew_count.get(user_id, 0),
                    'borrow_freq': self.user_borrow_freq.get(user_id, 0),
                    'diversity': self.user_diversity.get(user_id, 0),
                    'interval_std': self.user_interval_std.get(user_id, 0)
                }
            print(f"  用户信息索引构建完成，共 {len(user_info_dict)} 个用户")
            
            # ===== 开始生成新书伪样本 =====
            user_list = list(user_history.keys())
            for user_id in tqdm(user_list, desc="  新书伪样本"):
                # 获取用户特征（从预建的字典中快速查询）
                user_info = user_info_dict[user_id]
                gender = user_info['gender']
                dept = user_info['dept']
                user_total_borrows = user_info['total_borrows']
                user_total_renews = user_info['total_renews']
                user_freq = user_info['borrow_freq']
                user_div = user_info['diversity']
                user_std = user_info['interval_std']
                
                # 🔥 新增：获取grade和时序特征
                orig_user_row = self.inter_df[self.inter_df['user_id'] == user_id].iloc[0]
                grade = orig_user_row.get('年级', 'Unknown')
                
                user_temporal = self.user_recent_activity.get(user_id, {})
                recent_30d_borrows = user_temporal.get('recent_30d_borrows', 0)
                recent_7d_borrows = user_temporal.get('recent_7d_borrows', 0)
                days_since_last = user_temporal.get('days_since_last_borrow', 999)
                borrow_accel = user_temporal.get('borrow_acceleration', 0)
                
                # 从新书中为该用户采样一些（基于用户偏好匹配）
                user_pref_cat1 = self.user_category1_pref.get(user_id, {})
                user_pref_cat2 = self.user_category2_pref.get(user_id, {})
                
                # ===== 优化3：使用预建索引快速查找偏好新书 =====
                preferred_newbooks = set()
                
                # 从用户偏好的一级分类中查找新书
                for cat1 in user_pref_cat1.keys():
                    preferred_newbooks.update(newbook_by_cat1.get(cat1, []))
                
                # 从用户偏好的二级分类中查找新书
                for cat2 in user_pref_cat2.keys():
                    preferred_newbooks.update(newbook_by_cat2.get(cat2, []))
                
                preferred_newbooks = list(preferred_newbooks)
                other_newbooks = [bid for bid in newbook_info_dict.keys() if bid not in preferred_newbooks]
                
                # 计算该用户应采样的新书数量
                num_newbook_samples = int(len(user_history[user_id]) * negative_ratio * newbook_sample_ratio)
                num_newbook_samples = min(num_newbook_samples, len(self.new_books))
                
                # 优先从偏好新书中采样，不足则从其他新书补充
                sampled_newbooks = []
                if len(preferred_newbooks) > 0:
                    n_pref = min(int(num_newbook_samples * 0.7), len(preferred_newbooks))
                    sampled_newbooks.extend(np.random.choice(preferred_newbooks, size=n_pref, replace=False))
                
                remaining = num_newbook_samples - len(sampled_newbooks)
                if remaining > 0 and len(other_newbooks) > 0:
                    n_other = min(remaining, len(other_newbooks))
                    sampled_newbooks.extend(np.random.choice(other_newbooks, size=n_other, replace=False))
                
                # ===== 优化4：为采样的新书生成特征（使用预建字典）=====
                for book_id in sampled_newbooks:
                    # 从预建字典中快速获取新书信息
                    if book_id not in newbook_info_dict:
                        continue
                    
                    book_data = newbook_info_dict[book_id]
                    category1 = book_data['category1']
                    category2 = book_data['category2']
                    publisher = book_data['publisher']
                    author = book_data['author']
                    
                    # 新书使用类别级别的统计特征
                    book_popularity = self.category2_avg_popularity.get(category2, 
                                     self.category_avg_popularity.get(category1, 0)) * 0.3  # 新书打折
                    book_trend = 1.2  # 新书假设有上升趋势
                    book_renew_rate = self.category2_avg_renew_rate.get(category2,
                                     self.category_avg_renew_rate.get(category1, 0))
                    
                    # 用户-新书匹配特征
                    user_cat1_pref = self.user_category1_pref[user_id].get(category1, 0)
                    user_cat2_pref = self.user_category2_pref[user_id].get(category2, 0)
                    user_author_match = self.user_author_pref[user_id].get(author, 0)
                    user_publisher_match = self.user_publisher_pref[user_id].get(publisher, 0)
                    
                    sample = {
                        'user_id': user_id,
                        'book_id': book_id,
                        'gender': gender,
                        'dept': dept,
                        'category1': category1,
                        'category2': category2,
                        'publisher': publisher,
                        'author': author,
                        'renew_count': 0,
                        'user_total_borrows': user_total_borrows,
                        'user_total_renews': user_total_renews,
                        'book_popularity': book_popularity,
                        'user_book_renews': 0,
                        'user_cat1_pref': user_cat1_pref,
                        'user_cat2_pref': user_cat2_pref,
                        'user_author_match': user_author_match,
                        'user_publisher_match': user_publisher_match,
                        'user_borrow_freq': user_freq,
                        'user_diversity': user_div,
                        'user_interval_std': user_std,
                        'book_trend': book_trend,
                        'book_renew_rate': book_renew_rate,
                        'dept_cat_pref': self.user_dept_cat_pref.get((user_id, dept), {}).get(category1, 0),
                        'dept_cat2_pref': self.user_dept_cat2_pref.get((user_id, dept), {}).get(category2, 0),
                        'grade_cat_pref': self.user_grade_cat_pref.get((user_id, grade), {}).get(category1, 0),
                        # 🔥 新增：时序特征
                        'recent_30d_borrows': recent_30d_borrows,
                        'recent_7d_borrows': recent_7d_borrows,
                        'days_since_last_borrow': days_since_last,
                        'borrow_acceleration': borrow_accel,
                        'label': 0  # 新书作为负样本（未借阅）
                    }
                    samples.append(sample)
                    newbook_samples_generated += 1
        
        print(f"新书伪样本数量: {newbook_samples_generated}")
        print(f"总负样本数量: {negative_count + newbook_samples_generated}")
        print(f"总样本数量: {len(samples)}")
        
        # 转换为DataFrame
        self.train_samples = pd.DataFrame(samples)
        
        # 打乱数据
        self.train_samples = self.train_samples.sample(frac=1).reset_index(drop=True)
        
        return self
    
    def encode_features(self, df):
        """编码特征"""
        df_encoded = df.copy()
        
        # 类别特征编码
        df_encoded['user_id_enc'] = df_encoded['user_id'].map(
            lambda x: self.user_encoder.get(x, 0)
        )
        df_encoded['book_id_enc'] = df_encoded['book_id'].map(
            lambda x: self.book_encoder.get(x, 0)
        )
        df_encoded['gender_enc'] = df_encoded['gender'].map(
            lambda x: self.gender_encoder.get(x, 0)
        )
        df_encoded['dept_enc'] = df_encoded['dept'].map(
            lambda x: self.dept_encoder.get(x, 0)
        )
        df_encoded['category1_enc'] = df_encoded['category1'].map(
            lambda x: self.category1_encoder.get(x, 0)
        )
        df_encoded['category2_enc'] = df_encoded['category2'].map(
            lambda x: self.category2_encoder.get(x, 0)
        )
        df_encoded['publisher_enc'] = df_encoded['publisher'].map(
            lambda x: self.publisher_encoder.get(x, 0)
        )
        df_encoded['author_enc'] = df_encoded['author'].map(
            lambda x: self.author_encoder.get(x, 0)
        )
        
        return df_encoded
    
    def save_processed_data(self, output_dir='processed_data'):
        """保存处理后的数据"""
        print(f"\n正在保存处理后的数据到 {output_dir}/...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 编码训练样本
        train_encoded = self.encode_features(self.train_samples)
        
        # 保存训练数据
        train_encoded.to_csv(
            os.path.join(output_dir, 'train_samples.csv'), 
            index=False
        )
        
        # 保存编码器和统计信息
        encoders = {
            'user_encoder': self.user_encoder,
            'book_encoder': self.book_encoder,
            'gender_encoder': self.gender_encoder,
            'dept_encoder': self.dept_encoder,
            'grade_encoder': self.grade_encoder,
            'type_encoder': self.type_encoder,
            'category1_encoder': self.category1_encoder,
            'category2_encoder': self.category2_encoder,
            'publisher_encoder': self.publisher_encoder,
            'author_encoder': self.author_encoder,
            'feature_sizes': self.feature_sizes,
            'feature_names': self.feature_names,
            'user_borrow_count': self.user_borrow_count,
            'user_renew_count': self.user_renew_count,
            'user_avg_renew': self.user_avg_renew,
            'user_book_renew': self.user_book_renew,
            'book_borrow_count': self.book_borrow_count,
            'book_renew_count': self.book_renew_count,
            'book_unique_users': self.book_unique_users,
            'user_category1_pref': dict(self.user_category1_pref),
            'user_category2_pref': dict(self.user_category2_pref),
            'user_author_pref': dict(self.user_author_pref),
            'user_publisher_pref': dict(self.user_publisher_pref),
            'user_dept_cat_pref': dict(self.user_dept_cat_pref),
            'user_dept_cat2_pref': dict(self.user_dept_cat2_pref),
            'user_grade_cat_pref': dict(self.user_grade_cat_pref),
            'user_borrow_freq': self.user_borrow_freq,
            'user_diversity': self.user_diversity,
            'user_interval_std': self.user_interval_std,
            'book_popularity_trend': self.book_popularity_trend,
            'book_avg_renew_rate': self.book_avg_renew_rate,
            'book_similar': self.book_similar,
            'category_avg_popularity': self.category_avg_popularity,
            'category_avg_renew_rate': self.category_avg_renew_rate,
            # 新增：二级分类、作者、出版社级别统计
            'category2_avg_popularity': self.category2_avg_popularity,
            'category2_avg_renew_rate': self.category2_avg_renew_rate,
            'author_avg_popularity': self.author_avg_popularity,
            'author_total_borrows': self.author_total_borrows,
            'publisher_avg_popularity': self.publisher_avg_popularity,
            'publisher_total_borrows': self.publisher_total_borrows,
            # 新增：新书标识
            'new_books': list(self.new_books) if hasattr(self, 'new_books') else [],
            'trained_books': list(self.trained_books) if hasattr(self, 'trained_books') else [],
            'cat1_transitions': self.cat1_transitions,
            'cat2_transitions': self.cat2_transitions,
            'next_book_transitions': self.next_book_transitions,
        }
        
        # 新增：计算用户借阅模式特征（针对不同人群优化）
        print("\n计算用户借阅模式特征...")
        user_reborrow_pattern = {}  # 用户复借模式
        user_category_focus = {}    # 用户类别专注度
        user_recent_10pct_books = {}  # 用户最近10%的书籍列表
        
        for user_id in self.inter_df['user_id'].unique():
            user_data = self.inter_df[self.inter_df['user_id']==user_id].copy()
            total_records = len(user_data)
            unique_books = user_data['book_id'].nunique()
            
            # 复借模式：是否倾向多次借同一本书
            if total_records > 0:
                book_counts = user_data['book_id'].value_counts()
                multi_borrow_books = book_counts[book_counts > 1]
                if len(multi_borrow_books) > 0:
                    # 最高复借次数
                    max_reborrow = multi_borrow_books.max()
                    # 有多次借阅的书籍数量
                    multi_book_count = len(multi_borrow_books)
                    user_reborrow_pattern[user_id] = {
                        'has_reborrow': True,
                        'max_reborrow': int(max_reborrow),
                        'multi_book_count': int(multi_book_count),
                        'reborrow_ratio': float((total_records - unique_books) / total_records)
                    }
                else:
                    user_reborrow_pattern[user_id] = {
                        'has_reborrow': False,
                        'max_reborrow': 0,
                        'multi_book_count': 0,
                        'reborrow_ratio': 0.0
                    }
                
                # 类别专注度：二级分类的集中度
                if '二级分类' in user_data.columns:
                    cat2_counts = user_data['二级分类'].value_counts()
                    if len(cat2_counts) > 0:
                        top_cat2_ratio = cat2_counts.iloc[0] / total_records
                        user_category_focus[user_id] = float(top_cat2_ratio)
                    else:
                        user_category_focus[user_id] = 0.0
                else:
                    user_category_focus[user_id] = 0.0
                
                # 最近10%的书籍（用于快速候选生成）
                recent_pct = max(3, int(total_records * 0.1))  # 至少3本
                user_data_sorted = user_data.sort_values('timestamp', ascending=False)
                recent_books = user_data_sorted.head(recent_pct)['book_id'].tolist()
                user_recent_10pct_books[user_id] = [int(b) for b in recent_books]
        
        encoders['user_reborrow_pattern'] = user_reborrow_pattern
        encoders['user_category_focus'] = user_category_focus  
        encoders['user_recent_10pct_books'] = user_recent_10pct_books
        
        with open(os.path.join(output_dir, 'encoders.pkl'), 'wb') as f:
            pickle.dump(encoders, f)
        
        # 保存用户历史记录
        user_history = defaultdict(list)
        for _, row in self.inter_df.iterrows():
            user_history[row['user_id']].append(row['book_id'])
        
        with open(os.path.join(output_dir, 'user_history.pkl'), 'wb') as f:
            pickle.dump(dict(user_history), f)
        
        # 保存item信息
        self.item_df.to_csv(
            os.path.join(output_dir, 'items.csv'), 
            index=False
        )
        
        # 保存原始交互数据
        self.inter_df.to_csv(
            os.path.join(output_dir, 'interactions.csv'), 
            index=False
        )
        
        print("数据保存完成！")
        
        # 打印统计信息
        print("\n=== 数据统计 ===")
        print(f"用户数: {len(self.user_encoder)}")
        print(f"图书数: {len(self.book_encoder)}")
        print(f"训练样本数: {len(train_encoded)}")
        print(f"正样本数: {(train_encoded['label'] == 1).sum()}")
        print(f"负样本数: {(train_encoded['label'] == 0).sum()}")
        print(f"特征维度: {self.feature_sizes}")
        
        return self


def main():
    """主函数"""
    print("=" * 60)
    print("高校图书馆借阅预测推荐系统 - 数据预处理")
    print("=" * 60)
    
    # 创建预处理器
    preprocessor = DataPreprocessor()
    
    # 执行预处理流程
    preprocessor.load_data() \
                .clean_data() \
                .parse_datetime() \
                .user_behavior_analysis() \
                .item_statistics() \
                .build_book_similarity_matrix() \
                .build_category_transitions() \
                .build_next_book_transitions(top_k=20) \
                .identify_new_books() \
                .build_encoders() \
                .generate_training_samples(negative_ratio=4, newbook_sample_ratio=0.2) \
                .save_processed_data()
    
    print("\n" + "=" * 60)
    print("数据预处理完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()

