# -*- coding: utf-8 -*-
"""
时序特征增强模块
强化推荐系统的时间序列建模能力
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict


class TemporalFeatureExtractor:
    """时序特征提取器"""
    
    def __init__(self, interactions_df):
        """
        初始化
        
        参数:
        - interactions_df: 借阅记录DataFrame
        """
        self.interactions_df = interactions_df.copy()
        
        # 确保时间格式正确
        if '借阅时间' in self.interactions_df.columns:
            self.interactions_df['借阅时间'] = pd.to_datetime(
                self.interactions_df['借阅时间'], errors='coerce'
            )
        if '还书时间' in self.interactions_df.columns:
            self.interactions_df['还书时间'] = pd.to_datetime(
                self.interactions_df['还书时间'], errors='coerce'
            )
        
        self._build_temporal_structures()
    
    def _build_temporal_structures(self):
        """构建时序数据结构"""
        print("构建时序特征数据结构...")
        
        # 用户时间序列
        self.user_timeseries = defaultdict(list)
        for _, row in self.interactions_df.iterrows():
            user_id = row['user_id']
            self.user_timeseries[user_id].append({
                'book_id': row['book_id'],
                'borrow_time': row.get('借阅时间'),
                'return_time': row.get('还书时间'),
                'renew_count': row.get('续借次数', 0)
            })
        
        # 按时间排序
        for user_id in self.user_timeseries:
            self.user_timeseries[user_id].sort(
                key=lambda x: x['borrow_time'] if pd.notna(x['borrow_time']) else pd.Timestamp.min
            )
        
        # 图书时间序列
        self.book_timeseries = defaultdict(list)
        for _, row in self.interactions_df.iterrows():
            book_id = row['book_id']
            self.book_timeseries[book_id].append({
                'user_id': row['user_id'],
                'borrow_time': row.get('借阅时间'),
                'return_time': row.get('还书时间')
            })
        
        print(f"  用户时间序列数: {len(self.user_timeseries)}")
        print(f"  图书时间序列数: {len(self.book_timeseries)}")
    
    def extract_user_temporal_features(self, user_id):
        """
        提取用户时序特征
        
        返回: dict of temporal features
        """
        if user_id not in self.user_timeseries:
            return self._get_default_user_features()
        
        user_records = self.user_timeseries[user_id]
        
        features = {}
        
        # 1. 借阅频率特征
        features.update(self._extract_frequency_features(user_records))
        
        # 2. 借阅间隔特征
        features.update(self._extract_interval_features(user_records))
        
        # 3. 时间趋势特征
        features.update(self._extract_trend_features(user_records))
        
        # 4. 周期性特征
        features.update(self._extract_periodicity_features(user_records))
        
        # 5. 最近行为特征
        features.update(self._extract_recent_behavior_features(user_records))
        
        return features
    
    def _extract_frequency_features(self, records):
        """提取频率特征"""
        if not records:
            return {
                'borrow_frequency_7d': 0,
                'borrow_frequency_30d': 0,
                'borrow_frequency_90d': 0,
                'borrow_frequency_overall': 0
            }
        
        now = pd.Timestamp.now()
        
        # 统计不同时间窗口的借阅次数
        count_7d = sum(
            1 for r in records 
            if pd.notna(r['borrow_time']) and (now - r['borrow_time']).days <= 7
        )
        count_30d = sum(
            1 for r in records 
            if pd.notna(r['borrow_time']) and (now - r['borrow_time']).days <= 30
        )
        count_90d = sum(
            1 for r in records 
            if pd.notna(r['borrow_time']) and (now - r['borrow_time']).days <= 90
        )
        
        # 计算整体时间跨度
        valid_times = [r['borrow_time'] for r in records if pd.notna(r['borrow_time'])]
        if valid_times:
            time_span_days = (max(valid_times) - min(valid_times)).days + 1
            overall_frequency = len(records) / max(time_span_days, 1)
        else:
            overall_frequency = 0
        
        return {
            'borrow_frequency_7d': count_7d,
            'borrow_frequency_30d': count_30d,
            'borrow_frequency_90d': count_90d,
            'borrow_frequency_overall': overall_frequency
        }
    
    def _extract_interval_features(self, records):
        """提取借阅间隔特征"""
        if len(records) < 2:
            return {
                'avg_borrow_interval': 0,
                'std_borrow_interval': 0,
                'min_borrow_interval': 0,
                'max_borrow_interval': 0
            }
        
        # 计算相邻借阅的时间间隔
        intervals = []
        for i in range(1, len(records)):
            if pd.notna(records[i]['borrow_time']) and pd.notna(records[i-1]['borrow_time']):
                interval = (records[i]['borrow_time'] - records[i-1]['borrow_time']).days
                intervals.append(interval)
        
        if not intervals:
            return {
                'avg_borrow_interval': 0,
                'std_borrow_interval': 0,
                'min_borrow_interval': 0,
                'max_borrow_interval': 0
            }
        
        return {
            'avg_borrow_interval': np.mean(intervals),
            'std_borrow_interval': np.std(intervals),
            'min_borrow_interval': np.min(intervals),
            'max_borrow_interval': np.max(intervals)
        }
    
    def _extract_trend_features(self, records):
        """提取时间趋势特征"""
        if len(records) < 2:
            return {
                'borrow_trend': 0,  # 0: 无趋势, 1: 上升, -1: 下降
                'recent_acceleration': 0  # 最近是否加速借阅
            }
        
        # 计算前半段和后半段的平均借阅频率
        mid = len(records) // 2
        first_half = records[:mid]
        second_half = records[mid:]
        
        def calc_frequency(recs):
            if not recs:
                return 0
            valid_times = [r['borrow_time'] for r in recs if pd.notna(r['borrow_time'])]
            if len(valid_times) < 2:
                return 0
            time_span = (max(valid_times) - min(valid_times)).days + 1
            return len(recs) / max(time_span, 1)
        
        freq_first = calc_frequency(first_half)
        freq_second = calc_frequency(second_half)
        
        # 趋势
        if freq_second > freq_first * 1.2:
            trend = 1
        elif freq_second < freq_first * 0.8:
            trend = -1
        else:
            trend = 0
        
        # 最近加速（最近30天 vs 之前30天）
        now = pd.Timestamp.now()
        recent_30d = sum(
            1 for r in records 
            if pd.notna(r['borrow_time']) and (now - r['borrow_time']).days <= 30
        )
        prev_30d = sum(
            1 for r in records 
            if pd.notna(r['borrow_time']) and 30 < (now - r['borrow_time']).days <= 60
        )
        
        acceleration = 1 if recent_30d > prev_30d else 0
        
        return {
            'borrow_trend': trend,
            'recent_acceleration': acceleration
        }
    
    def _extract_periodicity_features(self, records):
        """提取周期性特征"""
        # 统计借阅的月份分布
        month_counts = defaultdict(int)
        for r in records:
            if pd.notna(r['borrow_time']):
                month_counts[r['borrow_time'].month] += 1
        
        # 检测是否有明显的季节性（如考试季）
        exam_months = [1, 6, 7, 12]
        exam_month_borrows = sum(month_counts[m] for m in exam_months)
        total_borrows = len(records)
        
        exam_season_ratio = exam_month_borrows / total_borrows if total_borrows > 0 else 0
        
        return {
            'exam_season_ratio': exam_season_ratio,
            'has_periodicity': 1 if exam_season_ratio > 0.5 else 0
        }
    
    def _extract_recent_behavior_features(self, records):
        """提取最近行为特征"""
        now = pd.Timestamp.now()
        
        # 最近一次借阅距今天数
        valid_times = [r['borrow_time'] for r in records if pd.notna(r['borrow_time'])]
        if valid_times:
            days_since_last = (now - max(valid_times)).days
        else:
            days_since_last = 999
        
        # 最近7天借阅的书籍数
        recent_7d_books = set(
            r['book_id'] for r in records 
            if pd.notna(r['borrow_time']) and (now - r['borrow_time']).days <= 7
        )
        
        # 最近30天的平均借阅时长
        recent_durations = []
        for r in records:
            if (pd.notna(r['borrow_time']) and pd.notna(r['return_time']) and
                (now - r['borrow_time']).days <= 30):
                duration = (r['return_time'] - r['borrow_time']).days
                recent_durations.append(duration)
        
        avg_recent_duration = np.mean(recent_durations) if recent_durations else 0
        
        return {
            'days_since_last_borrow': days_since_last,
            'recent_7d_unique_books': len(recent_7d_books),
            'avg_recent_30d_duration': avg_recent_duration
        }
    
    def _get_default_user_features(self):
        """返回默认用户特征"""
        return {
            'borrow_frequency_7d': 0,
            'borrow_frequency_30d': 0,
            'borrow_frequency_90d': 0,
            'borrow_frequency_overall': 0,
            'avg_borrow_interval': 0,
            'std_borrow_interval': 0,
            'min_borrow_interval': 0,
            'max_borrow_interval': 0,
            'borrow_trend': 0,
            'recent_acceleration': 0,
            'exam_season_ratio': 0,
            'has_periodicity': 0,
            'days_since_last_borrow': 999,
            'recent_7d_unique_books': 0,
            'avg_recent_30d_duration': 0
        }
    
    def extract_book_temporal_features(self, book_id):
        """
        提取图书时序特征
        
        返回: dict of temporal features
        """
        if book_id not in self.book_timeseries:
            return self._get_default_book_features()
        
        book_records = self.book_timeseries[book_id]
        
        features = {}
        
        # 1. 最近热度
        now = pd.Timestamp.now()
        recent_7d = sum(
            1 for r in book_records 
            if pd.notna(r['borrow_time']) and (now - r['borrow_time']).days <= 7
        )
        recent_30d = sum(
            1 for r in book_records 
            if pd.notna(r['borrow_time']) and (now - r['borrow_time']).days <= 30
        )
        
        features['book_popularity_7d'] = recent_7d
        features['book_popularity_30d'] = recent_30d
        
        # 2. 热度趋势
        prev_30d = sum(
            1 for r in book_records 
            if pd.notna(r['borrow_time']) and 30 < (now - r['borrow_time']).days <= 60
        )
        features['book_trend'] = 1 if recent_30d > prev_30d else 0
        
        # 3. 距离上次被借阅的天数
        valid_times = [r['borrow_time'] for r in book_records if pd.notna(r['borrow_time'])]
        if valid_times:
            features['days_since_last_borrowed'] = (now - max(valid_times)).days
        else:
            features['days_since_last_borrowed'] = 999
        
        return features
    
    def _get_default_book_features(self):
        """返回默认图书特征"""
        return {
            'book_popularity_7d': 0,
            'book_popularity_30d': 0,
            'book_trend': 0,
            'days_since_last_borrowed': 999
        }
    
    def calculate_time_decay_weight(self, borrow_time, half_life_days=90):
        """
        计算时间衰减权重
        
        参数:
        - borrow_time: 借阅时间
        - half_life_days: 半衰期（天），默认90天
        
        返回: 衰减权重 (0, 1]
        """
        if pd.isna(borrow_time):
            return 0.01
        
        now = pd.Timestamp.now()
        days_elapsed = (now - borrow_time).days
        
        # 指数衰减: weight = 0.5 ^ (days / half_life)
        weight = 0.5 ** (days_elapsed / half_life_days)
        
        return max(weight, 0.01)  # 最小权重0.01
    
    def get_user_book_interaction_sequence(self, user_id, book_id):
        """
        获取用户对特定图书的交互序列
        
        返回: List[dict] 按时间排序的交互记录
        """
        if user_id not in self.user_timeseries:
            return []
        
        user_records = self.user_timeseries[user_id]
        book_interactions = [r for r in user_records if r['book_id'] == book_id]
        
        return book_interactions
    
    def calculate_reborrow_probability(self, user_id, book_id):
        """
        基于时序模式计算重复借阅概率
        
        返回: 概率值 [0, 1]
        """
        interactions = self.get_user_book_interaction_sequence(user_id, book_id)
        
        if not interactions:
            return 0.0
        
        # 如果只借过一次
        if len(interactions) == 1:
            # 基于时间衰减
            last_time = interactions[0]['borrow_time']
            weight = self.calculate_time_decay_weight(last_time, half_life_days=60)
            return weight * 0.3  # 基础概率较低
        
        # 如果借过多次
        else:
            # 计算平均借阅间隔
            intervals = []
            for i in range(1, len(interactions)):
                if pd.notna(interactions[i]['borrow_time']) and pd.notna(interactions[i-1]['borrow_time']):
                    interval = (interactions[i]['borrow_time'] - interactions[i-1]['borrow_time']).days
                    intervals.append(interval)
            
            if intervals:
                avg_interval = np.mean(intervals)
                last_time = interactions[-1]['borrow_time']
                
                if pd.notna(last_time):
                    now = pd.Timestamp.now()
                    days_since_last = (now - last_time).days
                    
                    # 如果接近平均间隔，概率较高
                    if days_since_last >= avg_interval * 0.8:
                        return 0.7 + (len(interactions) * 0.05)  # 最高0.95
                    else:
                        return 0.3
            
            return 0.5

