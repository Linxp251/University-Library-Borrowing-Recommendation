"""
用户行为模式识别与分类
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Set
from collections import Counter, defaultdict

def classify_user_behavior(train_df: pd.DataFrame, items_df: pd.DataFrame) -> Dict[int, str]:
    """
    基于行为模式对用户进行精细分类
    
    返回：user_id -> behavior_type 映射
    行为类型：
    - 'specialist': 专一型（集中在少数类别）
    - 'explorer': 探索型（广泛尝试不同类别）
    - 'repeater': 续借型（高重复率）
    - 'series_follower': 系列追踪型（按系列/作者借阅）
    - 'periodic': 周期型（有明显时间模式）
    - 'casual': 随意型（无明显模式）
    """
    user_behavior = {}
    
    # 准备物品元数据
    item_cat1 = items_df.set_index('book_id')['一级分类'].to_dict() if '一级分类' in items_df.columns else {}
    item_cat2 = items_df.set_index('book_id')['二级分类'].to_dict() if '二级分类' in items_df.columns else {}
    item_author = items_df.set_index('book_id')['作者'].to_dict() if '作者' in items_df.columns else {}
    
    # 按用户分组
    user_groups = train_df.groupby('user_id')
    
    for uid, group in user_groups:
        items = group['book_id'].tolist()
        timestamps = pd.to_datetime(group['timestamp']) if 'timestamp' in group.columns else None
        
        # 计算各种指标
        n_items = len(items)
        n_unique = len(set(items))
        
        if n_items < 3:  # 数据太少，归为casual
            user_behavior[uid] = 'casual'
            continue
        
        # 1. 重复率
        repeat_rate = 1 - (n_unique / n_items)
        
        # 2. 类别集中度
        cat1_counts = Counter([item_cat1.get(i, 'unknown') for i in items])
        cat2_counts = Counter([item_cat2.get(i, 'unknown') for i in items])
        
        # 计算类别熵（熵越小越集中）
        def entropy(counts):
            total = sum(counts.values())
            if total == 0:
                return 0
            probs = [c/total for c in counts.values()]
            return -sum(p * np.log(p + 1e-10) for p in probs)
        
        cat1_entropy = entropy(cat1_counts)
        cat2_entropy = entropy(cat2_counts)
        
        # 3. 作者集中度
        author_counts = Counter([item_author.get(i, 'unknown') for i in items])
        author_entropy = entropy(author_counts)
        
        # 4. 时间模式（如果有时间戳）
        has_periodic = False
        if timestamps is not None and len(timestamps) > 5:
            # 计算借阅间隔
            intervals = timestamps.diff().dt.days.dropna()
            if len(intervals) > 3:
                # 检查是否有规律的间隔
                interval_std = intervals.std()
                interval_mean = intervals.mean()
                if interval_mean > 0:
                    cv = interval_std / interval_mean  # 变异系数
                    has_periodic = cv < 0.5  # 变异系数小说明有规律
        
        # 5. 判断用户类型
        if repeat_rate > 0.4:
            user_behavior[uid] = 'repeater'
        elif has_periodic:
            user_behavior[uid] = 'periodic'
        elif cat1_entropy < 1.5 or cat2_entropy < 2.0:
            user_behavior[uid] = 'specialist'
        elif author_entropy < 2.0 and len(author_counts) > 1:
            user_behavior[uid] = 'series_follower'
        elif cat1_entropy > 2.5 and n_unique / n_items > 0.8:
            user_behavior[uid] = 'explorer'
        else:
            user_behavior[uid] = 'casual'
    
    return user_behavior


def get_behavior_specific_candidates(
    uid: int,
    behavior_type: str,
    user_hist: List[int],
    items_df: pd.DataFrame,
    train_df: pd.DataFrame,
    top_k: int = 100
) -> List[int]:
    """
    根据用户行为类型生成专门的候选集
    """
    candidates = []
    
    if behavior_type == 'repeater':
        # 续借型：优先推荐历史借过的书
        hist_counts = Counter(user_hist)
        # 按借阅次数排序
        candidates = [item for item, _ in hist_counts.most_common(top_k)]
        
    elif behavior_type == 'specialist':
        # 专一型：推荐同类别的热门书籍
        if len(user_hist) > 0 and '一级分类' in items_df.columns:
            recent_items = user_hist[-10:]  # 最近10本
            recent_cats = []
            for item in recent_items:
                if item in items_df['book_id'].values:
                    cat = items_df[items_df['book_id'] == item]['一级分类'].iloc[0]
                    recent_cats.append(cat)
            
            if recent_cats:
                # 找最常见的类别
                top_cat = Counter(recent_cats).most_common(1)[0][0]
                # 该类别下的热门书籍
                cat_items = items_df[items_df['一级分类'] == top_cat]['book_id'].tolist()
                # 按流行度排序（需要计算）
                item_pop = train_df['book_id'].value_counts()
                cat_items_sorted = sorted(cat_items, key=lambda x: item_pop.get(x, 0), reverse=True)
                candidates = cat_items_sorted[:top_k]
    
    elif behavior_type == 'series_follower':
        # 系列追踪型：推荐同作者的书
        if len(user_hist) > 0 and '作者' in items_df.columns:
            recent_items = user_hist[-5:]  # 最近5本
            recent_authors = []
            for item in recent_items:
                if item in items_df['book_id'].values:
                    author = items_df[items_df['book_id'] == item]['作者'].iloc[0]
                    recent_authors.append(author)
            
            if recent_authors:
                # 找最常见的作者
                top_author = Counter(recent_authors).most_common(1)[0][0]
                # 该作者的其他书籍
                author_items = items_df[items_df['作者'] == top_author]['book_id'].tolist()
                # 去除已借过的
                author_items = [i for i in author_items if i not in set(user_hist)]
                candidates = author_items[:top_k]
    
    elif behavior_type == 'explorer':
        # 探索型：推荐不同类别的新书
        if '一级分类' in items_df.columns:
            # 找出用户没有尝试过的类别
            user_cats = set()
            for item in user_hist:
                if item in items_df['book_id'].values:
                    cat = items_df[items_df['book_id'] == item]['一级分类'].iloc[0]
                    user_cats.add(cat)
            
            all_cats = set(items_df['一级分类'].unique())
            new_cats = all_cats - user_cats
            
            if new_cats:
                # 从新类别中选择热门书籍
                new_cat_items = items_df[items_df['一级分类'].isin(new_cats)]['book_id'].tolist()
                item_pop = train_df['book_id'].value_counts()
                new_cat_items_sorted = sorted(new_cat_items, key=lambda x: item_pop.get(x, 0), reverse=True)
                candidates = new_cat_items_sorted[:top_k]
    
    elif behavior_type == 'periodic':
        # 周期型：根据时间模式推荐
        # 这里简化处理，推荐最近借阅高峰期的热门书
        if 'timestamp' in train_df.columns:
            recent_df = train_df[train_df['user_id'] == uid].tail(20)
            if len(recent_df) > 0:
                # 找出这个用户最近的借阅物品
                recent_user_items = recent_df['book_id'].tolist()
                # 找相似时期其他用户借的书
                time_window = pd.Timedelta(days=30)
                max_time = recent_df['timestamp'].max()
                similar_time_df = train_df[
                    (train_df['timestamp'] >= max_time - time_window) &
                    (train_df['timestamp'] <= max_time + time_window)
                ]
                time_popular = similar_time_df['book_id'].value_counts().head(top_k * 2)
                candidates = [i for i in time_popular.index if i not in set(user_hist)][:top_k]
    
    # 如果没有生成足够的候选，用通用流行度补充
    if len(candidates) < top_k:
        item_pop = train_df['book_id'].value_counts()
        popular_items = [i for i in item_pop.index if i not in set(candidates) and i not in set(user_hist)]
        candidates.extend(popular_items[:top_k - len(candidates)])
    
    return candidates[:top_k]


def compute_behavior_similarity(uid1: int, uid2: int, user_behaviors: Dict[int, str]) -> float:
    """
    计算两个用户的行为相似度
    """
    b1 = user_behaviors.get(uid1, 'casual')
    b2 = user_behaviors.get(uid2, 'casual')
    
    if b1 == b2:
        return 1.0
    elif b1 in ['specialist', 'series_follower'] and b2 in ['specialist', 'series_follower']:
        return 0.7
    elif b1 in ['explorer', 'periodic'] and b2 in ['explorer', 'periodic']:
        return 0.6
    else:
        return 0.3


def time_aware_weight(timestamp: pd.Timestamp, reference_time: pd.Timestamp, decay_rate: float = 0.95) -> float:
    """
    计算时间感知权重，最近的交互权重更高
    """
    if pd.isna(timestamp) or pd.isna(reference_time):
        return 1.0
    
    days_diff = (reference_time - timestamp).days
    if days_diff < 0:
        return 1.0
    
    # 指数衰减
    return decay_rate ** (days_diff / 7)  # 每周衰减到原来的decay_rate


def extract_temporal_features(user_df: pd.DataFrame) -> Dict[str, float]:
    """
    提取用户的时间特征
    """
    features = {}
    
    if 'timestamp' not in user_df.columns or len(user_df) < 2:
        return features
    
    timestamps = pd.to_datetime(user_df['timestamp'])
    
    # 1. 平均借阅间隔
    intervals = timestamps.diff().dt.days.dropna()
    if len(intervals) > 0:
        features['avg_interval'] = intervals.mean()
        features['std_interval'] = intervals.std()
        features['min_interval'] = intervals.min()
        features['max_interval'] = intervals.max()
    
    # 2. 活跃时段（一天中的小时）
    hours = timestamps.dt.hour
    features['preferred_hour'] = hours.mode()[0] if len(hours) > 0 else 12
    features['hour_std'] = hours.std()
    
    # 3. 活跃星期
    weekdays = timestamps.dt.dayofweek
    features['preferred_weekday'] = weekdays.mode()[0] if len(weekdays) > 0 else 0
    
    # 4. 趋势（借阅频率是否增加）
    if len(timestamps) > 5:
        first_half = intervals[:len(intervals)//2]
        second_half = intervals[len(intervals)//2:]
        if len(first_half) > 0 and len(second_half) > 0:
            trend = second_half.mean() - first_half.mean()
            features['trend'] = trend
    
    return features
