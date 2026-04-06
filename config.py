# -*- coding: utf-8 -*-
"""
特征配置管理
集中管理所有特征列表，确保训练/预测一致性
"""

# ==================== 类别特征 ====================

CATEGORICAL_FEATURES = [
    'user_id_enc', 'book_id_enc', 'gender_enc', 'dept_enc', 
    'grade_enc', 'type_enc', 'category1_enc', 'category2_enc', 
    'publisher_enc', 'author_enc'
]

# DeepFM 使用的类别特征（10个）
DEEPFM_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES

# MultiTask 使用的类别特征（8个）
MULTITASK_CATEGORICAL_FEATURES = [
    'user_id_enc', 'book_id_enc', 'gender_enc', 'dept_enc',
    'category1_enc', 'category2_enc', 'publisher_enc', 'author_enc'
]

# ==================== 连续特征 ====================

# 基础连续特征（17个）
BASE_CONTINUOUS_FEATURES = [
    'renew_count', 'user_total_borrows', 'user_total_renews',
    'book_popularity', 'user_book_renews', 'user_cat1_pref',
    'user_cat2_pref', 'user_author_match', 'user_publisher_match',
    'user_borrow_freq', 'user_diversity', 'user_interval_std',
    'book_trend', 'book_renew_rate', 'dept_cat_pref',
    'dept_cat2_pref', 'grade_cat_pref'
]

# 时序特征（4个）
TEMPORAL_FEATURES = [
    'recent_30d_borrows', 'recent_7d_borrows',
    'days_since_last_borrow', 'borrow_acceleration'
]

# 协同特征（3个）
COLLABORATIVE_FEATURES = [
    'user_dept_similarity', 'book_dept_popularity', 'book_cf_score'
]

# 时间衰减特征（4个，可选）
TEMPORAL_DECAY_FEATURES = [
    'user_cat1_pref_temporal', 'user_cat2_pref_temporal',
    'user_author_match_temporal', 'user_publisher_match_temporal'
]

# ==================== 特征组合函数 ====================

def get_continuous_features(use_temporal=True, use_collab=False, use_decay=False, 
                           model_type='deepfm'):
    """
    获取连续特征列表
    
    参数:
    - use_temporal: 是否使用时序特征
    - use_collab: 是否使用协同特征
    - use_decay: 是否使用时间衰减特征
    - model_type: 'deepfm' 或 'multitask'
    
    返回:
    - 特征列表
    """
    features = BASE_CONTINUOUS_FEATURES.copy()
    
    # MultiTask 模型不使用 renew_count（避免标签泄露）
    if model_type == 'multitask':
        features = [f for f in features if f != 'renew_count']
    
    if use_temporal:
        features.extend(TEMPORAL_FEATURES)
    
    if use_collab:
        features.extend(COLLABORATIVE_FEATURES)
    
    if use_decay:
        features.extend(TEMPORAL_DECAY_FEATURES)
    
    return features


def get_categorical_features(model_type='deepfm'):
    """
    获取类别特征列表
    
    参数:
    - model_type: 'deepfm' 或 'multitask'
    
    返回:
    - 特征列表
    """
    if model_type == 'multitask':
        return MULTITASK_CATEGORICAL_FEATURES
    else:
        return DEEPFM_CATEGORICAL_FEATURES


def get_num_continuous_features(use_temporal=True, use_collab=False, 
                                use_decay=False, model_type='deepfm'):
    """
    获取连续特征数量
    
    参数同 get_continuous_features
    
    返回:
    - 特征数量
    """
    return len(get_continuous_features(use_temporal, use_collab, use_decay, model_type))


# ==================== 特征说明 ====================

FEATURE_DESCRIPTIONS = {
    # 类别特征
    'user_id_enc': '用户ID编码',
    'book_id_enc': '图书ID编码',
    'gender_enc': '性别编码',
    'dept_enc': '院系编码',
    'grade_enc': '年级编码',
    'type_enc': '类型编码',
    'category1_enc': '一级分类编码',
    'category2_enc': '二级分类编码',
    'publisher_enc': '出版社编码',
    'author_enc': '作者编码',
    
    # 基础连续特征
    'renew_count': '续借次数',
    'user_total_borrows': '用户总借阅次数',
    'user_total_renews': '用户总续借次数',
    'book_popularity': '图书流行度',
    'user_book_renews': '用户对该书的续借次数',
    'user_cat1_pref': '用户一级分类偏好',
    'user_cat2_pref': '用户二级分类偏好',
    'user_author_match': '用户作者匹配度',
    'user_publisher_match': '用户出版社匹配度',
    'user_borrow_freq': '用户借阅频率',
    'user_diversity': '用户借阅多样性',
    'user_interval_std': '用户借阅间隔标准差',
    'book_trend': '图书流行度趋势',
    'book_renew_rate': '图书平均续借率',
    'dept_cat_pref': '院系×一级分类偏好',
    'dept_cat2_pref': '院系×二级分类偏好',
    'grade_cat_pref': '年级×一级分类偏好',
    
    # 时序特征
    'recent_30d_borrows': '最近30天借阅数',
    'recent_7d_borrows': '最近7天借阅数',
    'days_since_last_borrow': '距上次借阅天数',
    'borrow_acceleration': '借阅加速度',
    
    # 协同特征
    'user_dept_similarity': '用户在专业内的相似度',
    'book_dept_popularity': '图书在专业的流行度',
    'book_cf_score': '图书协同过滤得分',
    
    # 时间衰减特征
    'user_cat1_pref_temporal': '用户一级分类偏好（时间衰减）',
    'user_cat2_pref_temporal': '用户二级分类偏好（时间衰减）',
    'user_author_match_temporal': '用户作者匹配度（时间衰减）',
    'user_publisher_match_temporal': '用户出版社匹配度（时间衰减）',
}


# ==================== 特征默认值 ====================

FEATURE_DEFAULTS = {
    # 类别特征默认值（未知）
    'user_id_enc': 0,
    'book_id_enc': 0,
    'gender_enc': 0,
    'dept_enc': 0,
    'grade_enc': 0,
    'type_enc': 0,
    'category1_enc': 0,
    'category2_enc': 0,
    'publisher_enc': 0,
    'author_enc': 0,
    
    # 连续特征默认值
    'renew_count': 0,
    'user_total_borrows': 0,
    'user_total_renews': 0,
    'book_popularity': 0,
    'user_book_renews': 0,
    'user_cat1_pref': 0.0,
    'user_cat2_pref': 0.0,
    'user_author_match': 0.0,
    'user_publisher_match': 0.0,
    'user_borrow_freq': 0.0,
    'user_diversity': 0.0,
    'user_interval_std': 0.0,
    'book_trend': 1.0,
    'book_renew_rate': 0.0,
    'dept_cat_pref': 0.0,
    'dept_cat2_pref': 0.0,
    'grade_cat_pref': 0.0,
    'recent_30d_borrows': 0,
    'recent_7d_borrows': 0,
    'days_since_last_borrow': 999,
    'borrow_acceleration': 0.0,
    'user_dept_similarity': 0.0,
    'book_dept_popularity': 0,
    'book_cf_score': 0.0,
}


# ==================== 使用示例 ====================

if __name__ == '__main__':
    print("=" * 80)
    print("特征配置说明")
    print("=" * 80)
    
    # DeepFM 标准模式
    print("\n【DeepFM 标准模式】")
    cat_features = get_categorical_features('deepfm')
    cont_features = get_continuous_features(use_temporal=True, use_collab=False)
    print(f"类别特征数: {len(cat_features)}")
    print(f"连续特征数: {len(cont_features)}")
    print(f"总特征数: {len(cat_features) + len(cont_features)}")
    
    # DeepFM 增强模式
    print("\n【DeepFM 增强模式（协同）】")
    cont_features = get_continuous_features(use_temporal=True, use_collab=True)
    print(f"类别特征数: {len(cat_features)}")
    print(f"连续特征数: {len(cont_features)}")
    print(f"总特征数: {len(cat_features) + len(cont_features)}")
    
    # DeepFM 完整模式
    print("\n【DeepFM 完整模式（协同+时间衰减）】")
    cont_features = get_continuous_features(use_temporal=True, use_collab=True, use_decay=True)
    print(f"类别特征数: {len(cat_features)}")
    print(f"连续特征数: {len(cont_features)}")
    print(f"总特征数: {len(cat_features) + len(cont_features)}")
    
    # MultiTask 模式
    print("\n【MultiTask 标准模式】")
    cat_features = get_categorical_features('multitask')
    cont_features = get_continuous_features(use_temporal=True, use_collab=False, model_type='multitask')
    print(f"类别特征数: {len(cat_features)}")
    print(f"连续特征数: {len(cont_features)}")
    print(f"总特征数: {len(cat_features) + len(cont_features)}")
    
    # 特征列表
    print("\n【连续特征列表（标准）】")
    cont_features = get_continuous_features(use_temporal=True, use_collab=False)
    for i, feat in enumerate(cont_features, 1):
        desc = FEATURE_DESCRIPTIONS.get(feat, '未知')
        print(f"  {i:2d}. {feat:30s} - {desc}")
    
    print("\n" + "=" * 80)
    print("✓ 特征配置加载成功！")
    print("=" * 80)
