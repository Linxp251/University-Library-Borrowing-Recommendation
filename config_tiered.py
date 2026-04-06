# -*- coding: utf-8 -*-
"""
分层推荐系统配置文件
"""

# ========== 分层推荐配置 ==========

# 选择预设配置：'default', 'aggressive', 'conservative'
PRESET = 'default'

# 自定义配置（会覆盖预设）
TIERED_RECOMMENDATION_CONFIG = {
    # ===== 层级开关 =====
    'enable_tier1': True,   # 极高置信度层
    'enable_tier2': True,   # 高置信度层
    'enable_tier4': True,   # 保底策略
    
    # ===== Tier 1 阈值（极高置信度）=====
    # 策略1.1: 深度复借
    'tier1_min_reborrow_count': 3,      # 最少借阅次数
    'tier1_min_reborrow_ratio': 0.15,   # 最小占比（15%）
    'tier1_min_days_since': 180,        # 最近借阅距今天数（180天）
    
    # 策略1.2: 单书依赖
    'tier1_single_book_ratio': 0.60,    # 单书占比阈值（60%）
    'tier1_min_total_borrows': 5,       # 最少总借阅次数
    'tier1_min_renews': 2,              # 最少续借次数
    
    # 策略1.3: 系列续集
    'tier1_min_series_count': 2,        # 已借阅同系列最少册数
    
    # ===== Tier 2 阈值（高置信度）=====
    # 策略2.1: 高分复借
    'tier2_min_model_score': 0.75,      # DeepFM最低预测分
    'tier2_min_history_quantile': 0.70, # 历史排名阈值（前30%）
    
    # 策略2.2: 强协同过滤
    'tier2_min_cf_score': 0.70,         # 协同过滤最低得分
}

# ========== 预设配置 ==========

PRESETS = {
    'default': {
        'tier1_min_reborrow_count': 3,
        'tier1_min_reborrow_ratio': 0.15,
        'tier1_min_days_since': 180,
        'tier1_single_book_ratio': 0.60,
        'tier1_min_total_borrows': 5,
        'tier1_min_renews': 2,
        'tier1_min_series_count': 2,
        'tier2_min_model_score': 0.75,
        'tier2_min_history_quantile': 0.70,
        'tier2_min_cf_score': 0.70,
    },
    
    'aggressive': {
        # 更激进：覆盖更多用户，可能牺牲少量准确率
        'tier1_min_reborrow_count': 2,
        'tier1_min_reborrow_ratio': 0.10,
        'tier1_min_days_since': 270,
        'tier1_single_book_ratio': 0.50,
        'tier1_min_total_borrows': 4,
        'tier1_min_renews': 1,
        'tier1_min_series_count': 1,
        'tier2_min_model_score': 0.70,
        'tier2_min_history_quantile': 0.60,
        'tier2_min_cf_score': 0.65,
    },
    
    'conservative': {
        # 更保守：只在极高把握时触发，确保准确率
        'tier1_min_reborrow_count': 4,
        'tier1_min_reborrow_ratio': 0.20,
        'tier1_min_days_since': 120,
        'tier1_single_book_ratio': 0.70,
        'tier1_min_total_borrows': 6,
        'tier1_min_renews': 3,
        'tier1_min_series_count': 3,
        'tier2_min_model_score': 0.80,
        'tier2_min_history_quantile': 0.80,
        'tier2_min_cf_score': 0.75,
    }
}

def get_config():
    """获取最终配置"""
    # 从预设开始
    config = PRESETS.get(PRESET, PRESETS['default']).copy()
    
    # 应用自定义配置
    config.update(TIERED_RECOMMENDATION_CONFIG)
    
    return config


if __name__ == '__main__':
    print("=" * 60)
    print("分层推荐系统配置")
    print("=" * 60)
    print(f"\n当前预设: {PRESET}")
    print("\n最终配置:")
    
    config = get_config()
    for key, value in config.items():
        print(f"  {key:30s}: {value}")
    
    print("\n" + "=" * 60)
    print("提示：修改 PRESET 或 TIERED_RECOMMENDATION_CONFIG 来调整配置")
    print("=" * 60)

