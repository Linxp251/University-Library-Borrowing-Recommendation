from typing import Dict, Iterable, List, Tuple
import numpy as np


def combine_scores(
    pop_scores: Dict[int, float],
    svd_scores: Dict[int, float],
    rb_scores: Dict[int, float],
    weights: Tuple[float, float, float] = (0.4, 0.6, 0.0)
) -> Dict[int, float]:
    w_pop, w_svd, w_rb = weights
    all_items = set(pop_scores) | set(svd_scores) | set(rb_scores)
    result: Dict[int, float] = {}
    for iid in all_items:
        s = 0.0
        if iid in pop_scores:
            s += w_pop * pop_scores[iid]
        if iid in svd_scores:
            s += w_svd * svd_scores[iid]
        if iid in rb_scores:
            s += w_rb * rb_scores[iid]
        result[iid] = s
    return result


def pick_top1(scores: Dict[int, float], fallback_items: Iterable[int]) -> int:
    if scores:
        return max(scores.items(), key=lambda x: x[1])[0]
    # 回退：取第一个候选
    for iid in fallback_items:
        return int(iid)
    return -1


SEGMENT_WEIGHTS = {
    'low': (0.7, 0.3, 0.0),     # 低活跃：更依赖流行度
    'mid': (0.4, 0.6, 0.0),     # 中活跃：SVD权重大
    'high': (0.2, 0.6, 0.2),    # 高活跃：引入RecBole
    'vhigh': (0.1, 0.5, 0.4),   # 极高活跃：RecBole权重更高
}

# 基于用户行为模式的动态权重调整
BEHAVIOR_WEIGHTS = {
    'specialist': (0.15, 0.40, 0.30, 0.15),  # 专家型：深度模型(SVD+RecBole)+领域专注(cat)
    'explorer': (0.30, 0.25, 0.25, 0.20),     # 探索型：平衡流行度+多样性(text)
    'repeater': (0.20, 0.50, 0.20, 0.10),     # 重复型：强化协同过滤(SVD+ICF)
    'casual': (0.50, 0.20, 0.20, 0.10),       # 随意型：流行度主导
}


def get_weights_for_segment(segment: str) -> Tuple[float, float, float]:
    return SEGMENT_WEIGHTS.get(segment, (0.4, 0.6, 0.0))


def get_weights_for_behavior(behavior: str) -> Tuple[float, float, float, float]:
    """
    返回 (w_pop, w_cf, w_deep, w_content) 四元组权重
    用于动态调整不同信号的融合比例
    """
    return BEHAVIOR_WEIGHTS.get(behavior, (0.35, 0.30, 0.25, 0.10))
