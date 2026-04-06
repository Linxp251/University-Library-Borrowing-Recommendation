# -*- coding: utf-8 -*-
"""
高校图书馆借阅预测推荐系统 - 生成推荐结果
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import pickle
import os
from collections import defaultdict
import re
import sys
import io

# 设置标准输出为 UTF-8 编码（解决 Windows 控制台 emoji 显示问题）
try:
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, OSError):
    # 如果 reconfigure 不可用或失败，尝试替代方法
    pass

def safe_print(text):
    """安全打印函数，避免 Unicode 编码错误"""
    try:
        print(text)
    except UnicodeEncodeError:
        # 如果出现编码错误，移除 emoji 字符
        import re
        # 移除 emoji 和其他非 BMP 字符
        text_clean = re.sub(r'[^\u0000-\uFFFF]', '', text)
        print(text_clean)

from model import DeepFM
from last_book_predictor import LastBookReBorrowPredictor
from temporal_features import TemporalFeatureExtractor

# 尝试导入多任务模型（可选）
try:
    from model_multitask import MultiTaskDeepFM
    MULTITASK_AVAILABLE = True
except ImportError:
    MULTITASK_AVAILABLE = False
    print("⚠️  多任务模型不可用，将使用标准DeepFM模型")


# ========== 并行处理辅助函数 ==========
def _predict_single_user(user_id, model, encoders, norm_params, user_history, 
                        items_df, interactions_df, use_model, 
                        last_book_predictor, temporal_extractor,
                        user_profiles=None, user_types=None, user_features_cache=None):
    """
    为单个用户生成推荐（用于并行处理，支持融合模式）
    
    🔥 V4优化：添加user_features_cache参数（协同过滤加速）
    """
    decision_log = {}
    
    # 获取用户画像和类型
    user_profile = user_profiles.get(user_id) if user_profiles else None
    user_type = user_types.get(user_id) if user_types else None
    
    recommended_book = predict_for_user(
        user_id, model, encoders, norm_params,
        user_history, items_df, interactions_df,
        use_model=use_model,
        decision_log=decision_log,
        last_book_predictor=last_book_predictor,
        temporal_extractor=temporal_extractor,
        user_profile=user_profile,
        user_type=user_type,
        user_features_cache=user_features_cache
    )
    return user_id, recommended_book


def _parse_timestamp(dt_str: str) -> int:
    """将日期时间字符串规范化为秒级时间戳，兼容无空格格式。"""
    try:
        # 兼容如 2021-12-1715:43:45 → 2021-12-17 15:43:45
        if isinstance(dt_str, str) and len(dt_str) >= 19 and dt_str[10] != ' ':
            dt_str = dt_str[:10] + ' ' + dt_str[10:]
        return int(pd.to_datetime(dt_str, errors='coerce').value // 10**9)
    except Exception:
        return 0


# ===== 系列解析辅助 =====
_CN_NUM = {
    '零': 0, '〇': 0, '○': 0, 'O': 0,
    '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9,
    '十': 10, '百': 100
}

def _cn_digits_to_int(s: str) -> int:
    # 处理常见中文数字（仅到百位，覆盖常见“第十册”等模式）
    if s.isdigit():
        return int(s)
    total = 0
    unit = 1
    num = 0
    has_ten = False
    for ch in reversed(s):
        if ch in ['十', '百']:
            unit = _CN_NUM.get(ch, 1)
            if num == 0:
                num = 1  # “十”作为10，“百”作为100
            total += num * unit
            num = 0
            has_ten = True
        else:
            num = _CN_NUM.get(ch, 0)
            if not has_ten:
                total += num
            else:
                # 已处理过进位的情况
                total += num
                has_ten = False
                num = 0
    return total if total > 0 else (num if num > 0 else 0)


def extract_series_info(title: str):
    """解析题名中的系列信息，返回 (series_key, index) 或 (None, None)。"""
    if not isinstance(title, str) or len(title) == 0:
        return None, None
    t = title
    # 排除“版”相关以免误判
    # 模式1：第X册/卷/集/部/篇
    m = re.search(r"第([一二三四五六七八九十两百〇零\d]+)[册卷集部篇]", t)
    if m:
        idx = _cn_digits_to_int(m.group(1))
        key = re.sub(r"第([一二三四五六七八九十两百〇零\d]+)[册卷集部篇]", "", t).strip()
        return key, idx if idx > 0 else None
    # 模式2：上/中/下 册
    m = re.search(r"([上下中])[册卷集部篇]?", t)
    if m:
        mapping = {'上': 1, '中': 2, '下': 3}
        idx = mapping.get(m.group(1))
        key = re.sub(r"([上下中])[册卷集部篇]?", "", t).strip()
        return key, idx
    # 模式3：数字 + 册/卷/集
    m = re.search(r"(\d+)[册卷集部篇]", t)
    if m:
        idx = int(m.group(1))
        key = re.sub(r"(\d+)[册卷集部篇]", "", t).strip()
        return key, idx
    return None, None


def load_model_and_data(model_path='final_deepfm_model.pth', 
                       data_dir='processed_data',
                       use_multitask=True):
    """
    加载训练好的模型和数据
    
    参数:
    - model_path: 标准DeepFM模型路径
    - data_dir: 数据目录
    - use_multitask: 是否优先使用多任务模型（如果存在）
    """
    print("正在加载模型和数据...")
    
    # 检查是否有多任务模型
    model_type = 'standard'
    multitask_paths = ['best_multitask_model.pth', 'final_multitask_model.pth']
    
    if use_multitask and MULTITASK_AVAILABLE:
        for mt_path in multitask_paths:
               if os.path.exists(mt_path):
                   model_path = mt_path
                   model_type = 'multitask'
                   safe_print(f"🎯 检测到多任务模型: {mt_path}")
                   break
    
    # 加载模型（根据设备映射权重以避免CUDA反序列化错误）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(model_path, map_location=device)
    
    # 加载编码器
    with open(os.path.join(data_dir, 'encoders.pkl'), 'rb') as f:
        encoders = pickle.load(f)
    
    # 🔥 加载协同特征（如果存在）
    collab_features_path = os.path.join(data_dir, 'collaborative_features.pkl')
    if os.path.exists(collab_features_path):
        with open(collab_features_path, 'rb') as f:
            collab_features = pickle.load(f)
        # 合并到 encoders
        encoders['dept_similarity'] = collab_features.get('dept_similarity', {})
        encoders['dept_book_pop'] = collab_features.get('dept_book_pop', {})
        encoders['cf_scores'] = collab_features.get('cf_scores', {})
        print("✅ 协同特征已加载")
    else:
        print("⚠️  未找到协同特征文件，将使用默认值0")
    
    # 加载归一化参数
    with open(os.path.join(data_dir, 'norm_params.pkl'), 'rb') as f:
        norm_params = pickle.load(f)
    
    # 加载图书信息（以预处理时固化版本为准）
    items_df = pd.read_csv(os.path.join(data_dir, 'items.csv'))
    
    # 加载全局交互数据（用于计算群组热度等统计）
    global_interactions_df = pd.read_csv(os.path.join(data_dir, 'interactions.csv'))
    
    # 根据模型类型创建模型
    if model_type == 'multitask':
        safe_print("📦 创建多任务DeepFM模型...")
        
        # 检查checkpoint中的特征数量，决定是否兼容
        if 'feature_sizes' in checkpoint:
            feature_sizes = checkpoint['feature_sizes']
            print(f"  从checkpoint加载feature_sizes: {feature_sizes}")
            print(f"  checkpoint特征数量: {len(feature_sizes)}")
            
            # 检查与当前encoders的兼容性
            if len(feature_sizes) == 6:
                print("  ⚠️  检测到旧版本多任务模型(6个特征)，不兼容当前encoders(10个特征)")
                print("  ⚠️  降级使用标准DeepFM模型")
                model_type = 'standard'  # 降级到标准模型
            elif len(feature_sizes) != 10:
                print(f"  ⚠️  feature_sizes数量({len(feature_sizes)})与预期(10)不匹配")
                print("  ⚠️  降级使用标准DeepFM模型")
                model_type = 'standard'  # 降级到标准模型
        else:
            print("  ⚠️  checkpoint中未找到feature_sizes")
            print("  ⚠️  降级使用标准DeepFM模型")
            model_type = 'standard'  # 降级到标准模型
    
    # 🔥 从checkpoint推断连续特征数量
    num_cont_features = checkpoint.get('num_continuous_features', None)
    if num_cont_features is None:
        # 尝试从模型权重推断
        if 'continuous_linear.weight' in checkpoint.get('model_state_dict', {}):
            num_cont_features = checkpoint['model_state_dict']['continuous_linear.weight'].shape[1]
            print(f"  从模型权重推断连续特征数: {num_cont_features}")
        else:
            num_cont_features = 14  # 默认值
            print(f"  使用默认连续特征数: {num_cont_features}")
    else:
        print(f"  从checkpoint读取连续特征数: {num_cont_features}")
    
    # 创建模型
    if model_type == 'multitask':
        # 多任务模型（已验证兼容性）
        text_dim = checkpoint.get('text_embedding_dim', 128)
        
        model = MultiTaskDeepFM(
            feature_sizes=feature_sizes,
            embedding_size=checkpoint.get('embedding_size', 32),
            hidden_dims=checkpoint.get('hidden_dims', [768, 384, 192]),
            num_continuous_features=num_cont_features,
            text_embedding_dim=text_dim,
            use_attention=True,
            use_residual=True,
            use_cuda=torch.cuda.is_available(),
            verbose=False
        )
        print("✓ 多任务DeepFM模型创建完成")
    else:
        # 标准DeepFM模型
        safe_print("📦 创建标准DeepFM模型...")
        
        # 检查是否需要重新加载checkpoint（如果是从multitask降级的）
        if model_path.endswith('multitask_model.pth'):
            # 尝试加载标准模型
            standard_path = 'final_deepfm_model.pth'
            if os.path.exists(standard_path):
                print(f"  检测到多任务模型不兼容，切换到标准模型: {standard_path}")
                checkpoint = torch.load(standard_path, map_location=device)
                # 重新推断特征数
                if 'continuous_linear.weight' in checkpoint.get('model_state_dict', {}):
                    num_cont_features = checkpoint['model_state_dict']['continuous_linear.weight'].shape[1]
                    print(f"  重新推断连续特征数: {num_cont_features}")
            else:
                print("  ⚠️  未找到标准模型文件，使用默认参数")
        
        model = DeepFM(
            feature_sizes=encoders['feature_sizes'],
            embedding_size=checkpoint.get('embedding_size', 16),
            hidden_dims=checkpoint.get('hidden_dims', [512, 256, 128]),
            dropout=[0.3, 0.3, 0.3],
            num_continuous_features=num_cont_features,
            use_attention=True,
            use_residual=True,
            use_cuda=torch.cuda.is_available(),
            verbose=False
        )
        print("✓ 标准DeepFM模型创建完成")
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 确保模型在正确的设备上
    if torch.cuda.is_available():
        model = model.cuda()
        print("模型已移至 CUDA")
    else:
        model = model.cpu()
        print("模型使用 CPU")
    
    print("模型和数据加载完成")
    
    return model, encoders, norm_params, items_df, global_interactions_df


def load_inference_data(train_path='inter_merged_enriched.csv',
                        user_info_path='data/user.csv',
                        num_target_users=None):
    """
    加载预测所需数据
    
    修改说明：
    - 从训练集中选择用户作为预测目标（默认所有用户）
    - 使用时间序列方式，预测这些用户的下一次借阅
    """
    print("\n📊 从训练集中选择预测目标用户")
    print("=" * 60)
    
    # 1. 加载训练集数据
    print(f"1. 加载训练集数据: {train_path}...")
    train_df = pd.read_csv(train_path)
    print(f"   总记录数: {len(train_df)}")
    print(f"   总用户数: {train_df['user_id'].nunique()}")
    
    # 2. 统计每个用户的借阅次数，选择用户
    user_borrow_counts = train_df['user_id'].value_counts()
    if num_target_users is None:
        print(f"2. 使用所有用户（共{len(user_borrow_counts)}个）...")
        target_users = sorted(user_borrow_counts.index.tolist())
    else:
        print(f"2. 选择借阅记录最多的{num_target_users}个用户...")
        target_users = sorted(user_borrow_counts.head(num_target_users).index.tolist())
    print(f"   目标用户数: {len(target_users)}")
    print(f"   目标用户平均借阅数: {user_borrow_counts[target_users].mean():.2f}")
    
    # 3. 获取目标用户的全部历史记录（用于预测）
    print(f"3. 提取目标用户的历史记录...")
    inter_pre = train_df[train_df['user_id'].isin(target_users)].copy()
    print(f"   目标用户的总记录数: {len(inter_pre)}")
    
    # 规范化时间戳
    inter_pre['timestamp'] = inter_pre['借阅时间'].map(_parse_timestamp)
    inter_pre = inter_pre.sort_values('timestamp', ascending=False)

    # 合并用户属性
    if os.path.exists(user_info_path):
        user_df = pd.read_csv(user_info_path)
        if '借阅人' in user_df.columns:
            user_df = user_df.rename(columns={'借阅人': 'user_id'})
        inter_pre = inter_pre.merge(user_df, on='user_id', how='left')
    else:
        print(f"   ⚠️  用户信息文件不存在，跳过合并用户属性")
    
    # 填充缺省
    for col in ['性别', 'DEPT', '年级', '类型']:
        if col in inter_pre.columns:
            inter_pre[col] = inter_pre[col].fillna('Unknown')

    # 构建用户历史（按时间顺序）
    user_history = {}
    for user_id, group in inter_pre.groupby('user_id'):
        user_history[user_id] = group.sort_values('timestamp')['book_id'].tolist()

    # 统计信息
    print(f"4. 统计信息:")
    print(f"   - 有历史记录的用户数: {len(user_history)}")
    print(f"   - 用户平均借阅数: {len(inter_pre) / len(user_history):.2f}")
    print("=" * 60)
    
    return inter_pre, target_users, user_history


def build_dept_recent_maps(global_interactions_df, window_days=90):
    """基于全量交互构建院系-近期热度映射（书目与二级分类）。"""
    if 'timestamp' not in global_interactions_df.columns:
        return {}, {}
    max_ts = global_interactions_df['timestamp'].max()
    cutoff = max_ts - window_days * 86400
    recent = global_interactions_df[global_interactions_df['timestamp'] >= cutoff]
    # 院系-书目近期热度
    dept_book = recent.groupby(['DEPT', 'book_id']).size().reset_index(name='cnt')
    dept_book_map = {}
    for _, r in dept_book.iterrows():
        d = r['DEPT']; b = int(r['book_id']); c = int(r['cnt'])
        dept_book_map.setdefault(d, {})[b] = c
    # 院系-二级分类近期热度
    if '二级分类' in recent.columns:
        dept_c2 = recent.groupby(['DEPT', '二级分类']).size().reset_index(name='cnt')
        dept_c2_map = {}
        for _, r in dept_c2.iterrows():
            d = r['DEPT']; c2 = r['二级分类']; c = int(r['cnt'])
            dept_c2_map.setdefault(d, {})[c2] = c
    else:
        dept_c2_map = {}
    return dept_book_map, dept_c2_map


def generate_candidate_features(user_id, candidate_books, encoders, 
                                items_df, interactions_df, norm_params,
                                train_books=None):
    """
    为候选图书生成特征（支持纯新书）
    
    参数:
    - user_id: 用户ID
    - candidate_books: 候选图书ID列表
    - encoders: 编码器字典
    - items_df: 图书信息DataFrame
    - interactions_df: 交互数据DataFrame
    - norm_params: 归一化参数
    - train_books: 训练集中出现的图书集合
    
    返回:
    - 特征DataFrame
    """
    # 🔥 优化：预构建图书信息字典（避免重复查询）
    if not hasattr(generate_candidate_features, '_book_info_cache') or \
       generate_candidate_features._book_info_cache is None:
        # 第一次调用时构建缓存
        book_info_dict = {}
        for _, row in items_df.iterrows():
            book_info_dict[row['book_id']] = {
                'category1': row['一级分类'],
                'category2': row['二级分类'],
                'publisher': row['出版社'],
                'author': row['作者']
            }
        generate_candidate_features._book_info_cache = book_info_dict
    else:
        book_info_dict = generate_candidate_features._book_info_cache
    
    # 🔥 获取用户属性（从interactions_df）
    user_rows = interactions_df[interactions_df['user_id'] == user_id]
    if len(user_rows) > 0:
        dept = user_rows.iloc[0].get('DEPT', 'Unknown')
        grade = user_rows.iloc[0].get('年级', 'Unknown')
        gender = user_rows.iloc[0].get('性别', 'Unknown')
        utype = user_rows.iloc[0].get('类型', 'Unknown')
    else:
        dept = 'Unknown'
        grade = 'Unknown'
        gender = 'Unknown'
        utype = 'Unknown'
    
    # 用户统计
    user_total_borrows = encoders['user_borrow_count'].get(user_id, 0)
    user_total_renews = encoders['user_renew_count'].get(user_id, 0)
    
    # 用户偏好
    user_cat1_pref = encoders['user_category1_pref'].get(user_id, {})
    user_cat2_pref = encoders['user_category2_pref'].get(user_id, {})
    user_author_pref = encoders['user_author_pref'].get(user_id, {})
    user_publisher_pref = encoders['user_publisher_pref'].get(user_id, {})
    user_book_renew_dict = encoders['user_book_renew']
    
    # 类别级统计（用于纯新书）
    category_avg_popularity = encoders.get('category_avg_popularity', {})
    category_avg_renew_rate = encoders.get('category_avg_renew_rate', {})
    dept_cat_pref_map = encoders.get('user_dept_cat_pref', {})
    dept_cat2_pref_map = encoders.get('user_dept_cat2_pref', {})
    grade_cat_pref_map = encoders.get('user_grade_cat_pref', {})
    
    features_list = []
    
    for book_id in candidate_books:
        # 🔥 优化：从字典获取图书信息（O(1)查询）
        book_info = book_info_dict.get(book_id)
        if not book_info:
            continue
        category1 = book_info['category1']
        category2 = book_info['category2']
        publisher = book_info['publisher']
        author = book_info['author']
        
        # 判断是否为纯新书（item中有但训练集未出现）
        is_pure_new_book = (train_books is not None) and (book_id not in train_books)
        
        # 图书统计（纯新书用类别平均值）
        if is_pure_new_book:
            # 纯新书：使用类别级统计
            book_popularity = category_avg_popularity.get(category1, 0) * 0.5  # 打折
            book_trend = 1.2  # 新书假设有上升趋势
            book_renew_rate = category_avg_renew_rate.get(category1, 0)
        else:
            # 训练集中的书：使用实际统计
            book_popularity = encoders['book_borrow_count'].get(book_id, 0)
            book_trend = encoders.get('book_popularity_trend', {}).get(book_id, 1.0)
            book_renew_rate = encoders.get('book_avg_renew_rate', {}).get(book_id, 0.0)
        
        # 用户-图书交互特征
        user_book_renews = user_book_renew_dict.get((user_id, book_id), 0)
        user_cat1_match = user_cat1_pref.get(category1, 0)
        user_cat2_match = user_cat2_pref.get(category2, 0)
        user_author_match = user_author_pref.get(author, 0)
        user_publisher_match = user_publisher_pref.get(publisher, 0)
        dept_cat_pref = dept_cat_pref_map.get((user_id, dept), {}).get(category1, 0)
        dept_cat2_pref = dept_cat2_pref_map.get((user_id, dept), {}).get(category2, 0)
        grade_cat_pref = grade_cat_pref_map.get((user_id, grade), {}).get(category1, 0)
        
        # 新增高级用户特征
        user_freq = encoders.get('user_borrow_freq', {}).get(user_id, 0.0)
        user_div = encoders.get('user_diversity', {}).get(user_id, 0.0)
        user_std = encoders.get('user_interval_std', {}).get(user_id, 0.0)
        
        # 编码类别特征
        user_id_enc = encoders['user_encoder'].get(user_id, 0)
        book_id_enc = encoders['book_encoder'].get(book_id, 0)
        gender_enc = encoders['gender_encoder'].get(gender, 0)
        dept_enc = encoders['dept_encoder'].get(dept, 0)
        category1_enc = encoders['category1_encoder'].get(category1, 0)
        category2_enc = encoders['category2_encoder'].get(category2, 0)
        publisher_enc = encoders['publisher_encoder'].get(publisher, 0)
        author_enc = encoders['author_encoder'].get(author, 0)
        grade_enc = encoders.get('grade_encoder', {}).get(str(grade), 0)
        type_enc = encoders.get('type_encoder', {}).get(str(utype), 0)
        
        # 🔥 添加时序特征
        user_temporal = encoders.get('user_recent_activity', {}).get(user_id, {})
        recent_30d_borrows = user_temporal.get('recent_30d_borrows', 0)
        recent_7d_borrows = user_temporal.get('recent_7d_borrows', 0)
        days_since_last = user_temporal.get('days_since_last_borrow', 999)
        borrow_accel = user_temporal.get('borrow_acceleration', 0)
        
        # 🔥 添加协同特征（如果存在），强制类型转换
        user_dept_sim = 0.0
        book_dept_pop = 0.0
        book_cf = 0.0
        if 'dept_similarity' in encoders:
            val = encoders['dept_similarity'].get((user_id, dept), 0.0)
            user_dept_sim = float(val) if isinstance(val, (int, float, np.number)) else 0.0
        if 'dept_book_pop' in encoders:
            val = encoders['dept_book_pop'].get((dept, book_id), 0.0)
            book_dept_pop = float(val) if isinstance(val, (int, float, np.number)) else 0.0
        if 'cf_scores' in encoders:
            val = encoders['cf_scores'].get(book_id, 0.0)
            book_cf = float(val) if isinstance(val, (int, float, np.number)) else 0.0
        
        features = {
            'user_id': user_id,
            'book_id': book_id,
            'user_id_enc': user_id_enc,
            'book_id_enc': book_id_enc,
            'gender_enc': gender_enc,
            'dept_enc': dept_enc,
            'category1_enc': category1_enc,
            'category2_enc': category2_enc,
            'publisher_enc': publisher_enc,
            'author_enc': author_enc,
            'renew_count': 0,
            'user_total_borrows': user_total_borrows,
            'user_total_renews': user_total_renews,
            'book_popularity': book_popularity,
            'user_book_renews': user_book_renews,
            'user_cat1_pref': user_cat1_match,
            'user_cat2_pref': user_cat2_match,
            'user_author_match': user_author_match,
            'user_publisher_match': user_publisher_match,
            'user_borrow_freq': user_freq,
            'user_diversity': user_div,
            'user_interval_std': user_std,
            'book_trend': book_trend,
            'book_renew_rate': book_renew_rate,
            'dept_cat_pref': dept_cat_pref,
            'dept_cat2_pref': dept_cat2_pref,
            'grade_cat_pref': grade_cat_pref,
            # 🔥 时序特征
            'recent_30d_borrows': recent_30d_borrows,
            'recent_7d_borrows': recent_7d_borrows,
            'days_since_last_borrow': days_since_last,
            'borrow_acceleration': borrow_accel,
            # 🔥 协同特征
            'user_dept_similarity': user_dept_sim,
            'book_dept_popularity': book_dept_pop,
            'book_cf_score': book_cf,
            'grade_enc': grade_enc,
            'type_enc': type_enc,
        }
        
        features_list.append(features)
    
    if len(features_list) == 0:
        return None
    
    features_df = pd.DataFrame(features_list)
    
    # 🔥 使用 config.py 统一管理特征列表
    try:
        from config import get_continuous_features
        # 检测是否有协同特征
        has_collab = all(f in features_df.columns for f in ['user_dept_similarity', 'book_dept_popularity', 'book_cf_score'])
        continuous_features = get_continuous_features(use_temporal=True, use_collab=has_collab)
    except ImportError:
        # 如果没有 config.py，使用完整特征列表
        continuous_features = [
            'renew_count', 'user_total_borrows', 'user_total_renews',
            'book_popularity', 'user_book_renews', 'user_cat1_pref',
            'user_cat2_pref', 'user_author_match', 'user_publisher_match',
            'user_borrow_freq', 'user_diversity', 'user_interval_std',
            'book_trend', 'book_renew_rate', 'dept_cat_pref',
            'dept_cat2_pref', 'grade_cat_pref',
            # 时序特征
            'recent_30d_borrows', 'recent_7d_borrows',
            'days_since_last_borrow', 'borrow_acceleration'
        ]
    
    # 🔥 强制确保所有特征列为数值类型（避免dict导致的归一化错误）
    for feat in continuous_features:
        if feat in features_df.columns:
            features_df[feat] = pd.to_numeric(features_df[feat], errors='coerce').fillna(0.0)
    
    for feat in continuous_features:
        if feat in norm_params and feat in features_df.columns:
            mean = norm_params[feat]['mean']
            std = norm_params[feat]['std'] if norm_params[feat]['std'] != 0 else 1.0
            features_df[feat] = (features_df[feat] - mean) / std
    
    return features_df


def build_reborrow_candidates(user_id, borrowed_books, user_interactions, 
                             book_borrow_counts, items_df, encoders):
    """构建复借候选（用户已借阅过的书）"""
    reborrow_candidates = []
    
    # 统计复借信息
    for book_id in borrowed_books:
        borrow_count = book_borrow_counts.get(book_id, 0)
        renew_count = user_interactions[user_interactions['book_id']==book_id]['续借次数'].sum()
        last_borrow_time = user_interactions[user_interactions['book_id']==book_id]['timestamp'].max()
        
        reborrow_candidates.append({
            'book_id': int(book_id),
            'borrow_count': borrow_count,
            'renew_count': renew_count,
            'last_time': last_borrow_time,
            'type': 'reborrow'
        })
    
    return reborrow_candidates


def build_newbook_candidates(user_id, borrowed_books, items_df, encoders, 
                             user_interactions, max_candidates=100):
    """构建新书候选（item.csv中存在但用户未借阅的书）
    
    优先级：
    1. 用户偏好类别的新书
    2. 院系热门类别的新书
    3. 全局热门新书
    """
    newbook_candidates = []
    
    # 获取新书集合
    new_books = set(encoders.get('new_books', []))
    if len(new_books) == 0:
        return newbook_candidates
    
    # 过滤掉已借阅的
    available_newbooks = new_books - borrowed_books
    if len(available_newbooks) == 0:
        return newbook_candidates
    
    # 获取用户偏好
    user_cat1_pref = encoders.get('user_category1_pref', {}).get(user_id, {})
    user_cat2_pref = encoders.get('user_category2_pref', {}).get(user_id, {})
    user_author_pref = encoders.get('user_author_pref', {}).get(user_id, {})
    
    # 为每本新书计算匹配分数
    newbook_scores = []
    for book_id in available_newbooks:
        book_info = items_df[items_df['book_id'] == book_id]
        if len(book_info) == 0:
            continue
        
        book_info = book_info.iloc[0]
        category1 = book_info['一级分类']
        category2 = book_info['二级分类']
        author = book_info['作者']
        
        # 计算匹配分数
        score = 0.0
        
        # 类别匹配（主要因素）
        if category1 in user_cat1_pref:
            score += user_cat1_pref[category1] * 2.0
        if category2 in user_cat2_pref:
            score += user_cat2_pref[category2] * 3.0
        
        # 作者匹配
        if author in user_author_pref:
            score += user_author_pref[author] * 1.5
        
        # 类别级热度
        cat2_pop = encoders.get('category2_avg_popularity', {}).get(category2, 0)
        cat1_pop = encoders.get('category_avg_popularity', {}).get(category1, 0)
        score += (cat2_pop + cat1_pop) * 0.01
        
        newbook_scores.append({
            'book_id': int(book_id),
            'score': score,
            'category1': category1,
            'category2': category2,
            'type': 'newbook'
        })
    
    # 按分数排序，取Top-N
    newbook_scores.sort(key=lambda x: x['score'], reverse=True)
    newbook_candidates = newbook_scores[:max_candidates]
    
    return newbook_candidates


def build_preference_candidates(user_id, borrowed_books, items_df, encoders,
                                user_interactions, interactions_df, max_candidates=80):
    """构建偏好扩展候选（基于相似书、类别转移等）"""
    preference_candidates = []
    all_books_set = set(items_df['book_id'].unique())
    available_books = all_books_set - borrowed_books
    
    candidate_set = set()
    
    # 1. 相似书推荐
    book_similar_dict = encoders.get('book_similar', {})
    for book_id in list(borrowed_books)[:5]:  # 最近5本
        similar_books = book_similar_dict.get(book_id, [])
        for sim_book in similar_books[:10]:
            if sim_book in available_books:
                candidate_set.add(int(sim_book))
    
    # 2. 类别转移推荐
    if len(user_interactions) > 0:
        last_book_id = int(user_interactions.iloc[0]['book_id'])
        
        # 一级分类转移
        bid_to_cat1 = items_df.set_index('book_id')['一级分类']
        last_c1 = bid_to_cat1.get(last_book_id, None)
        cat1_trans = encoders.get('cat1_transitions', {})
        
        if pd.notna(last_c1) and last_c1 in cat1_trans:
            sorted_next_c1 = sorted(cat1_trans[last_c1].items(), key=lambda x: x[1], reverse=True)
            if len(sorted_next_c1) > 0:
                next_c1 = sorted_next_c1[0][0]
                next_c1_books = items_df[items_df['一级分类'] == next_c1]['book_id'].values
                for b in next_c1_books[:20]:
                    if int(b) in available_books:
                        candidate_set.add(int(b))
    
    # 3. 作者扩展
    user_author_pref = encoders.get('user_author_pref', {}).get(user_id, {})
    if len(user_author_pref) > 0:
        top_authors = sorted(user_author_pref.items(), key=lambda x: x[1], reverse=True)[:2]
        for author, _ in top_authors:
            author_books = items_df[items_df['作者'] == author]['book_id'].values
            for b in author_books[:10]:
                if int(b) in available_books:
                    candidate_set.add(int(b))
    
    # 转换为列表并添加类型标记
    for book_id in list(candidate_set)[:max_candidates]:
        preference_candidates.append({
            'book_id': int(book_id),
            'type': 'preference'
        })
    
    return preference_candidates


# ========== 智能候选生成函数（基于用户画像）==========

def _calculate_soft_similarity(user_id, other_user_id, user_features_cache):
    """
    🔥 V4优化：计算基于内容的软相似度（使用预计算缓存）
    不要求完全相同的书籍，而是比较阅读偏好（类别、作者）
    """
    if user_id not in user_features_cache or other_user_id not in user_features_cache:
        return 0.0
    
    user_features = user_features_cache[user_id]
    other_features = user_features_cache[other_user_id]
    
    # 1. 类别相似度（权重60%）
    user_categories = user_features['categories']
    other_categories = other_features['categories']
    
    if len(user_categories) == 0 or len(other_categories) == 0:
        category_sim = 0
    else:
        category_intersection = len(user_categories & other_categories)
        category_union = len(user_categories | other_categories)
        category_sim = category_intersection / category_union if category_union > 0 else 0
    
    # 2. 作者相似度（权重40%）
    user_authors = user_features['authors']
    other_authors = other_features['authors']
    
    if len(user_authors) == 0 or len(other_authors) == 0:
        author_sim = 0
    else:
        author_intersection = len(user_authors & other_authors)
        author_union = len(user_authors | other_authors)
        author_sim = author_intersection / author_union if author_union > 0 else 0
    
    # 综合相似度：60%类别 + 40%作者
    soft_similarity = 0.6 * category_sim + 0.4 * author_sim
    
    return soft_similarity


def _get_collaborative_filtering_candidates(user_id, interactions_df, user_history, user_features_cache, top_k=30):
    """
    🔥 协同过滤候选生成
    
    🔥 V4优化（软协同过滤 + 性能优化）：
    - 使用类别+作者相似度替代Jaccard书籍相似度
    - 降低阈值：0.15（15%内容重叠即可）
    - 扩大相似用户池：20 → 30
    - 提高候选权重：0.65 → 0.75
    - 使用预计算缓存（加速5-10倍）
    """
    candidates = []
    user_books = set(user_history.get(user_id, []))
    
    # 🔥 调试日志
    if user_id % 100 == 0:
        print(f"    [CF-Soft-V4] 用户{user_id}: 借阅历史{len(user_books)}本")
    
    if len(user_books) == 0:
        return candidates
    
    # 1. 计算用户相似度（基于内容的软相似度，使用预计算缓存）
    similar_users = []
    all_users = interactions_df['user_id'].unique()
    
    for other_user_id in all_users:
        if other_user_id == user_id:
            continue
        
        other_books = user_history.get(other_user_id, [])
        if len(other_books) == 0:
            continue
        
        # 🔥 使用软相似度（类别+作者）with缓存
        similarity = _calculate_soft_similarity(user_id, other_user_id, user_features_cache)
        
        if similarity >= 0.15:  # 🔥 阈值：15%内容重叠
            similar_users.append((other_user_id, similarity))
    
    # 2. 按相似度排序，取Top-30相似用户（扩大池子）
    similar_users.sort(key=lambda x: x[1], reverse=True)
    similar_users = similar_users[:30]
    
    # 🔥 调试日志
    if user_id % 100 == 0:
        print(f"    [CF-Soft-V4] 用户{user_id}: 找到{len(similar_users)}个相似用户")
    
    # 3. 收集相似用户喜欢但目标用户未借的书
    book_scores = {}
    for similar_user_id, similarity in similar_users:
        similar_user_books = user_history.get(similar_user_id, [])
        
        for book_id in similar_user_books:
            if book_id not in user_books:
                if book_id not in book_scores:
                    book_scores[book_id] = 0
                book_scores[book_id] += similarity
    
    # 4. 按得分排序，生成候选
    sorted_books = sorted(book_scores.items(), key=lambda x: x[1], reverse=True)
    
    for book_id, score in sorted_books[:top_k]:
        # 归一化得分到0-1之间
        normalized_score = min(score / 3.0, 1.0)  # 从2.0改为3.0（更宽松）
        
        candidates.append({
            'book_id': int(book_id),
            'source': 'collaborative_filtering',
            'weight': 0.75 * normalized_score,  # 🔥 V4优化：权重 0.65→0.75
            'reason': f'相似用户推荐（匹配度{normalized_score:.2f}）'
        })
    
    # 🔥 调试日志
    if user_id % 100 == 0:
        print(f"    [CF-Soft-V4] 用户{user_id}: 生成{len(candidates)}个协同过滤候选")
    
    return candidates


def generate_intelligent_candidates(user_id, user_profile, user_type,
                                    items_df, interactions_df, encoders,
                                    user_history, user_features_cache=None):
    """
    基于用户画像生成候选（融合intelligent_recommender策略）
    
    🔥 V4版本：增加候选数量 + 软协同过滤 + 缓存优化
    
    参数：
    - user_features_cache: 预计算的用户特征缓存（用于协同过滤加速）
    
    返回: List[{
        'book_id': int,
        'source': str,
        'weight': float,
        'reason': str
    }]
    """
    # 1. 根据用户类型选择基础策略
    base_candidates = []
    
    if user_type == 'reborrower' or user_type.startswith('mixed_reborrower'):
        base_candidates = _generate_reborrow_candidates(user_id, user_profile, items_df, 
                                            interactions_df, encoders, user_history)
    
    elif user_type == 'focused':
        base_candidates = _generate_focused_candidates(user_id, user_profile, items_df,
                                           interactions_df, encoders, user_history)
    
    elif user_type == 'explorer':
        base_candidates = _generate_explorer_candidates(user_id, user_profile, items_df,
                                            interactions_df, encoders, user_history)
    
    elif user_type == 'series_tracker' or user_type.startswith('mixed_series'):
        base_candidates = _generate_series_tracker_candidates(user_id, user_profile, items_df,
                                                   interactions_df, encoders, user_history)
    
    else:
        # 混合型或随机型，使用综合策略
        base_candidates = _generate_mixed_candidates(user_id, user_profile, items_df,
                                         interactions_df, encoders, user_history)
    
    # 2. 🔥 新增：协同过滤候选（V4软协同过滤+缓存优化）
    if user_features_cache is not None:
        cf_candidates = _get_collaborative_filtering_candidates(user_id, interactions_df, user_history, user_features_cache, top_k=30)
    else:
        cf_candidates = []  # 无缓存时跳过协同过滤
    
    # 3. 合并候选（去重，保留权重最高的）
    all_candidates = base_candidates + cf_candidates
    
    unique_candidates = {}
    for cand in all_candidates:
        book_id = cand['book_id']
        if book_id not in unique_candidates or cand['weight'] > unique_candidates[book_id]['weight']:
            unique_candidates[book_id] = cand
    
    return list(unique_candidates.values())


def _generate_reborrow_candidates(user_id, profile, items_df, interactions_df, 
                                  encoders, user_history):
    """复借型用户候选生成"""
    candidates = []
    read_books = set(user_history.get(user_id, []))
    
    # 获取用户交互数据用于时间计算
    user_inter = interactions_df[interactions_df['user_id'] == user_id]
    current_time = user_inter['timestamp'].max() if len(user_inter) > 0 else 0
    
    # 策略1：高频复借书（60%基础权重 + 时间衰减调整）
    if 'high_frequency_books' in profile and len(profile['high_frequency_books']) > 0:
        for book_id in profile['high_frequency_books'][:25]:  # 🔥 优化：10→25，大幅增加候选
            reborrow_count = profile.get("reborrow_books", {}).get(book_id, 0)
            
            # 🔥 优化：计算时间衰减权重
            book_records = user_inter[user_inter['book_id'] == book_id]
            if len(book_records) > 0:
                book_last_time = book_records['timestamp'].max()
                days_since = (current_time - book_last_time) / 86400
                
                # 时间衰减系数
                if days_since < 14:
                    time_multiplier = 1.3  # 最近14天，提升权重
                elif days_since < 30:
                    time_multiplier = 1.1  # 最近30天
                elif days_since < 90:
                    time_multiplier = 0.9  # 3个月内
                elif days_since < 180:
                    time_multiplier = 0.6  # 半年内
                else:
                    time_multiplier = 0.4  # 超过半年
            else:
                time_multiplier = 0.8  # 无时间信息，使用默认值
            
            # 最终权重 = 基础权重 * 时间系数
            final_weight = 0.60 * time_multiplier
            # 确保权重在合理范围内
            final_weight = max(0.2, min(0.9, final_weight))
            
            candidates.append({
                'book_id': int(book_id),
                'source': 'high_frequency_reborrow',
                'weight': final_weight,
                'reason': f'您已借阅{reborrow_count}次，继续推荐'
            })
    
    # 策略2：最近复借的书（25%基础权重 + 时间衰减调整）
    if profile.get('recent_has_reborrow'):
        recent_inter = user_inter.tail(20)
        recent_reborrow = recent_inter[recent_inter['book_id'].duplicated(keep='last')]['book_id'].unique()
        
        for book_id in recent_reborrow[:15]:  # 🔥 优化：8→15
            if book_id not in [c['book_id'] for c in candidates]:
                # 🔥 优化：计算最近复借的时间衰减
                book_last_time = recent_inter[recent_inter['book_id'] == book_id]['timestamp'].max()
                days_since = (current_time - book_last_time) / 86400
                
                if days_since < 7:
                    time_multiplier = 1.4  # 最近一周，大幅提升
                elif days_since < 14:
                    time_multiplier = 1.2
                elif days_since < 30:
                    time_multiplier = 1.0
                else:
                    time_multiplier = 0.8
                
                final_weight = 0.25 * time_multiplier
                final_weight = max(0.15, min(0.7, final_weight))
                
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'recent_reborrow',
                    'weight': final_weight,
                    'reason': '您最近重复借阅此书'
                })
    
    # 策略3：同类别的高复借率书籍（10%权重）
    primary_cat = profile.get('primary_category2')
    if primary_cat:
        cat_books = items_df[items_df['二级分类'] == primary_cat]['book_id'].values
        book_borrow_counts = encoders.get('book_borrow_count', {})
        unread_cat = [bid for bid in cat_books if bid not in read_books]
        
        popular_in_cat = sorted(
            [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_cat],
            key=lambda x: x[1], reverse=True
        )[:30]  # 🔥 优化：8→30，大幅增加候选
        
        for book_id, _ in popular_in_cat:
            if book_id not in [c['book_id'] for c in candidates]:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_match',
                    'weight': 0.10,
                    'reason': f'{primary_cat}类别推荐'
                })
    
    # 策略4：作者匹配（5%权重）
    primary_authors = profile.get('primary_authors', [])
    if len(primary_authors) > 0:
        for author in primary_authors[:2]:
            author_books = items_df[items_df['作者'] == author]['book_id'].values
            unread_author = [bid for bid in author_books if bid not in read_books]
            for book_id in unread_author[:5]:
                if book_id not in [c['book_id'] for c in candidates]:
                    candidates.append({
                        'book_id': int(book_id),
                        'source': 'author_match',
                        'weight': 0.05,
                        'reason': f'您喜欢的作者"{author}"'
                    })
    
    return candidates


def _generate_focused_candidates(user_id, profile, items_df, interactions_df,
                                 encoders, user_history):
    """专注型用户候选生成（带复借检查）"""
    candidates = []
    read_books = set(user_history.get(user_id, []))
    
    reborrow_books = profile.get('reborrow_books', {})
    primary_cat2 = profile.get('primary_category2')
    primary_cat1 = profile.get('primary_category1')
    
    # 专注型+明显复借
    if len(reborrow_books) >= 2:
        # 55%复借 + 30%专注类别 + 15%新书
        sorted_reborrow = sorted(reborrow_books.items(), key=lambda x: x[1], reverse=True)
        for book_id, count in sorted_reborrow[:20]:  # 🔥 优化：12→20
            candidates.append({
                'book_id': int(book_id),
                'source': 'reborrow',
                'weight': 0.55,
                'reason': f'您已借阅{count}次（专注领域）'
            })
        
        # 专注类别推荐
        if primary_cat2:
            cat_books = items_df[items_df['二级分类'] == primary_cat2]['book_id'].values
            book_borrow_counts = encoders.get('book_borrow_count', {})
            unread_cat = [bid for bid in cat_books if bid not in read_books]
            popular = sorted(
                [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_cat],
                key=lambda x: x[1], reverse=True
            )[:25]  # 🔥 优化：8→25
            
            for book_id, _ in popular:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_match',
                    'weight': 0.30,
                    'reason': f'{primary_cat2}类别推荐'
                })
        
        # 类别新书
        if primary_cat2:
            new_books = set(encoders.get('new_books', []))
            cat_books = items_df[items_df['二级分类'] == primary_cat2]['book_id'].values
            new_in_cat = [bid for bid in cat_books if bid in new_books and bid not in read_books]
            for book_id in new_in_cat[:15]:  # 🔥 优化：5→15
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_new',
                    'weight': 0.15,
                    'reason': f'{primary_cat2}类别新书'
                })
    
    # 专注型+轻度复借
    elif len(reborrow_books) == 1:
        # 35%复借 + 40%专注类别 + 25%新书
        for book_id, count in reborrow_books.items():
            candidates.append({
                'book_id': int(book_id),
                'source': 'reborrow',
                'weight': 0.35,
                'reason': f'您已借阅{count}次'
            })
        
        if primary_cat2:
            cat_books = items_df[items_df['二级分类'] == primary_cat2]['book_id'].values
            book_borrow_counts = encoders.get('book_borrow_count', {})
            unread_cat = [bid for bid in cat_books if bid not in read_books]
            popular = sorted(
                [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_cat],
                key=lambda x: x[1], reverse=True
            )[:30]  # 🔥 优化：10→30
            
            for book_id, _ in popular:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_match',
                    'weight': 0.40,
                    'reason': f'{primary_cat2}类别推荐'
                })
        
        # 新书
        if primary_cat2:
            new_books = set(encoders.get('new_books', []))
            cat_books = items_df[items_df['二级分类'] == primary_cat2]['book_id'].values
            new_in_cat = [bid for bid in cat_books if bid in new_books and bid not in read_books]
            for book_id in new_in_cat[:20]:  # 🔥 优化：7→20
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_new',
                    'weight': 0.25,
                    'reason': f'{primary_cat2}类别新书'
                })
    
    # 纯专注型（无复借）
    else:
        # 50%类别 + 25%新书 + 15%经典 + 10%相关探索
        if primary_cat2:
            cat_books = items_df[items_df['二级分类'] == primary_cat2]['book_id'].values
            book_borrow_counts = encoders.get('book_borrow_count', {})
            unread_cat = [bid for bid in cat_books if bid not in read_books]
            popular = sorted(
                [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_cat],
                key=lambda x: x[1], reverse=True
            )[:10]
            
            for book_id, _ in popular:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_match',
                    'weight': 0.50,
                    'reason': f'{primary_cat2}类别推荐'
                })
        
        # 新书
        if primary_cat2:
            new_books = set(encoders.get('new_books', []))
            cat_books = items_df[items_df['二级分类'] == primary_cat2]['book_id'].values
            new_in_cat = [bid for bid in cat_books if bid in new_books and bid not in read_books]
            for book_id in new_in_cat[:6]:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_new',
                    'weight': 0.25,
                    'reason': f'{primary_cat2}类别的新书'
                })
    
    return candidates


def _generate_explorer_candidates(user_id, profile, items_df, interactions_df,
                                  encoders, user_history):
    """探索型用户候选生成（相关探索而非随机）"""
    candidates = []
    read_books = set(user_history.get(user_id, []))
    read_categories = set(profile.get('category2_distribution', {}).keys())
    
    # 先检查复借
    reborrow_books = profile.get('reborrow_books', {})
    if len(reborrow_books) >= 1:
        # 25%复借
        for book_id, count in list(reborrow_books.items())[:5]:
            candidates.append({
                'book_id': int(book_id),
                'source': 'reborrow',
                'weight': 0.25,
                'reason': f'您已借阅{count}次'
            })
    
    # 50%相关探索（基于一级分类）
    primary_cat1 = profile.get('primary_category1')
    if primary_cat1:
        # 找到同一一级分类下未读过的二级分类
        related_cat2 = items_df[
            (items_df['一级分类'] == primary_cat1) & 
            (~items_df['二级分类'].isin(read_categories))
        ]['二级分类'].unique()[:3]
        
        for category in related_cat2:
            cat_books = items_df[items_df['二级分类'] == category]['book_id'].values
            book_borrow_counts = encoders.get('book_borrow_count', {})
            popular = sorted(
                [(bid, book_borrow_counts.get(bid, 0)) for bid in cat_books],
                key=lambda x: x[1], reverse=True
            )[:2]
            
            for book_id, _ in popular:
                if book_id not in read_books:
                    candidates.append({
                        'book_id': int(book_id),
                        'source': 'related_exploration',
                        'weight': 0.50,
                        'reason': f'相关探索：{category}（{primary_cat1}领域）'
                    })
    
    # 25%精准新书
    primary_cat2 = profile.get('primary_category2')
    if primary_cat2:
        new_books = set(encoders.get('new_books', []))
        cat_books = items_df[items_df['二级分类'] == primary_cat2]['book_id'].values
        new_in_cat = [bid for bid in cat_books if bid in new_books and bid not in read_books]
        for book_id in new_in_cat[:4]:
            candidates.append({
                'book_id': int(book_id),
                'source': 'category_new_book',
                'weight': 0.25,
                'reason': f'{primary_cat2}类别新书'
            })
    
    return candidates


def _generate_series_tracker_candidates(user_id, profile, items_df, interactions_df,
                                        encoders, user_history):
    """系列追踪型用户候选生成"""
    candidates = []
    read_books = set(user_history.get(user_id, []))
    new_books = set(encoders.get('new_books', []))
    
    # 70%权重：追踪作者的未读新书
    if 'series_tracking' in profile:
        for author, info in profile['series_tracking'].items():
            author_books = items_df[items_df['作者'] == author]['book_id'].values
            read_author_books = set(info.get('books', []))
            unread_books = [bid for bid in author_books if bid not in read_author_books]
            
            # 优先推荐新书
            unread_new = [bid for bid in unread_books if bid in new_books]
            
            for book_id in (unread_new + list(unread_books))[:3]:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'series_continuation',
                    'weight': 0.70,
                    'reason': f'您追踪的作者"{author}"的系列作品'
                })
    
    # 20%权重：最近关注作者
    recent_authors = profile.get('recent_authors', [])
    for author in recent_authors[:2]:
        author_books = items_df[items_df['作者'] == author]['book_id'].values
        unread = [bid for bid in author_books if bid not in read_books]
        
        for book_id in unread[:2]:
            if book_id not in [c['book_id'] for c in candidates]:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'recent_author',
                    'weight': 0.20,
                    'reason': f'您最近关注的作者"{author}"'
                })
    
    # 10%权重：同类别推荐
    primary_cat = profile.get('primary_category2')
    if primary_cat:
        cat_books = items_df[items_df['二级分类'] == primary_cat]['book_id'].values
        book_borrow_counts = encoders.get('book_borrow_count', {})
        unread_cat = [bid for bid in cat_books if bid not in read_books]
        popular = sorted(
            [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_cat],
            key=lambda x: x[1], reverse=True
        )[:2]
        
        for book_id, _ in popular:
            candidates.append({
                'book_id': int(book_id),
                'source': 'category_match',
                'weight': 0.10,
                'reason': f'{primary_cat}类别推荐'
            })
    
    return candidates


def _generate_mixed_candidates(user_id, profile, items_df, interactions_df,
                               encoders, user_history):
    """综合策略用户候选生成（动态三分支）"""
    candidates = []
    read_books = set(user_history.get(user_id, []))
    new_books = set(encoders.get('new_books', []))
    
    reborrow_books = profile.get('reborrow_books', {})
    total_borrows = profile.get('total_borrows', 1)
    reborrow_rate = len(reborrow_books) / total_borrows if total_borrows > 0 else 0
    
    # 分支1：有明显复借倾向（2本或15%）
    if len(reborrow_books) >= 2 or reborrow_rate > 0.15:
        # 50%复借 + 28%类别 + 12%新书 + 10%作者
        sorted_reborrow = sorted(reborrow_books.items(), key=lambda x: x[1], reverse=True)
        for book_id, count in sorted_reborrow[:15]:
            candidates.append({
                'book_id': int(book_id),
                'source': 'reborrow',
                'weight': 0.50,
                'reason': f'您已借阅{count}次，强烈推荐'
            })
        
        # 类别推荐
        primary_cat = profile.get('primary_category2')
        if primary_cat:
            cat_books = items_df[items_df['二级分类'] == primary_cat]['book_id'].values
            book_borrow_counts = encoders.get('book_borrow_count', {})
            unread_cat = [bid for bid in cat_books if bid not in read_books]
            popular = sorted(
                [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_cat],
                key=lambda x: x[1], reverse=True
            )[:8]
            
            for book_id, _ in popular:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_match',
                    'weight': 0.28,
                    'reason': f'{primary_cat}类别推荐'
                })
        
        # 类别新书
        if primary_cat:
            cat_books = items_df[items_df['二级分类'] == primary_cat]['book_id'].values
            new_in_cat = [bid for bid in cat_books if bid in new_books and bid not in read_books]
            for book_id in new_in_cat[:4]:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_new',
                    'weight': 0.12,
                    'reason': f'{primary_cat}类别新书'
                })
        
        # 作者匹配
        primary_authors = profile.get('primary_authors', [])
        if len(primary_authors) > 0:
            for author in primary_authors[:2]:
                author_books = items_df[items_df['作者'] == author]['book_id'].values
                unread_author = [bid for bid in author_books if bid not in read_books]
                for book_id in unread_author[:5]:
                    if book_id not in [c['book_id'] for c in candidates]:
                        candidates.append({
                            'book_id': int(book_id),
                            'source': 'author_match',
                            'weight': 0.10,
                            'reason': f'您喜欢的作者"{author}"'
                        })
    
    # 分支2：少量复借
    elif len(reborrow_books) > 0:
        # 30%复借 + 40%类别 + 20%新书 + 10%作者
        sorted_reborrow = sorted(reborrow_books.items(), key=lambda x: x[1], reverse=True)
        for book_id, count in sorted_reborrow[:8]:
            candidates.append({
                'book_id': int(book_id),
                'source': 'reborrow',
                'weight': 0.30,
                'reason': f'您已借阅{count}次'
            })
        
        primary_cat = profile.get('primary_category2')
        if primary_cat:
            cat_books = items_df[items_df['二级分类'] == primary_cat]['book_id'].values
            book_borrow_counts = encoders.get('book_borrow_count', {})
            unread_cat = [bid for bid in cat_books if bid not in read_books]
            popular = sorted(
                [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_cat],
                key=lambda x: x[1], reverse=True
            )[:12]
            
            for book_id, _ in popular:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_match',
                    'weight': 0.40,
                    'reason': f'{primary_cat}类别推荐'
                })
            
            # 新书
            cat_books = items_df[items_df['二级分类'] == primary_cat]['book_id'].values
            new_in_cat = [bid for bid in cat_books if bid in new_books and bid not in read_books]
            for book_id in new_in_cat[:7]:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_new',
                    'weight': 0.20,
                    'reason': f'{primary_cat}类别新书'
                })
        
        # 作者匹配
        primary_authors = profile.get('primary_authors', [])
        if len(primary_authors) > 0:
            for author in primary_authors[:2]:
                author_books = items_df[items_df['作者'] == author]['book_id'].values
                unread_author = [bid for bid in author_books if bid not in read_books]
                for book_id in unread_author[:4]:
                    if book_id not in [c['book_id'] for c in candidates]:
                        candidates.append({
                            'book_id': int(book_id),
                            'source': 'author_match',
                            'weight': 0.10,
                            'reason': f'您喜欢的作者"{author}"'
                        })
    
    # 分支3：无复借历史
    else:
        # 50%类别 + 30%新书 + 15%作者 + 5%个性化热门
        primary_cat = profile.get('primary_category2')
        if primary_cat:
            cat_books = items_df[items_df['二级分类'] == primary_cat]['book_id'].values
            book_borrow_counts = encoders.get('book_borrow_count', {})
            unread_cat = [bid for bid in cat_books if bid not in read_books]
            popular = sorted(
                [(bid, book_borrow_counts.get(bid, 0)) for bid in unread_cat],
                key=lambda x: x[1], reverse=True
            )[:15]
            
            for book_id, _ in popular:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_match',
                    'weight': 0.50,
                    'reason': f'{primary_cat}类别推荐'
                })
            
            # 新书
            cat_books = items_df[items_df['二级分类'] == primary_cat]['book_id'].values
            new_in_cat = [bid for bid in cat_books if bid in new_books and bid not in read_books]
            for book_id in new_in_cat[:10]:
                candidates.append({
                    'book_id': int(book_id),
                    'source': 'category_new',
                    'weight': 0.30,
                    'reason': f'{primary_cat}类别新书'
                })
        
        # 作者匹配
        primary_authors = profile.get('primary_authors', [])
        if len(primary_authors) > 0:
            for author in primary_authors[:5]:  # 🔥 优化：3→5作者
                author_books = items_df[items_df['作者'] == author]['book_id'].values
                unread_author = [bid for bid in author_books if bid not in read_books]
                for book_id in unread_author[:10]:  # 🔥 优化：5→10
                    if book_id not in [c['book_id'] for c in candidates]:
                        candidates.append({
                            'book_id': int(book_id),
                            'source': 'author_match',
                            'weight': 0.15,
                            'reason': f'您喜欢的作者"{author}"'
                        })
    
    return candidates


def predict_for_user(user_id, model, encoders, norm_params, 
                     user_history, items_df, interactions_df,
                     top_k=500, use_model=True, decision_log=None,
                     last_book_predictor=None, temporal_extractor=None,
                     user_profile=None, user_type=None, user_features_cache=None):
    """
    为单个用户生成推荐（分层置信度版本 + 融合模式）
    
    🔥 V5优化：分层置信度推荐（100%正向提升保证）
    🔥 V4优化：添加user_features_cache参数（协同过滤加速）
    
    参数:
    - user_id: 用户ID
    - model: DeepFM模型
    - user_features_cache: 预计算的用户特征缓存（可选）
    - encoders: 编码器
    - norm_params: 归一化参数
    - user_history: 用户历史借阅
    - items_df: 图书信息
    - interactions_df: 交互数据
    - top_k: 生成前K个候选
    - use_model: 是否使用模型
    - last_book_predictor: 最后一本书重复借阅预测器
    - temporal_extractor: 时序特征提取器
    - user_profile: 用户画像（可选，融合模式）
    - user_type: 用户类型（可选，融合模式）
    
    返回:
    - 推荐的图书ID（整数）
    """
    # ========== V5新增：分层置信度推荐系统 ==========
    # 导入分层推荐器（延迟导入避免循环依赖）
    try:
        from tiered_recommender import TieredRecommender
        from config_tiered import get_config
        
        # 创建分层推荐器
        tiered_config = get_config()
        tiered_rec = TieredRecommender(items_df, interactions_df, encoders, tiered_config)
        
        # 获取用户交互记录
        user_interactions = interactions_df[interactions_df['user_id'] == user_id].copy()
        
        if len(user_interactions) > 0:
            # 按时间排序（最近的在前）
            user_interactions = user_interactions.sort_values('timestamp', ascending=False)
            
            # 尝试 Tier 1（极高置信度：95%+准确率）
            tier1_result = tiered_rec.tier1_recommend(user_id, user_interactions)
            if tier1_result is not None:
                if decision_log is not None:
                    decision_log[user_id] = f'tier1_{tier1_result["strategy"]}'
                return tier1_result['book_id']
            
            # Tier 2 将在候选生成后调用（需要模型预测分数）
            # 见后续代码中的 tier2_checkpoint
    except ImportError:
        # 如果分层推荐模块不可用，继续使用原有逻辑
        pass
    
    # ========== 最后一本书重复借阅预测器（优先级最高）==========
    # 优化后：使用灵活的置信度判定，提高覆盖率
    if last_book_predictor is not None:
        # 使用低置信度阈值（>=35分），提高覆盖率
        last_book_predictions = last_book_predictor.predict(user_id, top_n=3, min_confidence='low')
        
        if len(last_book_predictions) > 0:
            # 返回得分最高的书
            recommended_book_id = last_book_predictions[0][0]
            score = last_book_predictions[0][1]
            reason = last_book_predictions[0][2]
            
            if decision_log is not None:
                decision_log[user_id] = f'last_book_predictor(score={score:.1f}): {reason}'
            
            return int(recommended_book_id)
    
    # 获取用户借阅历史
    borrowed_books = set(user_history.get(user_id, []))
    
    # 获取用户的借阅记录，按时间排序
    user_interactions = interactions_df[interactions_df['user_id'] == user_id].copy()
    
    if len(user_interactions) == 0:
        # 没有历史记录，推荐全局最热门书（限定 item.csv）
        global_pop = pd.Series(encoders.get('book_borrow_count', {}))
        if len(global_pop) > 0:
            # 只保留 items_df 中存在的
            valid_bids = set(items_df['book_id'].unique())
            global_pop = global_pop[global_pop.index.isin(valid_bids)]
            if len(global_pop) > 0:
                return int(global_pop.sort_values(ascending=False).index[0])
        return int(items_df['book_id'].iloc[0])
    
    # 按时间排序（最近的在前）
    user_interactions = user_interactions.sort_values('timestamp', ascending=False)
    
    # 预构建 book_id -> 一级/二级分类 映射
    bid_to_cat1 = items_df.set_index('book_id')['一级分类']
    bid_to_cat2 = items_df.set_index('book_id')['二级分类']
    
    # ========== 用户分群分析（基于借阅量+复借模式）==========
    
    total_borrows = len(user_interactions)
    total_renews = user_interactions['续借次数'].sum()
    
    # 用户活跃度分群
    if total_borrows <= 5:
        user_type = 'low_active'      # 低活跃用户
    elif total_borrows <= 20:
        user_type = 'mid_active'      # 中活跃用户
    elif total_borrows <= 50:
        user_type = 'high_active'     # 高活跃用户
    else:
        user_type = 'super_active'    # 超高活跃用户
    
    # 统计复借行为
    book_borrow_counts = user_interactions.groupby('book_id').agg({
        'book_id': 'count',
        '续借次数': 'sum'
    }).rename(columns={'book_id': 'borrow_count'})
    
    # 获取用户借阅模式（从预处理中计算的）
    user_pattern = encoders.get('user_reborrow_pattern', {}).get(user_id, {})
    has_reborrow_history = user_pattern.get('has_reborrow', False)
    category_focus_score = encoders.get('user_category_focus', {}).get(user_id, 0.0)
    recent_10pct_books = encoders.get('user_recent_10pct_books', {}).get(user_id, [])
    
    # ========== 低活跃用户：不再强制短路，仅极端情况使用规则 ==========
    
    # 只对借阅量≤3且无复借历史的用户使用简化规则
    if user_type == 'low_active' and total_borrows <= 3 and not has_reborrow_history:
        # 极低活跃用户：直接返回最近一本（避免过拟合）
        if len(recent_10pct_books) > 0:
            if decision_log is not None:
                decision_log[user_id] = 'rule_very_low'
            return int(recent_10pct_books[0])
        if decision_log is not None:
            decision_log[user_id] = 'rule_very_low_fallback'
        return int(user_interactions.iloc[0]['book_id'])
    
    # ========== 注意：super_active规则已移至智能候选生成失败后的降级方案 ==========
    
    # ========== 普通用户：综合预测（模型为主 + 规则增强）==========
    
    # 原有：如不使用模型则返回最后一本
    
    if not use_model:
        # 如果不使用模型，返回最后借阅的书
        if decision_log is not None:
            decision_log[user_id] = 'rule_no_model'
        return int(user_interactions.iloc[0]['book_id'])
    
    # ========== 候选生成：智能画像模式 vs 标准模式 ==========
    
    intelligent_candidates = None
    using_intelligent_candidates = False
    
    if user_profile is not None and user_type is not None:
        # 🎯 融合模式：使用智能候选生成
        try:
            intelligent_candidates = generate_intelligent_candidates(
                user_id, user_profile, user_type,
                items_df, interactions_df, encoders, user_history,
                user_features_cache=user_features_cache
            )
            
            if len(intelligent_candidates) > 0:
                # 提取候选信息
                candidate_books = [c['book_id'] for c in intelligent_candidates]
                candidate_weights = {c['book_id']: c['weight'] for c in intelligent_candidates}
                candidate_sources = {c['book_id']: c['source'] for c in intelligent_candidates}
                
                # 标记使用智能候选
                using_intelligent_candidates = True
                
                if decision_log is not None:
                    decision_log[user_id] = f'intelligent_{user_type}'
                    
                if user_id % 100 == 0:  # 每100个用户打印一次
                    print(f"✓ 用户{user_id}使用智能候选 ({len(intelligent_candidates)}个)")
            else:
                # 降级到标准候选
                if user_id % 100 == 0:
                    print(f"⚠️  用户{user_id}智能候选返回空，降级")
                intelligent_candidates = None
                using_intelligent_candidates = False
        except Exception as e:
            # 异常时降级到标准候选
            print(f"⚠️  用户{user_id}智能候选异常: {type(e).__name__}: {str(e)[:80]}")
            intelligent_candidates = None
            using_intelligent_candidates = False
    
    # ========== Super Active用户降级方案（在智能候选失败时触发）==========
    # 优化：将super_active规则作为降级方案，而非提前拦截融合逻辑
    if not using_intelligent_candidates and user_type == 'super_active':
        # 借阅非常频繁，结合复借和时间综合策略
        current_time = user_interactions['timestamp'].max()
        book_last_time = user_interactions.groupby('book_id')['timestamp'].max()
        
        book_borrow_counts['total_score'] = (
            book_borrow_counts['borrow_count'] * 2 + 
            book_borrow_counts['续借次数'] * 4
        ).astype(float)
        
        # 加入时间因素（最近借阅的书额外加分）
        for book_id in book_borrow_counts.index:
            days_ago = (current_time - book_last_time.get(book_id, current_time - 365*86400)) / 86400
            if days_ago <= 30:
                book_borrow_counts.loc[book_id, 'total_score'] *= 1.5  # 最近30天借的，分数×1.5
            elif days_ago <= 90:
                book_borrow_counts.loc[book_id, 'total_score'] *= 1.2  # 最近90天借的，分数×1.2
        
        best_book = book_borrow_counts.sort_values('total_score', ascending=False)
        if decision_log is not None:
            decision_log[user_id] = 'rule_super_active_fallback'
        if user_id % 50 == 0:
            print(f"✓ 用户{user_id}使用super_active降级规则")
        return int(best_book.index[0])
    
    # ========== 标准三层候选架构（降级模式）==========
    if not using_intelligent_candidates:
        # 层次1: 复借候选 - 用户已借阅的书
        # 层次2: 新书候选 - 用户未借阅但符合偏好的新书  
        # 层次3: 偏好扩展候选 - 基于相似度和转移的推荐
        
        # 用户分群判断
        num_multi_borrow_books = int((book_borrow_counts['borrow_count'] > 1).sum()) if len(book_borrow_counts) > 0 else 0
        renew_books_count = int((book_borrow_counts['续借次数'] > 0).sum()) if len(book_borrow_counts) > 0 else 0
        renew_rate = float(total_renews / total_borrows) if total_borrows > 0 else 0.0
        freq_conditions = 0
        if total_renews >= 3:
            freq_conditions += 1
        if num_multi_borrow_books >= 2:
            freq_conditions += 1
        if renew_books_count >= 2:
            freq_conditions += 1
        if renew_rate >= 0.3:
            freq_conditions += 1
        is_freq_reborrower = (freq_conditions >= 2)
    
        # 根据用户类型动态调整候选比例（优化后：增加复借，精准新书）
        if user_type == 'low_active':
            # 低活跃用户：平衡复借与偏好，减少盲目新书推荐
            reborrow_limit = 80      # 60 → 80
            newbook_limit = 60       # 100 → 60（降低）
            preference_limit = 80    # 60 → 80
        elif user_type == 'mid_active':
            # 中活跃用户：复借为主，平衡探索
            reborrow_limit = 120     # 100 → 120
            newbook_limit = 60       # 80 → 60
            preference_limit = 80    # 70 → 80
        elif user_type == 'high_active':
            # 高活跃用户：强复借信号
            reborrow_limit = 160     # 130 → 160
            newbook_limit = 40       # 60 → 40
            preference_limit = 60    # 60保持
        else:  # super_active
            # 超高活跃用户：极强复借信号
            reborrow_limit = 200     # 160 → 200
            newbook_limit = 30       # 50 → 30
            preference_limit = 40    # 40保持
        
        # 构建三层候选
        print(f"  用户 {user_id} ({user_type})...") if user_id % 50 == 0 else None
        
        # 层次1: 复借候选
        reborrow_cands = build_reborrow_candidates(
            user_id, borrowed_books, user_interactions, 
            book_borrow_counts, items_df, encoders
        )
        
        # 层次2: 新书候选
        newbook_cands = build_newbook_candidates(
            user_id, borrowed_books, items_df, encoders,
            user_interactions, max_candidates=newbook_limit
        )
        
        # 层次3: 偏好扩展候选
        preference_cands = build_preference_candidates(
            user_id, borrowed_books, items_df, encoders,
            user_interactions, interactions_df, max_candidates=preference_limit
        )
        
        # 合并候选（提取book_id）
        candidate_books = []
        candidate_types = {}  # 记录每本书的类型
        
        for cand in reborrow_cands[:reborrow_limit]:
            candidate_books.append(cand['book_id'])
            candidate_types[cand['book_id']] = 'reborrow'
        
        for cand in newbook_cands:
            candidate_books.append(cand['book_id'])
            candidate_types[cand['book_id']] = 'newbook'
        
        for cand in preference_cands:
            candidate_books.append(cand['book_id'])
            candidate_types[cand['book_id']] = 'preference'
        
        # 如果高活跃用户，最近10%的书额外优先
        if total_borrows > 20 and len(recent_10pct_books) > 0:
            for book_id in recent_10pct_books[:30]:
                if book_id not in candidate_books:
                    candidate_books.append(int(book_id))
                    candidate_types[int(book_id)] = 'recent_10pct'
        
        # 去重候选
        candidate_books = list(dict.fromkeys(candidate_books))  # 保持顺序去重
    
    if len(candidate_books) == 0:
        if decision_log is not None:
            decision_log[user_id] = 'rule_fallback'
        return int(user_interactions.iloc[0]['book_id'])
    
    # 生成特征（传入训练集书籍集合，用于识别纯新书）
    train_books_set = set(encoders['book_borrow_count'].keys())
    features_df = generate_candidate_features(
        user_id, candidate_books, encoders, 
        items_df, interactions_df, norm_params,
        train_books=train_books_set
    )
    
    if features_df is None or len(features_df) == 0:
        return int(user_interactions.iloc[0]['book_id'])
    
    # 使用模型预测
    categorical_features = [
        'user_id_enc', 'book_id_enc', 'gender_enc', 'dept_enc', 'grade_enc', 'type_enc',
        'category1_enc', 'category2_enc', 'publisher_enc', 'author_enc'
    ]
    
    # 🔥 完整的连续特征列表（24个特征 = 14基础 + 4时序 + 3交叉 + 3协同）
    continuous_features = [
        # 基础特征 (14个)
        'renew_count', 'user_total_borrows', 'user_total_renews',
        'book_popularity', 'user_book_renews', 'user_cat1_pref',
        'user_cat2_pref', 'user_author_match', 'user_publisher_match',
        'user_borrow_freq', 'user_diversity', 'user_interval_std',
        'book_trend', 'book_renew_rate',
        # 交叉特征 (3个)
        'dept_cat_pref', 'dept_cat2_pref', 'grade_cat_pref',
        # 时序特征 (4个)
        'recent_30d_borrows', 'recent_7d_borrows',
        'days_since_last_borrow', 'borrow_acceleration',
        # 协同特征 (3个)
        'user_dept_similarity', 'book_dept_popularity', 'book_cf_score'
    ]
    
    # 获取特征值并进行范围检查
    Xi_values = features_df[categorical_features].values
    
    # 确保所有类别特征值在合法范围内
    feature_sizes = encoders['feature_sizes']
    
    # 调试：打印特征值范围（仅第一次）
    if not hasattr(predict_for_user, '_debug_printed'):
        print(f"\n🔍 调试信息 - 特征值范围检查:")
        for i, feat in enumerate(categorical_features):
            feat_name = feat.replace('_enc', '')
            min_val = Xi_values[:, i].min()
            max_val_data = Xi_values[:, i].max()
            max_val_allowed = feature_sizes[i] - 1
            print(f"  {feat_name}: 数据范围=[{min_val}, {max_val_data}], 允许范围=[0, {max_val_allowed}]", end='')
            if max_val_data > max_val_allowed or min_val < 0:
                print(f" ⚠️ 超出范围！")
            else:
                print(f" ✓")
        predict_for_user._debug_printed = True
    
    # 截断到合法范围
    for i, feat in enumerate(categorical_features):
        max_val = feature_sizes[i] - 1  # 最大合法索引
        # 将超出范围的值截断到合法范围
        Xi_values[:, i] = np.clip(Xi_values[:, i], 0, max_val)
    
    # 🔥 确保所有连续特征列都存在（缺失的填充为0）
    for feat in continuous_features:
        if feat not in features_df.columns:
            features_df[feat] = 0.0
    
    Xi = torch.tensor(Xi_values, dtype=torch.long)
    Xv = torch.ones_like(Xi, dtype=torch.float)
    Xc = torch.tensor(features_df[continuous_features].values, dtype=torch.float)
    
    # 创建数据集和加载器
    dataset = TensorDataset(Xi, Xv, Xc)
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    
    # 预测
    model.eval()
    predictions = []
    
    # 获取模型所在的设备
    device = next(model.parameters()).device
    
    with torch.no_grad():
        for xi, xv, xc in loader:
            xi = xi.to(device)
            xv = xv.to(device)
            xc = xc.to(device)
            
            # 检查是否为多任务模型
            if hasattr(model, 'text_embedding_dim') or 'MultiTask' in model.__class__.__name__:
                # 多任务模型需要 text_emb 参数，创建零张量
                batch_size = xi.size(0)
                text_dim = getattr(model, 'text_embedding_dim', 128)
                text_emb = torch.zeros(batch_size, text_dim, device=device)
                output = model(xi, xv, xc, text_emb)
                # 多任务模型返回 (borrow_pred, renew_pred)，我们使用 borrow_pred
                if isinstance(output, tuple):
                    output = output[0]
            else:
                # 标准 DeepFM 模型
                output = model(xi, xv, xc)
            
            probs = torch.sigmoid(output)
            predictions.extend(probs.cpu().numpy().tolist())
    
    features_df['pred_score'] = predictions
    
    # ========== V5新增：Tier 2 检查点（高置信度：85%+准确率）==========
    try:
        # 尝试 Tier 2（高置信度）
        if 'tiered_rec' in locals() and len(user_interactions) > 0:
            tier2_result = tiered_rec.tier2_recommend(
                user_id, user_interactions, features_df, user_profile
            )
            if tier2_result is not None:
                if decision_log is not None:
                    decision_log[user_id] = f'tier2_{tier2_result["strategy"]}'
                return tier2_result['book_id']
    except Exception as e:
        # Tier 2 失败，继续原有逻辑
        pass
    
    # ========== 融合评分：候选权重 + 模型得分 ==========
    
    if using_intelligent_candidates:
        # 🎯 融合模式：候选权重 × 0.4 + 模型得分 × 0.6
        features_df['candidate_weight'] = features_df['book_id'].map(
            lambda x: candidate_weights.get(int(x), 0.5)
        )
        features_df['candidate_source'] = features_df['book_id'].map(
            lambda x: candidate_sources.get(int(x), 'unknown')
        )
        
        # 🔥 V5优化：动态融合权重 + Boost因子（根据候选来源）
        def calculate_dynamic_score(row):
            source = row['candidate_source']
            cand_weight = row['candidate_weight']
            pred_score = row['pred_score']
            
            if source == 'collaborative_filtering':
                # 协同过滤：优先规则（65% 规则 + 35% DeepFM）+ 1.5倍Boost
                base_score = 0.65 * cand_weight + 0.35 * pred_score
                return min(base_score * 1.5, 1.0)  # Boost 50%，截断到1.0
            elif source in ['reborrow', 'high_frequency_reborrow', 'recent_reborrow']:
                # 复借：优先DeepFM（25% 规则 + 75% DeepFM）
                return 0.25 * cand_weight + 0.75 * pred_score
            else:
                # 其他（类别、探索等）：适中（40% 规则 + 60% DeepFM）
                return 0.40 * cand_weight + 0.60 * pred_score
        
        features_df['final_score'] = features_df.apply(calculate_dynamic_score, axis=1)
        
        # 🔥 V5优化：专属TopK槽位（确保协同过滤有机会进入）
        cf_mask = features_df['candidate_source'] == 'collaborative_filtering'
        cf_candidates = features_df[cf_mask]
        other_candidates = features_df[~cf_mask]
        
        selected_source = 'unknown'
        
        if len(cf_candidates) > 0 and len(other_candidates) > 0:
            # 分别获取最佳候选
            cf_top = cf_candidates.sort_values('final_score', ascending=False).iloc[0]
            other_top = other_candidates.sort_values('final_score', ascending=False).iloc[0]
            
            # 比较得分（协同过滤得分已经boost过，直接比较）
            if cf_top['final_score'] >= other_top['final_score']:
                recommended_book = int(cf_top['book_id'])
                selected_source = cf_top['candidate_source']
            else:
                recommended_book = int(other_top['book_id'])
                selected_source = other_top['candidate_source']
        else:
            # 无协同过滤候选或无其他候选，直接排序选择
            features_df = features_df.sort_values('final_score', ascending=False)
            recommended_book = int(features_df.iloc[0]['book_id'])
            selected_source = features_df.iloc[0]['candidate_source']
        
        if decision_log is not None:
            decision_log[user_id] = f'fusion_{user_type}_{selected_source}'
        
        return recommended_book
    
    # ========== 标准评分策略（非融合模式）==========
    # 为不同类型的候选使用不同的权重组合
    
    # 优化后的权重配置（提高复借推荐性能）
    if user_type == 'low_active':
        # 低活跃用户：增强复借和类别匹配
        weights = {
            'reborrow': {'model': 0.35, 'renew': 0.25, 'time': 0.18, 'category': 0.15, 'freq': 0.07},
            'newbook': {'model': 0.45, 'category': 0.38, 'author': 0.12, 'popularity': 0.05},
            'preference': {'model': 0.40, 'category': 0.35, 'author': 0.15, 'similarity': 0.10}
        }
    elif user_type == 'mid_active':
        # 中活跃用户：平衡但偏向复借
        weights = {
            'reborrow': {'model': 0.38, 'renew': 0.28, 'time': 0.20, 'category': 0.10, 'freq': 0.04},
            'newbook': {'model': 0.42, 'category': 0.38, 'author': 0.14, 'popularity': 0.06},
            'preference': {'model': 0.38, 'category': 0.32, 'author': 0.20, 'similarity': 0.10}
        }
    elif user_type == 'high_active':
        # 高活跃用户：复借权重显著提高
        weights = {
            'reborrow': {'model': 0.35, 'renew': 0.32, 'time': 0.22, 'category': 0.08, 'freq': 0.03},
            'newbook': {'model': 0.40, 'category': 0.35, 'author': 0.16, 'popularity': 0.09},
            'preference': {'model': 0.36, 'category': 0.28, 'author': 0.22, 'similarity': 0.14}
        }
    else:  # super_active
        # 超高活跃用户：复借主导，时间因素更重要
        weights = {
            'reborrow': {'model': 0.32, 'renew': 0.35, 'time': 0.25, 'category': 0.06, 'freq': 0.02},
            'newbook': {'model': 0.38, 'category': 0.32, 'author': 0.20, 'popularity': 0.10},
            'preference': {'model': 0.35, 'category': 0.25, 'author': 0.24, 'similarity': 0.16}
        }

    # 为每本候选书添加类型标识
    features_df['candidate_type'] = features_df['book_id'].map(
        lambda b: candidate_types.get(int(b), 'preference')
    )
    
    # 初始化最终得分
    features_df['final_score'] = 0.0
    
    # 分类型计算得分
    for cand_type in ['reborrow', 'newbook', 'preference', 'recent_10pct']:
        type_mask = features_df['candidate_type'] == cand_type
        if not type_mask.any():
            continue
        
        type_weights = weights.get(cand_type, weights.get('preference', {}))
    
    # 基础分：模型预测
        features_df.loc[type_mask, 'final_score'] = (
            features_df.loc[type_mask, 'pred_score'] * type_weights.get('model', 0.4)
        )
    
    # ========== 多维度增强（根据候选类型应用）==========
    
    # 1. 复借候选：续借次数加分
    reborrow_mask = features_df['candidate_type'] == 'reborrow'
    if reborrow_mask.any() and features_df.loc[reborrow_mask, 'user_book_renews'].max() > 0:
        renew_norm = features_df.loc[reborrow_mask, 'user_book_renews'] / features_df.loc[reborrow_mask, 'user_book_renews'].max()
        renew_w = weights.get('reborrow', {}).get('renew', 0.25)
        features_df.loc[reborrow_mask, 'final_score'] += renew_norm * renew_w
    
    # 2. 复借候选：时间衰减加分（增强版：集成时序特征）
    if reborrow_mask.any():
        current_time = user_interactions['timestamp'].max()
        book_last_time = user_interactions.groupby('book_id')['timestamp'].max()
        
        def time_decay_score(days_ago):
            if days_ago <= 14:
                return 1.00
            elif days_ago <= 30:
                return 0.90
            elif days_ago <= 60:
                return 0.70
            elif days_ago <= 90:
                return 0.45
            else:
                return 0.20
        
        # 计算时间衰减分数
        def calculate_temporal_score(book_id):
            days_ago = (current_time - book_last_time.get(book_id, current_time - 365*86400)) / 86400
            base_decay = time_decay_score(days_ago)
            
            # 如果有时序特征提取器，使用更精确的重复借阅概率
            if temporal_extractor is not None:
                try:
                    reborrow_prob = temporal_extractor.calculate_reborrow_probability(user_id, int(book_id))
                    # 混合时间衰减和重复借阅概率（70%时间衰减 + 30%重复借阅概率）
                    return base_decay * 0.7 + reborrow_prob * 0.3
                except:
                    return base_decay
            return base_decay
        
        features_df.loc[reborrow_mask, 'time_decay'] = features_df.loc[reborrow_mask, 'book_id'].map(
            calculate_temporal_score
        )
        
        if features_df.loc[reborrow_mask, 'time_decay'].max() > 0:
            time_norm = features_df.loc[reborrow_mask, 'time_decay'] / features_df.loc[reborrow_mask, 'time_decay'].max()
            time_w = weights.get('reborrow', {}).get('time', 0.18)
            features_df.loc[reborrow_mask, 'final_score'] += time_norm * time_w
    
    # 3. 所有候选：类别匹配加分
    category_match = features_df['user_cat1_pref'] + features_df['user_cat2_pref']
    if category_match.max() > 0:
        category_norm = category_match / category_match.max()
        
        for cand_type in ['reborrow', 'newbook', 'preference']:
            type_mask = features_df['candidate_type'] == cand_type
            if type_mask.any():
                cat_w = weights.get(cand_type, {}).get('category', 0.15)
                features_df.loc[type_mask, 'final_score'] += category_norm.loc[type_mask] * cat_w
    
    # 4. 新书和偏好候选：作者匹配加分
    newbook_pref_mask = features_df['candidate_type'].isin(['newbook', 'preference'])
    if newbook_pref_mask.any():
        author_match = features_df['user_author_match'] + features_df['user_publisher_match']
        if author_match.max() > 0:
            author_norm = author_match / author_match.max()
            for cand_type in ['newbook', 'preference']:
                type_mask = features_df['candidate_type'] == cand_type
                if type_mask.any():
                    auth_w = weights.get(cand_type, {}).get('author', 0.12)
                    features_df.loc[type_mask, 'final_score'] += author_norm.loc[type_mask] * auth_w
    
    # 5. 新书候选：全局热度加分
    newbook_mask = features_df['candidate_type'] == 'newbook'
    if newbook_mask.any() and features_df.loc[newbook_mask, 'book_popularity'].max() > 0:
        pop_norm = features_df.loc[newbook_mask, 'book_popularity'] / features_df.loc[newbook_mask, 'book_popularity'].max()
        pop_w = weights.get('newbook', {}).get('popularity', 0.08)
        features_df.loc[newbook_mask, 'final_score'] += pop_norm * pop_w
    
    # 6. 复借候选：借阅频次加分
    if reborrow_mask.any():
        book_borrow_freq = user_interactions.groupby('book_id').size()
        features_df.loc[reborrow_mask, 'borrow_freq'] = features_df.loc[reborrow_mask, 'book_id'].map(
            lambda x: book_borrow_freq.get(x, 0)
        )
        if features_df.loc[reborrow_mask, 'borrow_freq'].max() > 0:
            freq_norm = features_df.loc[reborrow_mask, 'borrow_freq'] / features_df.loc[reborrow_mask, 'borrow_freq'].max()
            freq_w = weights.get('reborrow', {}).get('freq', 0.07)
            features_df.loc[reborrow_mask, 'final_score'] += freq_norm * freq_w
    
    # 7. 最近10%候选：特殊加分
    recent_10pct_mask = features_df['candidate_type'] == 'recent_10pct'
    if recent_10pct_mask.any():
        features_df.loc[recent_10pct_mask, 'final_score'] += 0.15
    # 排序并选择得分最高的
    features_df = features_df.sort_values('final_score', ascending=False)
    
    recommended_book = int(features_df.iloc[0]['book_id'])
    if decision_log is not None:
        decision_log[user_id] = 'model'
    return recommended_book


# ========== V5新增：Tier 4 保底策略（如果所有逻辑都失败）==========
# 注：这个函数作为最后的保底，在predict_for_user函数无法返回结果时调用
def tier4_fallback_wrapper(user_id, interactions_df, items_df, encoders):
    """
    Tier 4 保底策略包装函数
    
    当所有推荐逻辑都失败时，使用这个函数确保一定有推荐结果
    """
    try:
        from tiered_recommender import TieredRecommender
        from config_tiered import get_config
        
        tiered_config = get_config()
        tiered_rec = TieredRecommender(items_df, interactions_df, encoders, tiered_config)
        
        user_interactions = interactions_df[interactions_df['user_id'] == user_id].copy()
        user_interactions = user_interactions.sort_values('timestamp', ascending=False)
        
        tier4_result = tiered_rec.tier4_fallback(user_id, user_interactions)
        return tier4_result['book_id']
    except Exception:
        # 如果连保底策略都失败，返回用户最后借阅的书
        user_interactions = interactions_df[interactions_df['user_id'] == user_id]
        if len(user_interactions) > 0:
            user_interactions = user_interactions.sort_values('timestamp', ascending=False)
            return int(user_interactions.iloc[0]['book_id'])
        else:
            # 极端情况：返回全局最热门的书
            global_pop = pd.Series(encoders.get('book_borrow_count', {}))
            if len(global_pop) > 0:
                return int(global_pop.sort_values(ascending=False).index[0])
            else:
                return int(items_df['book_id'].iloc[0])


def generate_submission(model, encoders, norm_params,
                       items_df, interactions_df, target_users,
                       output_path='submission.csv', use_model=True,
                       strategy_output='submission_strategy.csv',
                       user_profiles=None, user_types=None):
    """
    为所有用户生成推荐结果（融合版：智能候选 + 模型打分）
    
    参数:
    - model: DeepFM模型
    - encoders: 编码器
    - norm_params: 归一化参数
    - items_df: 图书信息
    - interactions_df: 交互数据
    - target_users: 目标用户列表
    - output_path: 输出文件路径
    - use_model: 是否使用模型
    - strategy_output: 策略输出文件
    - user_profiles: 用户画像字典（可选，融合模式）
    - user_types: 用户类型字典（可选，融合模式）
    """
    import sys
    import time
    
    print("\n正在为所有用户生成推荐...")
    
    # 检查是否启用融合模式
    fusion_mode = (user_profiles is not None and user_types is not None)
    if fusion_mode:
        print(f"✅ 融合推荐模式：智能候选({len(user_profiles)}用户) + DeepFM模型打分")
    else:
        print("📊 标准推荐模式：三层候选 + DeepFM模型打分")
    
    # 目标用户
    all_users = target_users
    total_users = len(all_users)
    
    print(f"用户总数: {total_users}")
    print()
    
    recommendations = []
    start_time = time.time()
    
    # 从交互数据构建用户历史（book_id 列表）
    user_history = interactions_df.groupby('user_id')['book_id'].apply(list).to_dict()
    
    decision_log = {}
    
    # 🔥 V4优化：预计算用户特征（加速协同过滤5-10倍）
    print("🚀 预计算用户类别和作者特征（for协同过滤）...")
    user_features_cache = {}
    all_users_for_cache = interactions_df['user_id'].unique()
    for uid in all_users_for_cache:
        user_books = user_history.get(uid, [])
        if len(user_books) > 0:
            user_book_info = items_df[items_df['book_id'].isin(user_books)]
            user_features_cache[uid] = {
                'categories': set(user_book_info['二级分类'].dropna()),
                'authors': set(user_book_info['作者'].dropna())
            }
    print(f"✅ 预计算完成：{len(user_features_cache)}个用户")
    
    # ========== 初始化最后一本书预测器和时序特征提取器 ==========
    print("初始化最后一本书重复借阅预测器...")
    last_book_predictor = LastBookReBorrowPredictor(items_df, interactions_df, user_history)
    
    print("初始化时序特征提取器...")
    temporal_extractor = TemporalFeatureExtractor(interactions_df)
    
    # 打印预测器统计信息
    stats = last_book_predictor.get_statistics()
    print(f"  预测器统计: {stats}")
    print()
    
    # 使用tqdm进度条
    from tqdm import tqdm
    
    # 添加并行处理支持
    USE_PARALLEL = True  # 设置为 False 可以禁用并行处理
    N_JOBS = -1  # -1 表示使用所有 CPU 核心
    
    if USE_PARALLEL:
        try:
            from joblib import Parallel, delayed
            import multiprocessing
            
            if N_JOBS == -1:
                n_jobs = min(multiprocessing.cpu_count(), 8)  # 最多使用8个核心
            else:
                n_jobs = N_JOBS
            
            print(f"🚀 使用并行模式: {n_jobs} 个CPU核心")
            print()
            
            # 尝试不同的 backend，优先使用 loky，失败则降级
            parallel_success = False
            backends_to_try = ['loky', 'multiprocessing', 'threading']
            
            for backend in backends_to_try:
                try:
                    print(f"尝试使用 backend: {backend}")
                    
                    # 并行处理所有用户
                    results = Parallel(n_jobs=n_jobs, backend=backend, verbose=5)(
                        delayed(_predict_single_user)(
                            user_id, model, encoders, norm_params, user_history, 
                            items_df, interactions_df, use_model,
                            last_book_predictor, temporal_extractor,
                            user_profiles, user_types, user_features_cache
                        ) for user_id in all_users
                    )
                    
                    # 收集结果并显示进度
                    for user_id, recommended_book in tqdm(results, desc="收集结果", unit="user"):
                        recommendations.append({
                            'user_id': user_id,
                            'book_id': recommended_book
                        })
                    
                    parallel_success = True
                    print(f"✓ 并行处理成功 (使用 {backend} backend)")
                    break
                    
                except (UnicodeEncodeError, OSError, RuntimeError) as e:
                    print(f"⚠️  {backend} backend 失败: {str(e)[:100]}")
                    if backend == backends_to_try[-1]:
                        print("所有并行 backend 均失败，降级为单进程模式")
                        USE_PARALLEL = False
                    else:
                        print(f"尝试下一个 backend...")
                        continue
        
        except ImportError:
            print("⚠️  joblib 未安装，使用单进程模式")
            print("   提示: 运行 'pip install joblib' 来启用并行处理")
            USE_PARALLEL = False
    
    if not USE_PARALLEL:
        # 单进程模式
        for user_id in tqdm(all_users, desc="生成推荐", unit="user"):
            # 获取用户画像和类型
            user_profile = user_profiles.get(user_id) if user_profiles else None
            user_type = user_types.get(user_id) if user_types else None
            
            # 生成推荐
            recommended_book = predict_for_user(
                user_id, model, encoders, norm_params,
                user_history, items_df, interactions_df,
                use_model=use_model,
                decision_log=decision_log,
                last_book_predictor=last_book_predictor,
                temporal_extractor=temporal_extractor,
                user_profile=user_profile,
                user_type=user_type,
                user_features_cache=user_features_cache
            )
            
            recommendations.append({
                'user_id': user_id,
                'book_id': recommended_book
            })
    
    # 打印总用时和统计信息
    total_time = time.time() - start_time
    total_minutes = int(total_time / 60)
    total_seconds = int(total_time % 60)
    print(f"\n推荐生成完成！总用时: {total_minutes}分{total_seconds}秒")
    
    # 简要统计
    print(f"\n已为 {total_users} 位目标用户生成推荐。")
    
    # 保存结果
    submission_df = pd.DataFrame(recommendations)
    
    # 确保 book_id 是整数类型
    submission_df['book_id'] = submission_df['book_id'].astype(int)
    submission_df['user_id'] = submission_df['user_id'].astype(int)
    
    submission_df.to_csv(output_path, index=False)
    # 统计来源
    try:
        strat_df = pd.DataFrame([
            {'user_id': uid, 'source': src} for uid, src in decision_log.items()
        ])
        if len(strat_df) > 0:
            strat_df.to_csv(strategy_output, index=False)
            src_counts = strat_df['source'].value_counts().to_dict()
            print("\n推荐来源统计:")
            for k, v in src_counts.items():
                print(f"- {k}: {v}")
    except Exception:
        pass
    
    print(f"\n推荐结果已保存到 {output_path}")
    print(f"共生成 {len(submission_df)} 条推荐")
    
    return submission_df


def main():
    """主函数（融合版）"""
    print("=" * 60)
    print("高校图书馆借阅预测推荐系统 - 融合版")
    print("=" * 60)
    
    # 1. 加载模型与静态数据（自动检测多任务模型）
    print("\n🔍 检测可用模型...")
    model, encoders, norm_params, items_df, global_interactions_df = load_model_and_data(
        model_path='final_deepfm_model.pth',
        data_dir='processed_data',
        use_multitask=True  # 优先使用多任务模型（如果存在）
        )
    
    # 1.2 尝试加载用户画像（融合模式）
    user_profiles = None
    user_types = None
    try:
        import pickle
        with open('processed_data/user_profiles.pkl', 'rb') as f:
            profile_data = pickle.load(f)
            user_profiles = profile_data['profiles']
            user_types = profile_data['types']
        
        print(f"\n✅ 用户画像加载成功: {len(user_profiles)} 个用户")
        print("🎯 启用融合推荐模式（智能候选 + DeepFM模型打分）")
        
        # 统计用户类型分布
        from collections import Counter
        type_counts = Counter(user_types.values())
        print("\n用户类型分布:")
        for utype, count in type_counts.most_common():
            print(f"  {utype:20s}: {count:4d} ({count/len(user_types)*100:.1f}%)")
        
    except FileNotFoundError:
        print("\n⚠️  未找到用户画像文件 (processed_data/user_profiles.pkl)")
        print("📊 使用标准推荐模式（三层候选 + DeepFM模型打分）")
        print("💡 提示：运行 'python user_profiling.py' 可生成用户画像，启用融合模式")
    except Exception as e:
        print(f"\n⚠️  用户画像加载失败: {e}")
        print("📊 降级到标准推荐模式")
    
    # 1.5 构建院系-近期热度映射（忽略的信息：群体近期兴趣偏移）
    dept_book_recent, dept_c2_recent = build_dept_recent_maps(global_interactions_df, window_days=90)

    # 2. 加载预测用交互（所有用户）
    interactions_df, target_users, user_history = load_inference_data(
        train_path='inter_merged_enriched.csv',
        user_info_path='data/user.csv',
        num_target_users=None  # None表示使用所有用户
    )

    # 2.5 提升点：系列/套装补全（同系列下一册优先）
    # 构建书目系列键和索引
    items_df['series_key'] = None
    items_df['series_idx'] = None
    parsed = items_df['题名'].apply(lambda x: extract_series_info(x))
    items_df.loc[:, 'series_key'] = parsed.apply(lambda x: x[0])
    items_df.loc[:, 'series_idx'] = parsed.apply(lambda x: x[1])

    # 3. 生成推荐（所有用户，传递用户画像）
    submission_df = generate_submission(
        model, encoders, norm_params,
        items_df, interactions_df, target_users,
        output_path='submission.csv',
        user_profiles=user_profiles,
        user_types=user_types
    )
    
    # 3. 打印统计信息
    print("\n" + "=" * 60)
    print("推荐生成完成！")
    print("=" * 60)
    print(f"推荐用户数: {submission_df['user_id'].nunique()}")
    print(f"推荐图书数: {submission_df['book_id'].nunique()}")
    print("\n前10条推荐:")
    print(submission_df.head(10))
    print("=" * 60)


if __name__ == '__main__':
    main()

