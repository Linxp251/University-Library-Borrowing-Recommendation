# -*- coding: utf-8 -*-
"""
Encoders 存储结构重构工具
将原来的 encoders.pkl 拆分为多个小文件，加快加载速度
"""

import pickle
import os


def split_encoders(encoders_path='processed_data/encoders.pkl', output_dir='processed_data'):
    """
    将 encoders.pkl 拆分为多个文件
    
    拆分策略:
    - encoders.pkl        -> 只包含编码器
    - user_stats.pkl      -> 用户统计特征
    - book_stats.pkl      -> 图书统计特征
    - user_preferences.pkl -> 用户偏好特征
    - cross_features.pkl  -> 交叉特征
    - metadata.pkl        -> 元数据
    """
    print("=" * 80)
    print("Encoders 存储结构重构")
    print("=" * 80)
    
    # 1. 加载原始 encoders.pkl
    print(f"\n1. 加载原始文件: {encoders_path}")
    with open(encoders_path, 'rb') as f:
        original_encoders = pickle.load(f)
    
    print(f"   原始文件大小: {os.path.getsize(encoders_path) / 1024 / 1024:.2f} MB")
    print(f"   包含键数量: {len(original_encoders)}")
    
    # 2. 分类数据
    print("\n2. 分类数据...")
    
    # 编码器（只包含映射）
    encoders_only = {}
    encoder_keys = ['user_encoder', 'book_encoder', 'gender_encoder', 'dept_encoder',
                   'category1_encoder', 'category2_encoder', 'publisher_encoder', 
                   'author_encoder', 'grade_encoder', 'type_encoder']
    for key in encoder_keys:
        if key in original_encoders:
            encoders_only[key] = original_encoders[key]
    
    # 用户统计
    user_stats = {}
    user_stat_keys = ['user_borrow_count', 'user_renew_count', 'user_avg_renew',
                     'user_borrow_freq', 'user_diversity', 'user_interval_std',
                     'user_recent_activity']
    for key in user_stat_keys:
        if key in original_encoders:
            user_stats[key] = original_encoders[key]
    
    # 图书统计
    book_stats = {}
    book_stat_keys = ['book_borrow_count', 'book_renew_count', 'book_unique_users',
                     'book_popularity_trend', 'book_avg_renew_rate',
                     'category_avg_popularity', 'category_avg_renew_rate',
                     'category2_avg_popularity', 'category2_avg_renew_rate',
                     'author_avg_popularity', 'author_total_borrows',
                     'publisher_avg_popularity', 'publisher_total_borrows']
    for key in book_stat_keys:
        if key in original_encoders:
            book_stats[key] = original_encoders[key]
    
    # 用户偏好
    user_preferences = {}
    pref_keys = ['user_category1_pref', 'user_category2_pref',
                'user_author_pref', 'user_publisher_pref', 'user_book_renew']
    for key in pref_keys:
        if key in original_encoders:
            user_preferences[key] = original_encoders[key]
    
    # 交叉特征
    cross_features = {}
    cross_keys = ['user_dept_cat_pref', 'user_dept_cat2_pref', 'user_grade_cat_pref']
    for key in cross_keys:
        if key in original_encoders:
            cross_features[key] = original_encoders[key]
    
    # 元数据
    metadata = {}
    meta_keys = ['feature_sizes', 'num_users', 'num_books', 'num_categories']
    for key in meta_keys:
        if key in original_encoders:
            metadata[key] = original_encoders[key]
    
    # 3. 保存分离后的文件
    print("\n3. 保存分离后的文件...")
    
    files_to_save = [
        ('encoders_only.pkl', encoders_only, '编码器'),
        ('user_stats.pkl', user_stats, '用户统计'),
        ('book_stats.pkl', book_stats, '图书统计'),
        ('user_preferences.pkl', user_preferences, '用户偏好'),
        ('cross_features.pkl', cross_features, '交叉特征'),
        ('metadata.pkl', metadata, '元数据')
    ]
    
    total_size = 0
    for filename, data, desc in files_to_save:
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        size_mb = os.path.getsize(filepath) / 1024 / 1024
        total_size += size_mb
        print(f"   ✓ {filepath}")
        print(f"     {desc}: {len(data)} 个键, {size_mb:.2f} MB")
    
    # 4. 统计
    print("\n4. 统计信息:")
    original_size = os.path.getsize(encoders_path) / 1024 / 1024
    print(f"   原始文件: {original_size:.2f} MB")
    print(f"   分离后总计: {total_size:.2f} MB")
    print(f"   压缩比: {total_size/original_size:.2%}")
    
    # 5. 创建加载工具
    print("\n5. 创建快速加载工具...")
    create_loader_utility(output_dir)
    
    print("\n" + "=" * 80)
    print("✓ 重构完成！")
    print("=" * 80)
    print("\n使用方法:")
    print("  from encoders_loader import load_encoders_fast")
    print("  encoders = load_encoders_fast(mode='full')  # 加载所有")
    print("  encoders = load_encoders_fast(mode='minimal')  # 只加载编码器")


def create_loader_utility(output_dir='processed_data'):
    """创建快速加载工具"""
    loader_code = '''# -*- coding: utf-8 -*-
"""
Encoders 快速加载工具
支持按需加载，提升加载速度
"""

import pickle
import os


def load_encoders_fast(mode='full', data_dir='processed_data'):
    """
    快速加载 encoders
    
    参数:
    - mode: 加载模式
        - 'full': 加载所有数据（兼容原版）
        - 'minimal': 只加载编码器（最快）
        - 'train': 训练所需（编码器 + 统计 + 偏好）
        - 'predict': 预测所需（编码器 + 统计 + 偏好 + 交叉特征）
    - data_dir: 数据目录
    
    返回:
    - encoders 字典
    """
    encoders = {}
    
    # 编码器（必需）
    with open(os.path.join(data_dir, 'encoders_only.pkl'), 'rb') as f:
        encoders.update(pickle.load(f))
    
    if mode == 'minimal':
        return encoders
    
    # 元数据（必需）
    with open(os.path.join(data_dir, 'metadata.pkl'), 'rb') as f:
        encoders.update(pickle.load(f))
    
    if mode in ['train', 'predict', 'full']:
        # 用户统计
        with open(os.path.join(data_dir, 'user_stats.pkl'), 'rb') as f:
            encoders.update(pickle.load(f))
        
        # 图书统计
        with open(os.path.join(data_dir, 'book_stats.pkl'), 'rb') as f:
            encoders.update(pickle.load(f))
        
        # 用户偏好
        with open(os.path.join(data_dir, 'user_preferences.pkl'), 'rb') as f:
            encoders.update(pickle.load(f))
    
    if mode in ['predict', 'full']:
        # 交叉特征
        with open(os.path.join(data_dir, 'cross_features.pkl'), 'rb') as f:
            encoders.update(pickle.load(f))
    
    return encoders


def load_encoders_legacy(encoders_path='processed_data/encoders.pkl'):
    """
    加载原版 encoders.pkl（向后兼容）
    """
    with open(encoders_path, 'rb') as f:
        return pickle.load(f)


if __name__ == '__main__':
    import time
    
    print("测试加载速度...")
    
    # 测试 minimal 模式
    start = time.time()
    enc = load_encoders_fast(mode='minimal')
    print(f"Minimal 模式: {time.time() - start:.3f} 秒, {len(enc)} 个键")
    
    # 测试 train 模式
    start = time.time()
    enc = load_encoders_fast(mode='train')
    print(f"Train 模式: {time.time() - start:.3f} 秒, {len(enc)} 个键")
    
    # 测试 full 模式
    start = time.time()
    enc = load_encoders_fast(mode='full')
    print(f"Full 模式: {time.time() - start:.3f} 秒, {len(enc)} 个键")
    
    # 测试原版
    start = time.time()
    enc = load_encoders_legacy()
    print(f"Legacy 模式: {time.time() - start:.3f} 秒, {len(enc)} 个键")
'''
    
    loader_path = os.path.join(output_dir, 'encoders_loader.py')
    with open(loader_path, 'w', encoding='utf-8') as f:
        f.write(loader_code)
    
    print(f"   ✓ 创建加载工具: {loader_path}")


if __name__ == '__main__':
    # 检查原始文件是否存在
    if not os.path.exists('processed_data/encoders.pkl'):
        print("❌ 错误: processed_data/encoders.pkl 不存在")
        print("   请先运行 preprocess.py 生成 encoders.pkl")
    else:
        split_encoders()
