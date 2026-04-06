# -*- coding: utf-8 -*-
"""
高校图书馆借阅预测推荐系统 - 模型训练
"""

import pandas as pd
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import pickle
import os
import sys
from datetime import datetime

from model import DeepFM
from dataset import LibraryDataset, normalize_continuous_features
import warnings

warnings.filterwarnings('ignore')


class TrainingLogger:
    """训练日志记录器 - 同时输出到控制台和文件"""
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()


def load_processed_data(data_dir='processed_data'):
    """加载预处理后的数据"""
    print(f"正在加载预处理数据从 {data_dir}/...")
    
    # 🔥 优先加载包含协同特征的增强样本
    collab_samples_path = os.path.join(data_dir, 'train_samples_with_collab.csv')
    standard_samples_path = os.path.join(data_dir, 'train_samples.csv')
    
    use_collab = False
    if os.path.exists(collab_samples_path):
        print(f"✨ 检测到协同特征增强样本: {collab_samples_path}")
        train_samples = pd.read_csv(collab_samples_path)
        use_collab = True
    else:
        print(f"加载标准训练样本: {standard_samples_path}")
        train_samples = pd.read_csv(standard_samples_path)
        print("⚠️  提示: 运行 python integrate_collaborative_features.py 生成协同特征")
    
    # 加载编码器
    with open(os.path.join(data_dir, 'encoders.pkl'), 'rb') as f:
        encoders = pickle.load(f)
    
    # 🔥 加载协同特征（如果存在）
    collab_features_path = os.path.join(data_dir, 'collaborative_features.pkl')
    if use_collab and os.path.exists(collab_features_path):
        with open(collab_features_path, 'rb') as f:
            collab_features = pickle.load(f)
        # 将协同特征合并到 encoders
        encoders['dept_similarity'] = collab_features.get('dept_similarity', {})
        encoders['dept_book_pop'] = collab_features.get('dept_book_pop', {})
        encoders['cf_scores'] = collab_features.get('cf_scores', {})
        print("✅ 协同特征已加载到 encoders")
    
    print(f"训练样本数: {len(train_samples)}")
    print(f"特征维度: {encoders['feature_sizes']}")
    if use_collab:
        print("✅ 使用协同特征（+3个特征）")
    
    return train_samples, encoders, use_collab


def prepare_datasets(train_samples: pd.DataFrame, encoders: dict,
                     val_interactions_path: str = 'splits/inter_val.csv',
                     use_collab: bool = False):
    """准备训练集（来自预处理样本）与验证集（来自指定验证交互集）。
    
    🔥 优化版本：
    - 预构建字典，避免重复DataFrame查询（10-20倍速度提升）
    - 提取特征构造函数，避免代码重复
    - 添加时序特征和协同特征
    """
    print(f"\n验证集来源: {val_interactions_path}")
    
    # 🔥 使用 config.py 统一管理特征
    from config import get_categorical_features, get_continuous_features
    
    categorical_features = get_categorical_features('deepfm')
    
    # 检测是否有协同特征
    has_collab = all(f in train_samples.columns for f in ['user_dept_similarity', 'book_dept_popularity', 'book_cf_score'])
    continuous_features = get_continuous_features(use_temporal=True, use_collab=has_collab)
    
    if has_collab:
        print(f"✅ 协同特征已启用，连续特征总数: {len(continuous_features)}")
    else:
        print(f"⚠️  未检测到协同特征，使用基础特征: {len(continuous_features)}个")
    
    # 训练集直接使用预处理后的样本
    train_df = train_samples.copy()

    # 构造验证样本：从 splits/inter_val.csv 读取交互，做与训练相同的特征与负采样
    print("\n正在构建验证集样本（基于 splits/inter_val.csv）...")
    print("  🔥 使用优化版本（10-20倍速度提升）")
    val_inter = pd.read_csv(val_interactions_path)

    # 必要信息补齐：用户属性与图书元数据
    items_df = pd.read_csv('data/item.csv')
    user_df = pd.read_csv('data/user.csv')
    if '借阅人' in user_df.columns:
        user_df = user_df.rename(columns={'借阅人': 'user_id'})
    
    # 🔥 优化1: 预构建字典，避免重复DataFrame查询
    print("  构建用户/图书信息字典...")
    user_info_dict = {}
    for _, row in user_df.iterrows():
        user_info_dict[row['user_id']] = {
            'gender': row.get('性别', 'Unknown'),
            'dept': row.get('DEPT', 'Unknown'),
            'grade': row.get('年级', 'Unknown')
        }
    
    book_info_dict = {}
    for _, row in items_df.iterrows():
        book_info_dict[row['book_id']] = {
            'category1': row['一级分类'],
            'category2': row['二级分类'],
            'publisher': row['出版社'],
            'author': row['作者']
        }

    # 生成用户历史（用于负采样）
    user_history = val_inter.groupby('user_id')['book_id'].apply(set).to_dict()
    all_books = set(items_df['book_id'].unique())
    
    # 🔥 优化2: 提取特征构造函数，避免代码重复
    def build_sample(user_id, book_id, label, renew_count=0):
        """构造样本特征（统一逻辑）"""
        # 从预构建字典获取信息
        user_info = user_info_dict.get(user_id, {})
        book_info = book_info_dict.get(book_id)
        
        if not book_info:
            return None
        
        # 构造特征
        sample = {
            'user_id': user_id,
            'book_id': book_id,
            'gender': user_info.get('gender', 'Unknown'),
            'dept': user_info.get('dept', 'Unknown'),
            'category1': book_info['category1'],
            'category2': book_info['category2'],
            'publisher': book_info['publisher'],
            'author': book_info['author'],
            'renew_count': renew_count,
            'user_total_borrows': encoders.get('user_borrow_count', {}).get(user_id, 0),
            'user_total_renews': encoders.get('user_renew_count', {}).get(user_id, 0),
            'book_popularity': encoders.get('book_borrow_count', {}).get(book_id, 0),
            'user_book_renews': encoders.get('user_book_renew', {}).get((user_id, book_id), 0),
            'user_cat1_pref': encoders.get('user_category1_pref', {}).get(user_id, {}).get(book_info['category1'], 0),
            'user_cat2_pref': encoders.get('user_category2_pref', {}).get(user_id, {}).get(book_info['category2'], 0),
            'user_author_match': encoders.get('user_author_pref', {}).get(user_id, {}).get(book_info['author'], 0),
            'user_publisher_match': encoders.get('user_publisher_pref', {}).get(user_id, {}).get(book_info['publisher'], 0),
            'user_borrow_freq': encoders.get('user_borrow_freq', {}).get(user_id, 0.0),
            'user_diversity': encoders.get('user_diversity', {}).get(user_id, 0.0),
            'user_interval_std': encoders.get('user_interval_std', {}).get(user_id, 0.0),
            'book_trend': encoders.get('book_popularity_trend', {}).get(book_id, 1.0),
            'book_renew_rate': encoders.get('book_avg_renew_rate', {}).get(book_id, 0.0),
            'dept_cat_pref': encoders.get('user_dept_cat_pref', {}).get((user_id, user_info.get('dept')), {}).get(book_info['category1'], 0),
            'dept_cat2_pref': encoders.get('user_dept_cat2_pref', {}).get((user_id, user_info.get('dept')), {}).get(book_info['category2'], 0),
            'grade_cat_pref': encoders.get('user_grade_cat_pref', {}).get((user_id, user_info.get('grade')), {}).get(book_info['category1'], 0),
            'label': label
        }
        
        # 🔥 添加时序特征
        user_temporal = encoders.get('user_recent_activity', {}).get(user_id, {})
        sample['recent_30d_borrows'] = user_temporal.get('recent_30d_borrows', 0)
        sample['recent_7d_borrows'] = user_temporal.get('recent_7d_borrows', 0)
        sample['days_since_last_borrow'] = user_temporal.get('days_since_last_borrow', 999)
        sample['borrow_acceleration'] = user_temporal.get('borrow_acceleration', 0)
        
        # 🔥 添加协同特征（如果存在）- 强制类型转换
        if 'dept_similarity' in encoders:
            # dept_similarity 的键是 (user_id, dept)
            val = encoders['dept_similarity'].get((user_id, user_info.get('dept', 'Unknown')), 0.0)
            sample['user_dept_similarity'] = float(val) if isinstance(val, (int, float, np.number)) else 0.0
        if 'dept_book_pop' in encoders:
            # dept_book_pop 的键是 (dept, book_id)
            val = encoders['dept_book_pop'].get((user_info.get('dept', 'Unknown'), book_id), 0.0)
            sample['book_dept_popularity'] = float(val) if isinstance(val, (int, float, np.number)) else 0.0
        if 'cf_scores' in encoders:
            # cf_scores 的键是 book_id
            val = encoders['cf_scores'].get(book_id, 0.0)
            sample['book_cf_score'] = float(val) if isinstance(val, (int, float, np.number)) else 0.0
        
        return sample

    samples = []
    print("  构造正样本...")
    # 正样本 - 使用统一函数
    for _, row in val_inter.iterrows():
        user_id = int(row['user_id'])
        book_id = int(row['book_id'])
        renew_count = int(row['续借次数']) if '续借次数' in row else 0
        
        sample = build_sample(user_id, book_id, label=1, renew_count=renew_count)
        if sample:
            samples.append(sample)

    # 🔥 负样本：使用统一函数，代码简化
    print("  构造负样本（1:4比例）...")
    for user_id, borrowed in user_history.items():
        unborrowed = list(all_books - set(borrowed))
        if not unborrowed:
            continue
        num_neg = min(len(borrowed) * 4, len(unborrowed))
        neg_books = np.random.choice(unborrowed, size=num_neg, replace=False)

        for book_id in neg_books:
            sample = build_sample(int(user_id), int(book_id), label=0, renew_count=0)
            if sample:
                samples.append(sample)

    val_df = pd.DataFrame(samples)

    # 计算交叉特征（若存在）
    dept_cat_pref_map = encoders.get('user_dept_cat_pref', {})
    dept_cat2_pref_map = encoders.get('user_dept_cat2_pref', {})
    grade_cat_pref_map = encoders.get('user_grade_cat_pref', {})

    def assign_cross_features(df):
        # 院系×一级分类
        if len(dept_cat_pref_map) == 0 or 'dept' not in df.columns:
            df['dept_cat_pref'] = 0
        else:
            df['dept_cat_pref'] = [
                dept_cat_pref_map.get((user_id, dept), {}).get(category1, 0)
                for user_id, dept, category1 in zip(df['user_id'], df['dept'], df['category1'])
            ]
        
        # 院系×二级分类
        if len(dept_cat2_pref_map) == 0 or 'dept' not in df.columns:
            df['dept_cat2_pref'] = 0
        else:
            df['dept_cat2_pref'] = [
                dept_cat2_pref_map.get((user_id, dept), {}).get(category2, 0)
                for user_id, dept, category2 in zip(df['user_id'], df['dept'], df['category2'])
            ]
        
        # 年级×一级分类
        if len(grade_cat_pref_map) == 0 or 'grade' not in df.columns:
            df['grade_cat_pref'] = 0
        else:
            df['grade_cat_pref'] = [
                grade_cat_pref_map.get((user_id, grade), {}).get(category1, 0)
                for user_id, grade, category1 in zip(df['user_id'], df['grade'], df['category1'])
            ]
        
        return df

    train_df = assign_cross_features(train_df)
    val_df = assign_cross_features(val_df)

    # 🔥 确保协同特征列存在且为数值类型（如果使用协同特征）
    if use_collab:
        collab_cols = ['user_dept_similarity', 'book_dept_popularity', 'book_cf_score']
        for col in collab_cols:
            # 验证集
            if col not in val_df.columns:
                print(f"  ⚠️  验证集缺少 {col}，填充为0")
                val_df[col] = 0.0
            else:
                # 强制转换为数值类型
                val_df[col] = pd.to_numeric(val_df[col], errors='coerce').fillna(0.0)
            
            # 训练集
            if col not in train_df.columns:
                print(f"  ⚠️  训练集缺少 {col}，填充为0")
                train_df[col] = 0.0
            else:
                # 强制转换为数值类型
                train_df[col] = pd.to_numeric(train_df[col], errors='coerce').fillna(0.0)
    
    # 编码类别特征
    def enc_map(series, mapping):
        return series.map(lambda x: mapping.get(x, 0))

    val_df['user_id_enc'] = enc_map(val_df['user_id'], encoders['user_encoder'])
    val_df['book_id_enc'] = enc_map(val_df['book_id'], encoders['book_encoder'])
    val_df['gender_enc'] = enc_map(val_df['gender'], encoders['gender_encoder'])
    val_df['dept_enc'] = enc_map(val_df['dept'], encoders['dept_encoder'])
    val_df['category1_enc'] = enc_map(val_df['category1'], encoders['category1_encoder'])
    val_df['category2_enc'] = enc_map(val_df['category2'], encoders['category2_encoder'])
    val_df['publisher_enc'] = enc_map(val_df['publisher'], encoders['publisher_encoder'])
    val_df['author_enc'] = enc_map(val_df['author'], encoders['author_encoder'])

    # 新增：年级/类型编码（若存在于 encoders）
    if 'grade_encoder' in encoders:
        train_df['grade_enc'] = train_df.get('grade_enc', 0)
        val_df['grade_enc'] = val_df.get('grade_enc', 0)
    else:
        train_df['grade_enc'] = 0
        val_df['grade_enc'] = 0
    if 'type_encoder' in encoders:
        train_df['type_enc'] = train_df.get('type_enc', 0)
        val_df['type_enc'] = val_df.get('type_enc', 0)
    else:
        train_df['type_enc'] = 0
        val_df['type_enc'] = 0

    # 归一化连续特征（以训练集统计为基）
    print("\n正在归一化连续特征（以训练集为基准）...")
    train_df, val_df, norm_params = normalize_continuous_features(
        train_df, val_df, continuous_features
    )
    
    with open('processed_data/norm_params.pkl', 'wb') as f:
        pickle.dump(norm_params, f)
    
    # 构建 Dataset
    train_dataset = LibraryDataset(train_df, categorical_features, continuous_features)
    val_dataset = LibraryDataset(val_df, categorical_features, continuous_features)

    print(f"训练集大小: {len(train_df)} | 验证集大小: {len(val_df)}")
    
    return train_dataset, val_dataset, categorical_features, continuous_features


def train_model(train_dataset, val_dataset, feature_sizes, 
                num_continuous_features,
                embedding_size=64, hidden_dims=[1024, 512, 256],
                dropout=[0.4, 0.3, 0.2], batch_size=512,
                learning_rate=0.002, weight_decay=1e-4,
                epochs=100, use_cuda=True):
    """训练 DeepFM 模型"""
    
    print("\n" + "=" * 60)
    print("开始训练 DeepFM 模型")
    print("=" * 60)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0  # Windows 下设置为 0
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0
    )
    
    # 创建模型（优化版：更大容量+注意力+残差+更多特征）
    model = DeepFM(
        feature_sizes=feature_sizes,
        embedding_size=embedding_size,
        hidden_dims=hidden_dims,
        dropout=dropout,
        num_continuous_features=num_continuous_features,  # 🔥 动态：21或24个（含协同特征）
        use_attention=True,   # 启用注意力机制
        use_residual=True,    # 启用残差连接
        use_cuda=use_cuda,
        verbose=True
    )
    
    # 优化器
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=learning_rate, 
        weight_decay=weight_decay
    )
    
    # 学习率调度器（优化后：更长耐心+更小衰减）
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min',           # 监控验证损失最小化
        factor=0.6,           # 每次降低40%（更温和）
        patience=10,          # 增加耐心值
        min_lr=1e-6           # 最小学习率
    )
    
    # 训练模型
    print(f"\n训练参数:")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"  Weight Decay: {weight_decay}")
    print(f"  Epochs: {epochs}")
    print(f"  Embedding Size: {embedding_size}")
    print(f"  Hidden Dims: {hidden_dims}")
    print(f"  Dropout: {dropout}")
    print()
    
    train_losses, val_losses = model.fit(
        train_loader, 
        val_loader, 
        optimizer, 
        epochs=epochs,
        verbose=True,
        print_every=50,
        save_path='best_deepfm_model.pth',
        use_focal_loss=False,  # 🔥 改用标准BCE Loss，避免过拟合
        scheduler=scheduler,
        gradient_clip=1.0,
        patience=20,
        label_smoothing=0.1  # 🔥 添加标签平滑，进一步防止过拟合
    )
    
    print("\n" + "=" * 60)
    print("模型训练完成！")
    print("=" * 60)
    
    return model, train_losses, val_losses


def main():
    """主函数"""
    # 🔥 初始化日志记录器
    os.makedirs('logs', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f'logs/training_{timestamp}.log'
    
    logger = TrainingLogger(log_file)
    sys.stdout = logger
    sys.stderr = logger
    
    print("=" * 60)
    print("高校图书馆借阅预测推荐系统 - 模型训练")
    print("=" * 60)
    print(f"📋 训练日志: {log_file}")
    print(f"🕐 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # 1. 加载预处理数据
    train_samples, encoders, use_collab = load_processed_data()
    
    # 2. 准备数据集（验证集来自 splits/inter_val.csv）
    train_dataset, val_dataset, categorical_features, continuous_features = \
        prepare_datasets(train_samples, encoders, val_interactions_path='splits/inter_val.csv', use_collab=use_collab)
    
    # 3. 训练模型（优化参数：更大容量+更多交叉特征）
    model, train_losses, val_losses = train_model(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        feature_sizes=encoders['feature_sizes'],
        num_continuous_features=len(continuous_features),  # 🔥 动态传递特征数量
        embedding_size=32,  # 🔥 进一步减小embedding
        hidden_dims=[256, 128, 64],  # 🔥 再次减小网络（原来一半）
        dropout=[0.7, 0.6, 0.5],  # 🔥 更强dropout
        batch_size=256,  # 🔥 减小batch size增加噪声
        learning_rate=0.0002,  # 🔥 更低学习率
        weight_decay=5e-3,  # 🔥 更强L2（5倍）
        epochs=100,
        use_cuda=torch.cuda.is_available()
    )
    
    # 4. 保存最终模型
    print("\n正在保存最终模型...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'feature_sizes': encoders['feature_sizes'],
        'embedding_size': 32,  # 更新为优化后的embedding大小
        'hidden_dims': [256, 128, 64],  # 更新为优化后的隐藏层配置
        'categorical_features': categorical_features,
        'continuous_features': continuous_features,
    }, 'final_deepfm_model.pth')
    
    print("最终模型已保存到 final_deepfm_model.pth")
    
    # 5. 打印训练总结
    print("\n" + "=" * 60)
    print("训练总结")
    print("=" * 60)
    print(f"最终训练损失: {train_losses[-1]:.4f}")
    print(f"最终验证损失: {val_losses[-1]:.4f}")
    print(f"最佳验证损失: {min(val_losses):.4f}")
    print("=" * 60)
    
    # 🔥 日志结束
    print(f"\n🕐 结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📋 完整日志已保存: {log_file}")
    print("=" * 60)
    
    # 关闭日志文件
    logger.close()


if __name__ == '__main__':
    main()

