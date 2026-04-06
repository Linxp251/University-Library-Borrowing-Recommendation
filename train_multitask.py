# -*- coding: utf-8 -*-
"""
高校图书馆借阅预测推荐系统 - 多任务模型训练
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

from model_multitask import MultitaskDeepFM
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


class MultiTaskDataset(Dataset):
    """多任务数据集"""
    
    def __init__(self, samples_df, encoders, text_features=None):
        """
        参数:
        - samples_df: 训练样本DataFrame
        - encoders: 编码器字典
        - text_features: 文本特征字典 {book_id: embedding}
        """
        self.samples = samples_df
        self.encoders = encoders
        self.text_features = text_features
        
        # 🔥 使用 config.py 统一管理特征
        try:
            from config import get_categorical_features, get_continuous_features
            
            # 类别特征（MultiTask模式：8个，不含 grade_enc 和 type_enc）
            cat_feature_names = ['user_id', 'book_id', 'gender', 'dept', 'category1', 'category2', 'publisher', 'author']
            self.cat_features = cat_feature_names
            
            # 编码器键名映射
            self.encoder_keys = {
                'user_id': 'user_encoder',
                'book_id': 'book_encoder',
                'gender': 'gender_encoder',
                'dept': 'dept_encoder',
                'category1': 'category1_encoder',
                'category2': 'category2_encoder',
                'publisher': 'publisher_encoder',
                'author': 'author_encoder'
            }
            
            # 连续特征（使用config，自动包含时序特征，检测协同特征）
            has_collab = all(f in samples_df.columns for f in ['user_dept_similarity', 'book_dept_popularity', 'book_cf_score'])
            self.continuous_features = get_continuous_features(
                use_temporal=True, 
                use_collab=has_collab, 
                model_type='multitask'  # MultiTask模式：无 renew_count
            )
            
            if has_collab:
                print(f"  ✅ MultiTask: 协同特征已启用，连续特征总数: {len(self.continuous_features)}")
            
        except ImportError:
            # 如果没有 config.py，使用硬编码（向后兼容）
            self.cat_features = ['user_id', 'book_id', 'gender', 'dept', 'category1', 'category2', 'publisher', 'author']
            self.encoder_keys = {
                'user_id': 'user_encoder', 'book_id': 'book_encoder',
                'gender': 'gender_encoder', 'dept': 'dept_encoder',
                'category1': 'category1_encoder', 'category2': 'category2_encoder',
                'publisher': 'publisher_encoder', 'author': 'author_encoder'
            }
            self.continuous_features = [
                'user_total_borrows', 'user_total_renews', 'book_popularity',
                'user_book_renews', 'user_cat1_pref', 'user_cat2_pref',
                'user_author_match', 'user_publisher_match',
                'user_borrow_freq', 'user_diversity', 'user_interval_std',
                'book_trend', 'book_renew_rate', 'dept_cat_pref',
                'dept_cat2_pref', 'grade_cat_pref',
                'recent_30d_borrows', 'recent_7d_borrows',
                'days_since_last_borrow', 'borrow_acceleration'
            ]
        
        # 文本embedding维度
        self.text_dim = 128
        if text_features and len(text_features) > 0:
            sample_emb = next(iter(text_features.values()))
            if isinstance(sample_emb, np.ndarray):
                self.text_dim = sample_emb.shape[0]
            elif isinstance(sample_emb, list):
                self.text_dim = len(sample_emb)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        row = self.samples.iloc[idx]
        
        # ========== 类别特征 ==========
        xi = []
        xv = []
        for feat in self.cat_features:
            encoder_key = self.encoder_keys[feat]
            encoder = self.encoders[encoder_key]
            val = row[feat]
            if val in encoder:
                xi.append(encoder[val])
                xv.append(1.0)
            else:
                # 使用0作为未知值（应该确保0是有效的索引）
                # 注意：训练数据中不应该有未知值
                xi.append(0)
                xv.append(0.0)
        
        xi = torch.LongTensor(xi)
        xv = torch.FloatTensor(xv)
        
        # ========== 连续特征 ==========
        xc = []
        for feat in self.continuous_features:
            xc.append(float(row[feat]))
        xc = torch.FloatTensor(xc)
        
        # ========== 文本特征 ==========
        book_id = row['book_id']
        if self.text_features and book_id in self.text_features:
            text_emb = self.text_features[book_id]
            if isinstance(text_emb, np.ndarray):
                text_emb = torch.FloatTensor(text_emb)
            else:
                text_emb = torch.FloatTensor(text_emb)
        else:
            # 如果没有文本特征，用零向量
            text_emb = torch.zeros(self.text_dim)
        
        # ========== 标签 ==========
        borrow_label = torch.FloatTensor([float(row['label'])])
        renew_label = torch.FloatTensor([float(row.get('renew_count', 0))])
        
        return xi, xv, xc, text_emb, borrow_label, renew_label


def load_processed_data(data_dir='processed_data'):
    """加载预处理后的数据"""
    print("\n" + "=" * 60)
    print("加载数据")
    print("=" * 60)
    
    # 加载训练样本
    train_path = os.path.join(data_dir, 'train_samples.csv')
    print(f"加载训练样本: {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"  训练样本数: {len(train_df)}")
    
    # 加载编码器
    encoder_path = os.path.join(data_dir, 'encoders.pkl')
    print(f"加载编码器: {encoder_path}")
    with open(encoder_path, 'rb') as f:
        encoders = pickle.load(f)
    
    # 尝试加载文本特征（如果存在）
    text_features = None
    text_path = os.path.join(data_dir, 'text_features.pkl')
    if os.path.exists(text_path):
        print(f"加载文本特征: {text_path}")
        with open(text_path, 'rb') as f:
            text_features = pickle.load(f)
        print(f"  文本特征数: {len(text_features)}")
    else:
        print("⚠️  未找到文本特征，将使用零向量")
        print("   提示：运行 python preprocess_advanced.py 生成文本特征")
    
    return train_df, encoders, text_features


def train_model(
    train_df,
    encoders,
    text_features=None,
    embedding_size=32,
    hidden_dims=[768, 384, 192],
    dropout=[0.3, 0.3, 0.3],
    batch_size=512,
    learning_rate=0.002,
    weight_decay=1e-5,
    epochs=100,
    borrow_weight=1.0,
    renew_weight=0.5,
    use_cuda=True,
    save_path='best_multitask_model.pth'
):
    """
    训练多任务DeepFM模型
    """
    print("\n" + "=" * 60)
    print("准备数据集")
    print("=" * 60)
    
    # 划分训练集和验证集
    train_size = int(0.9 * len(train_df))
    train_samples = train_df.iloc[:train_size]
    val_samples = train_df.iloc[train_size:]
    
    print(f"训练集大小: {len(train_samples)}")
    print(f"验证集大小: {len(val_samples)}")
    
    # 创建数据集
    train_dataset = MultiTaskDataset(train_samples, encoders, text_features)
    val_dataset = MultiTaskDataset(val_samples, encoders, text_features)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # ========== 构建模型 ==========
    # 获取特征大小（需要是最大索引值+1，而不是键的数量）
    feature_sizes = []
    # 🔥 修复：添加 user_id 和 book_id
    cat_features = ['user_id', 'book_id', 'gender', 'dept', 'category1', 'category2', 'publisher', 'author']
    encoder_keys = {
        'user_id': 'user_encoder',
        'book_id': 'book_encoder',
        'gender': 'gender_encoder',
        'dept': 'dept_encoder',
        'category1': 'category1_encoder',
        'category2': 'category2_encoder',
        'publisher': 'publisher_encoder',
        'author': 'author_encoder'
    }
    
    print("\n特征大小检查：")
    for feat in cat_features:
        encoder_key = encoder_keys[feat]
        encoder = encoders[encoder_key]
        
        # 获取编码器中的最大索引值
        if len(encoder) > 0:
            max_idx = max(encoder.values())
            feature_size = max_idx + 1  # embedding需要的大小
        else:
            feature_size = 1
        
        print(f"  {feat}: 编码器大小={len(encoder)}, 最大索引={max_idx if len(encoder)>0 else 0}, embedding大小={feature_size}")
        feature_sizes.append(feature_size)
    
    # 文本embedding维度
    text_dim = train_dataset.text_dim
    
    model = MultiTaskDeepFM(
        feature_sizes=feature_sizes,
        embedding_size=embedding_size,
        hidden_dims=hidden_dims,
        dropout=dropout,
        num_continuous_features=20,  # 🔥 修复: 20个连续特征（移除renew_count后 + 4个时序特征）
        text_embedding_dim=text_dim,
        use_attention=True,
        use_residual=True,
        use_cuda=use_cuda,
        verbose=True
    )
    
    # ========== 优化器和调度器 ==========
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=10,
        min_lr=1e-6
    )
    
    # ========== 训练 ==========
    print("\n" + "=" * 60)
    print("开始训练多任务DeepFM")
    print("=" * 60)
    print(f"批次大小: {batch_size}")
    print(f"学习率: {learning_rate}")
    print(f"轮数: {epochs}")
    print(f"借阅任务权重: {borrow_weight}")
    print(f"续借任务权重: {renew_weight}")
    print()
    
    train_losses, val_losses = model.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        epochs=epochs,
        verbose=True,
        print_every=5,
        save_path=save_path,
        borrow_weight=borrow_weight,
        renew_weight=renew_weight,
        scheduler=scheduler,
        gradient_clip=1.0,
        patience=20
    )
    
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    
    return model, train_losses, val_losses


def main():
    """主函数"""
    # 🔥 初始化日志记录器
    os.makedirs('logs', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f'logs/training_multitask_{timestamp}.log'
    
    logger = TrainingLogger(log_file)
    sys.stdout = logger
    sys.stderr = logger
    
    print("\n" + "=" * 80)
    print(" " * 20 + "多任务DeepFM训练")
    print("=" * 80)
    print(f"📋 训练日志: {log_file}")
    print(f"🕐 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # 加载数据
    train_df, encoders, text_features = load_processed_data()
    
    # 训练模型
    model, train_losses, val_losses = train_model(
        train_df=train_df,
        encoders=encoders,
        text_features=text_features,
        embedding_size=32,
        hidden_dims=[768, 384, 192],
        dropout=[0.3, 0.3, 0.3],
        batch_size=512,
        learning_rate=0.002,
        weight_decay=1e-5,
        epochs=100,
        borrow_weight=1.0,
        renew_weight=0.5,
        use_cuda=torch.cuda.is_available(),
        save_path='best_multitask_model.pth'
    )
    
    # 保存最终模型
    print("\n保存最终模型...")
    encoder_keys_map = {
        'user_id': 'user_encoder',
        'book_id': 'book_encoder',
        'gender': 'gender_encoder',
        'dept': 'dept_encoder',
        'category1': 'category1_encoder',
        'category2': 'category2_encoder',
        'publisher': 'publisher_encoder',
        'author': 'author_encoder'
    }
    
    # 正确计算feature_sizes（最大索引+1）
    final_feature_sizes = []
    # 🔥 修复：添加 user_id 和 book_id
    for feat in ['user_id', 'book_id', 'gender', 'dept', 'category1', 'category2', 'publisher', 'author']:
        encoder = encoders[encoder_keys_map[feat]]
        if len(encoder) > 0:
            final_feature_sizes.append(max(encoder.values()) + 1)
        else:
            final_feature_sizes.append(1)
    
    # 获取text_embedding_dim
    text_embedding_dim = 128  # 默认值
    if text_features is not None and len(text_features) > 0:
        # 获取第一个book的text feature
        try:
            first_text_feat = next(iter(text_features.values()))
            if hasattr(first_text_feat, 'shape'):
                text_embedding_dim = first_text_feat.shape[0]
            elif isinstance(first_text_feat, (list, tuple)):
                text_embedding_dim = len(first_text_feat)
        except:
            text_embedding_dim = 128  # 如果出错，使用默认值
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'feature_sizes': final_feature_sizes,
        'embedding_size': 32,
        'hidden_dims': [768, 384, 192],
        'text_embedding_dim': text_embedding_dim
    }, 'final_multitask_model.pth')
    
    print("\n✓ 模型训练完成！")
    print(f"  最佳模型: best_multitask_model.pth")
    print(f"  最终模型: final_multitask_model.pth")
    
    print("\n下一步：运行 python predict_advanced.py 生成高级推荐")
    
    # 🔥 日志结束
    print(f"\n🕐 结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📋 完整日志已保存: {log_file}")
    print("=" * 80)
    
    # 关闭日志文件
    logger.close()


if __name__ == '__main__':
    main()

