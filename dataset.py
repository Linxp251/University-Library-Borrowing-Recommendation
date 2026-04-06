# -*- coding: utf-8 -*-
"""
高校图书馆借阅预测推荐系统 - 数据集类
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np


class LibraryDataset(Dataset):
    """图书馆借阅数据集"""
    
    def __init__(self, data_df, categorical_features, continuous_features):
        """
        初始化数据集
        
        参数:
        - data_df: DataFrame，包含所有特征和标签
        - categorical_features: 类别特征列名列表
        - continuous_features: 连续特征列名列表
        """
        self.data = data_df
        self.categorical_features = categorical_features
        self.continuous_features = continuous_features
        
        # 提取特征和标签
        self.Xi = self.data[categorical_features].values.astype(np.int32)
        self.Xc = self.data[continuous_features].values.astype(np.float32)
        
        # 类别特征的值（用于加权，通常为1）
        self.Xv = np.ones_like(self.Xi, dtype=np.float32)
        
        # 标签（如果存在）
        if 'label' in self.data.columns:
            self.y = self.data['label'].values.astype(np.float32)
            self.has_label = True
        else:
            self.y = None
            self.has_label = False
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        xi = torch.from_numpy(self.Xi[idx]).long()
        xv = torch.from_numpy(self.Xv[idx]).float()
        xc = torch.from_numpy(self.Xc[idx]).float()
        
        if self.has_label:
            y = torch.tensor(self.y[idx], dtype=torch.float)
            return xi, xv, xc, y
        else:
            return xi, xv, xc


class PredictionDataset(Dataset):
    """预测数据集（用于生成推荐）"""
    
    def __init__(self, user_ids, book_ids, features_df):
        """
        初始化预测数据集
        
        参数:
        - user_ids: 用户ID列表
        - book_ids: 图书ID列表
        - features_df: 特征DataFrame
        """
        self.user_ids = user_ids
        self.book_ids = book_ids
        self.features_df = features_df
    
    def __len__(self):
        return len(self.features_df)
    
    def __getitem__(self, idx):
        row = self.features_df.iloc[idx]
        
        # 提取类别特征
        categorical_cols = [
            'user_id_enc', 'book_id_enc', 'gender_enc', 'dept_enc',
            'category1_enc', 'category2_enc', 'publisher_enc', 'author_enc'
        ]
        xi = torch.tensor(row[categorical_cols].values, dtype=torch.long)
        xv = torch.ones_like(xi, dtype=torch.float)
        
        # 提取连续特征（14个）
        continuous_cols = [
            'renew_count', 'user_total_borrows', 'user_total_renews',
            'book_popularity', 'user_book_renews', 'user_cat1_pref',
            'user_cat2_pref', 'user_author_match', 'user_publisher_match',
            'user_borrow_freq', 'user_diversity', 'user_interval_std',
            'book_trend', 'book_renew_rate'
        ]
        xc = torch.tensor(row[continuous_cols].values, dtype=torch.float)
        
        return xi, xv, xc


def split_train_val(data_df, val_ratio=0.2, seed=42):
    """
    划分训练集和验证集（加入数据增强）
    
    参数:
    - data_df: 数据DataFrame
    - val_ratio: 验证集比例
    - seed: 随机种子
    
    返回:
    - train_df, val_df
    """
    np.random.seed(seed)
    
    # 打乱数据
    data_shuffled = data_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    # 划分
    n_val = int(len(data_shuffled) * val_ratio)
    val_df = data_shuffled[:n_val]
    train_df = data_shuffled[n_val:]
    
    # 🔥 修复：禁用数据增强（原实现有问题）
    # 问题：
    # 1. 只增强正样本，不增强负样本（不平衡）
    # 2. 5%噪声比例不合理
    # 3. 增强后未重新归一化
    # 
    # 数据增强应该在预处理阶段，而非训练阶段
    # 如需启用，建议使用更合理的策略（如 mixup）
    
    # 原代码保留（已禁用）：
    # train_positive = train_df[train_df['label'] == 1].copy()
    # n_augment = int(len(train_positive) * 0.2)
    # if n_augment > 0:
    #     augmented = train_positive.sample(n=n_augment, random_state=seed).copy()
    #     for col in continuous_cols:
    #         noise = np.random.normal(0, 0.05, len(augmented))
    #         augmented[col] = augmented[col] * (1 + noise)
    #     train_df = pd.concat([train_df, augmented], ignore_index=True)
    #     train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    return train_df, val_df


def normalize_continuous_features(train_df, val_df, continuous_features):
    """
    归一化连续特征
    
    参数:
    - train_df: 训练集DataFrame
    - val_df: 验证集DataFrame
    - continuous_features: 连续特征列名列表
    
    返回:
    - 归一化后的 train_df, val_df, 归一化参数字典
    """
    train_df = train_df.copy()
    val_df = val_df.copy()
    
    norm_params = {}
    
    for feat in continuous_features:
        # 计算训练集的均值和标准差
        mean = train_df[feat].mean()
        std = train_df[feat].std()
        
        if std == 0:
            std = 1.0  # 避免除零
        
        # 归一化
        train_df[feat] = (train_df[feat] - mean) / std
        val_df[feat] = (val_df[feat] - mean) / std
        
        norm_params[feat] = {'mean': mean, 'std': std}
    
    return train_df, val_df, norm_params

