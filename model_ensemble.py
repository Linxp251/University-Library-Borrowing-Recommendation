# -*- coding: utf-8 -*-
"""
模型融合框架
支持Stacking、加权平均、投票等融合策略
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import pickle


class EnsemblePredictor:
    """模型融合预测器"""
    
    def __init__(self, models, strategy='weighted_average', weights=None, meta_learner=None):
        """
        Args:
            models: List of trained models
            strategy: 'weighted_average', 'voting', 'stacking', 'rank_average'
            weights: List of weights for each model (for weighted_average)
            meta_learner: Meta-learner for stacking (sklearn model)
        """
        self.models = models
        self.strategy = strategy
        self.weights = weights
        self.meta_learner = meta_learner
        
        if strategy == 'weighted_average' and weights is None:
            # 均匀权重
            self.weights = [1.0 / len(models)] * len(models)
    
    def predict(self, X, return_proba=True):
        """
        融合预测
        
        Args:
            X: Input features (can be dict or tensor)
            return_proba: Whether to return probabilities
        
        Returns:
            Predictions from ensemble
        """
        # 收集所有模型的预测
        predictions = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                if isinstance(X, dict):
                    # 如果X是字典（包含xi, xv, xc等）
                    pred = model(**X)
                else:
                    pred = model(X)
                
                if return_proba:
                    pred = torch.sigmoid(pred)
                
                predictions.append(pred.cpu().numpy())
        
        predictions = np.array(predictions)  # [num_models, batch_size, 1]
        
        if self.strategy == 'weighted_average':
            # 加权平均
            weights = np.array(self.weights).reshape(-1, 1, 1)
            final_pred = (predictions * weights).sum(axis=0)
        
        elif self.strategy == 'voting':
            # 投票（硬投票）
            binary_preds = (predictions > 0.5).astype(int)
            final_pred = (binary_preds.sum(axis=0) > len(self.models) / 2).astype(float)
        
        elif self.strategy == 'rank_average':
            # 排名平均（对预测值排名后平均）
            ranks = np.argsort(np.argsort(predictions, axis=1), axis=1)
            final_pred = ranks.mean(axis=0) / predictions.shape[1]
        
        elif self.strategy == 'stacking':
            # Stacking（需要提前训练meta_learner）
            if self.meta_learner is None:
                raise ValueError("Meta-learner is required for stacking")
            
            # 将所有模型预测作为特征
            stacked_features = predictions.reshape(len(self.models), -1).T
            final_pred = self.meta_learner.predict_proba(stacked_features)[:, 1].reshape(-1, 1)
        
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        return final_pred
    
    def train_meta_learner(self, val_loader, val_labels):
        """
        训练stacking的元学习器
        
        Args:
            val_loader: Validation data loader
            val_labels: Validation labels
        """
        print("Training meta-learner...")
        
        # 收集所有模型在验证集上的预测
        all_predictions = []
        
        for model in self.models:
            model.eval()
            predictions = []
            
            with torch.no_grad():
                for batch in val_loader:
                    if isinstance(batch, dict):
                        pred = model(**batch)
                    else:
                        xi, xv, xc, _ = batch
                        pred = model(xi, xv, xc)
                    
                    pred = torch.sigmoid(pred)
                    predictions.append(pred.cpu().numpy())
            
            all_predictions.append(np.concatenate(predictions, axis=0))
        
        # 构造元特征
        meta_features = np.hstack(all_predictions)  # [n_samples, n_models]
        
        # 训练元学习器
        if self.meta_learner is None:
            self.meta_learner = LogisticRegression(max_iter=1000)
        
        self.meta_learner.fit(meta_features, val_labels)
        
        print("Meta-learner training completed")
    
    def save(self, path):
        """保存融合模型"""
        state = {
            'strategy': self.strategy,
            'weights': self.weights,
            'meta_learner': self.meta_learner,
            'num_models': len(self.models)
        }
        
        # 保存各个模型
        for i, model in enumerate(self.models):
            state[f'model_{i}_state'] = model.state_dict()
        
        torch.save(state, path)
        print(f"Ensemble saved to {path}")
    
    @classmethod
    def load(cls, path, model_classes, model_configs):
        """
        加载融合模型
        
        Args:
            path: Path to saved ensemble
            model_classes: List of model classes
            model_configs: List of model configs
        """
        state = torch.load(path)
        
        # 重建各个模型
        models = []
        for i, (model_class, config) in enumerate(zip(model_classes, model_configs)):
            model = model_class(**config)
            model.load_state_dict(state[f'model_{i}_state'])
            models.append(model)
        
        return cls(
            models=models,
            strategy=state['strategy'],
            weights=state['weights'],
            meta_learner=state['meta_learner']
        )


class SnapshotEnsemble:
    """
    快照集成（Snapshot Ensemble）
    在单次训练中保存多个模型快照进行融合
    """
    
    def __init__(self, model, num_snapshots=5):
        self.base_model = model
        self.num_snapshots = num_snapshots
        self.snapshots = []
    
    def take_snapshot(self):
        """保存当前模型的快照"""
        import copy
        snapshot = copy.deepcopy(self.base_model.state_dict())
        self.snapshots.append(snapshot)
        print(f"Snapshot {len(self.snapshots)}/{self.num_snapshots} taken")
    
    def get_ensemble(self):
        """获取快照集成预测器"""
        import copy
        models = []
        
        for snapshot in self.snapshots:
            model = copy.deepcopy(self.base_model)
            model.load_state_dict(snapshot)
            models.append(model)
        
        return EnsemblePredictor(models, strategy='weighted_average')


class AdaptiveWeightedEnsemble:
    """
    自适应加权融合
    根据验证集动态调整权重
    """
    
    def __init__(self, models, val_loader, val_labels, metric='auc'):
        self.models = models
        self.metric = metric
        
        # 在验证集上评估各模型性能
        self.weights = self._compute_adaptive_weights(val_loader, val_labels)
    
    def _compute_adaptive_weights(self, val_loader, val_labels):
        """基于验证集性能计算权重"""
        from sklearn.metrics import roc_auc_score, f1_score
        
        print("Computing adaptive weights...")
        scores = []
        
        for model in self.models:
            model.eval()
            predictions = []
            
            with torch.no_grad():
                for batch in val_loader:
                    xi, xv, xc, _ = batch
                    pred = model(xi, xv, xc)
                    pred = torch.sigmoid(pred)
                    predictions.append(pred.cpu().numpy())
            
            predictions = np.concatenate(predictions, axis=0).flatten()
            
            # 计算性能
            if self.metric == 'auc':
                score = roc_auc_score(val_labels, predictions)
            elif self.metric == 'f1':
                binary_pred = (predictions > 0.5).astype(int)
                score = f1_score(val_labels, binary_pred)
            else:
                raise ValueError(f"Unknown metric: {self.metric}")
            
            scores.append(score)
            print(f"  Model {len(scores)}: {self.metric}={score:.4f}")
        
        # Softmax归一化
        scores = np.array(scores)
        weights = np.exp(scores * 10) / np.exp(scores * 10).sum()  # 温度参数=10
        
        print(f"Adaptive weights: {weights}")
        return weights.tolist()
    
    def predict(self, X):
        """使用自适应权重预测"""
        ensemble = EnsemblePredictor(
            self.models,
            strategy='weighted_average',
            weights=self.weights
        )
        return ensemble.predict(X)


def train_diverse_ensemble(base_model_class, train_loader, val_loader, 
                           num_models=3, config_variations=None, device='cuda'):
    """
    训练多样化的模型集成
    
    Args:
        base_model_class: 基础模型类
        train_loader: 训练数据
        val_loader: 验证数据
        num_models: 模型数量
        config_variations: 配置变体列表
    
    Returns:
        List of trained models
    """
    if config_variations is None:
        # 默认配置变体
        config_variations = [
            {'embedding_size': 64, 'hidden_dims': [1024, 512, 256], 'dropout': [0.4, 0.3, 0.2]},
            {'embedding_size': 32, 'hidden_dims': [512, 256, 128], 'dropout': [0.3, 0.3, 0.3]},
            {'embedding_size': 48, 'hidden_dims': [768, 384, 192], 'dropout': [0.35, 0.3, 0.25]}
        ]
    
    models = []
    
    for i, config in enumerate(config_variations[:num_models]):
        print(f"\n{'='*60}")
        print(f"Training ensemble model {i+1}/{num_models}")
        print(f"Config: {config}")
        print(f"{'='*60}\n")
        
        # 创建模型
        model = base_model_class(**config)
        model.to(device)
        
        # 训练模型（这里需要实现训练逻辑）
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        
        # 简单训练循环（实际应用中需要完整的训练逻辑）
        for epoch in range(20):  # 少量epoch以加快速度
            model.train()
            for batch in train_loader:
                xi, xv, xc, labels = batch
                xi, xv, xc = xi.to(device), xv.to(device), xc.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                output = model(xi, xv, xc)
                loss = nn.BCEWithLogitsLoss()(output, labels.unsqueeze(1).float())
                loss.backward()
                optimizer.step()
        
        models.append(model)
    
    return models
