# -*- coding: utf-8 -*-
"""
图神经网络推荐模块
包含LightGCN、BipartiteGNN等
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict


class LightGCN(nn.Module):
    """
    LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation
    
    轻量级图卷积网络，专为推荐设计
    """
    
    def __init__(self, num_users, num_items, embedding_size=64, num_layers=3, 
                 dropout=0.1):
        super(LightGCN, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_size = embedding_size
        self.num_layers = num_layers
        
        # 用户和物品的embedding
        self.user_embedding = nn.Embedding(num_users, embedding_size)
        self.item_embedding = nn.Embedding(num_items, embedding_size)
        
        self.dropout = dropout
        
        # 初始化
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
    
    def forward(self, edge_index, edge_weight=None):
        """
        前向传播
        
        Args:
            edge_index: [2, num_edges] 边索引
            edge_weight: [num_edges] 边权重（可选）
        
        Returns:
            user_embeddings, item_embeddings
        """
        # 初始embedding
        all_embeddings = torch.cat([
            self.user_embedding.weight,
            self.item_embedding.weight
        ])  # [num_users + num_items, embedding_size]
        
        embeddings_list = [all_embeddings]
        
        # 多层图卷积
        for layer in range(self.num_layers):
            all_embeddings = self._graph_convolution(
                all_embeddings, edge_index, edge_weight
            )
            
            # Dropout
            if self.training and self.dropout > 0:
                all_embeddings = F.dropout(all_embeddings, p=self.dropout)
            
            embeddings_list.append(all_embeddings)
        
        # 层聚合（mean pooling）
        final_embeddings = torch.mean(torch.stack(embeddings_list), dim=0)
        
        # 分离用户和物品embedding
        user_embeddings = final_embeddings[:self.num_users]
        item_embeddings = final_embeddings[self.num_users:]
        
        return user_embeddings, item_embeddings
    
    def _graph_convolution(self, embeddings, edge_index, edge_weight=None):
        """
        图卷积操作
        """
        # 归一化邻接矩阵的对称归一化：D^(-1/2) A D^(-1/2)
        row, col = edge_index
        deg = torch.zeros(embeddings.size(0), device=embeddings.device)
        deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float))
        deg.scatter_add_(0, col, torch.ones_like(col, dtype=torch.float))
        
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.size(1), device=embeddings.device)
        
        # 归一化
        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        
        # 消息传播
        out = torch.zeros_like(embeddings)
        out.index_add_(0, col, embeddings[row] * norm.unsqueeze(1))
        
        return out
    
    def predict(self, user_ids, item_ids):
        """
        预测用户-物品交互
        
        Args:
            user_ids: [batch_size] 用户ID
            item_ids: [batch_size] 物品ID
        
        Returns:
            scores: [batch_size] 预测得分
        """
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        
        # 内积
        scores = (user_emb * item_emb).sum(dim=1)
        
        return scores
    
    def bpr_loss(self, user_ids, pos_item_ids, neg_item_ids, lambda_reg=1e-4):
        """
        BPR损失（Bayesian Personalized Ranking）
        
        Args:
            user_ids: [batch_size] 用户ID
            pos_item_ids: [batch_size] 正样本物品ID
            neg_item_ids: [batch_size] 负样本物品ID
            lambda_reg: 正则化系数
        """
        # 正样本得分
        pos_scores = self.predict(user_ids, pos_item_ids)
        
        # 负样本得分
        neg_scores = self.predict(user_ids, neg_item_ids)
        
        # BPR loss
        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()
        
        # L2正则化
        user_emb = self.user_embedding(user_ids)
        pos_item_emb = self.item_embedding(pos_item_ids)
        neg_item_emb = self.item_embedding(neg_item_ids)
        
        reg_loss = lambda_reg * (
            user_emb.norm(2).pow(2) +
            pos_item_emb.norm(2).pow(2) +
            neg_item_emb.norm(2).pow(2)
        ) / user_ids.size(0)
        
        return loss + reg_loss


class BipartiteGNN(nn.Module):
    """
    二部图GNN（用户-图书二部图）
    """
    
    def __init__(self, num_users, num_items, embedding_size=64, num_layers=2):
        super(BipartiteGNN, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        
        # 初始embedding
        self.user_embedding = nn.Embedding(num_users, embedding_size)
        self.item_embedding = nn.Embedding(num_items, embedding_size)
        
        # 用户侧GNN层
        self.user_convs = nn.ModuleList([
            nn.Linear(embedding_size, embedding_size)
            for _ in range(num_layers)
        ])
        
        # 物品侧GNN层
        self.item_convs = nn.ModuleList([
            nn.Linear(embedding_size, embedding_size)
            for _ in range(num_layers)
        ])
        
        # 激活和归一化
        self.activation = nn.ReLU()
        self.norms = nn.ModuleList([
            nn.LayerNorm(embedding_size) for _ in range(num_layers)
        ])
    
    def forward(self, user_item_edge_index, item_user_edge_index):
        """
        Args:
            user_item_edge_index: [2, num_edges] 用户->物品的边
            item_user_edge_index: [2, num_edges] 物品->用户的边
        """
        user_emb = self.user_embedding.weight
        item_emb = self.item_embedding.weight
        
        for layer in range(len(self.user_convs)):
            # 用户聚合物品信息
            user_emb_new = self._aggregate(
                user_emb, item_emb, user_item_edge_index, 
                self.user_convs[layer]
            )
            
            # 物品聚合用户信息
            item_emb_new = self._aggregate(
                item_emb, user_emb, item_user_edge_index,
                self.item_convs[layer]
            )
            
            # 激活和归一化
            user_emb = self.activation(self.norms[layer](user_emb_new))
            item_emb = self.activation(self.norms[layer](item_emb_new))
        
        return user_emb, item_emb
    
    def _aggregate(self, src_emb, tgt_emb, edge_index, conv_layer):
        """
        从目标节点聚合到源节点
        """
        src_idx, tgt_idx = edge_index
        
        # 邻居特征
        neighbor_features = tgt_emb[tgt_idx]
        
        # 聚合（平均）
        aggregated = torch.zeros_like(src_emb)
        aggregated.index_add_(0, src_idx, neighbor_features)
        
        # 度归一化
        degree = torch.zeros(src_emb.size(0), device=src_emb.device)
        degree.scatter_add_(0, src_idx, torch.ones_like(src_idx, dtype=torch.float))
        degree = degree.clamp(min=1).unsqueeze(1)
        
        aggregated = aggregated / degree
        
        # 线性变换
        output = conv_layer(aggregated + src_emb)  # 残差连接
        
        return output


def build_interaction_graph(inter_df, user_encoder, book_encoder):
    """
    从交互数据构建用户-图书二部图
    
    Returns:
        edge_index: [2, num_edges] 边索引（用户节点ID, 图书节点ID）
        edge_weight: [num_edges] 边权重（交互强度）
    """
    print("构建交互图...")
    
    edges = []
    weights = []
    
    for _, row in inter_df.iterrows():
        user_id = user_encoder.get(row['user_id'], -1)
        book_id = book_encoder.get(row['book_id'], -1)
        
        if user_id == -1 or book_id == -1:
            continue
        
        # 边：用户->图书
        edges.append([user_id, book_id])
        
        # 权重：续借次数+1（表示交互强度）
        weight = row.get('续借次数', 0) + 1
        weights.append(weight)
    
    edge_index = torch.LongTensor(edges).t()  # [2, num_edges]
    edge_weight = torch.FloatTensor(weights)
    
    print(f"  节点数: {len(user_encoder)} users + {len(book_encoder)} books")
    print(f"  边数: {edge_index.size(1)}")
    
    return edge_index, edge_weight


def add_similarity_edges(edge_index, edge_weight, book_similarity, 
                         num_users, similarity_threshold=0.3, max_neighbors=10):
    """
    添加图书相似度边
    
    Args:
        edge_index: 现有边
        edge_weight: 现有边权重
        book_similarity: dict {book_id: {similar_book_id: similarity}}
        num_users: 用户数量
        similarity_threshold: 相似度阈值
        max_neighbors: 每本书最多保留多少相似书
    """
    print("添加相似度边...")
    
    new_edges = []
    new_weights = []
    
    for book_id, similar_books in book_similarity.items():
        # 过滤和排序
        filtered = [(b, s) for b, s in similar_books.items() if s >= similarity_threshold]
        filtered.sort(key=lambda x: x[1], reverse=True)
        
        for similar_id, similarity in filtered[:max_neighbors]:
            # 物品-物品边（索引需要偏移num_users）
            new_edges.append([num_users + book_id, num_users + similar_id])
            new_weights.append(similarity)
    
    if len(new_edges) > 0:
        new_edge_index = torch.LongTensor(new_edges).t()
        new_edge_weight = torch.FloatTensor(new_weights)
        
        # 合并
        edge_index = torch.cat([edge_index, new_edge_index], dim=1)
        edge_weight = torch.cat([edge_weight, new_edge_weight], dim=0)
    
    print(f"  总边数: {edge_index.size(1)}")
    
    return edge_index, edge_weight


class GNNTrainer:
    """GNN模型训练器"""
    
    def __init__(self, model, optimizer, device='cuda'):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.model.to(device)
    
    def train_epoch(self, edge_index, pos_samples, neg_samples):
        """
        训练一个epoch
        
        Args:
            edge_index: [2, num_edges] 图边
            pos_samples: [(user_id, item_id), ...] 正样本
            neg_samples: [(user_id, item_id), ...] 负样本
        """
        self.model.train()
        
        edge_index = edge_index.to(self.device)
        
        # 前向传播（图卷积）
        user_emb, item_emb = self.model(edge_index)
        
        # 计算BPR损失
        total_loss = 0
        batch_size = 1024
        
        for i in range(0, len(pos_samples), batch_size):
            batch_pos = pos_samples[i:i+batch_size]
            batch_neg = neg_samples[i:i+batch_size]
            
            user_ids = torch.LongTensor([u for u, _ in batch_pos]).to(self.device)
            pos_item_ids = torch.LongTensor([i for _, i in batch_pos]).to(self.device)
            neg_item_ids = torch.LongTensor([i for _, i in batch_neg]).to(self.device)
            
            # BPR loss
            loss = self.model.bpr_loss(user_ids, pos_item_ids, neg_item_ids)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / (len(pos_samples) / batch_size)
    
    @torch.no_grad()
    def evaluate(self, edge_index, test_samples, k=20):
        """
        评估模型
        
        Returns:
            recall@k, ndcg@k
        """
        self.model.eval()
        
        edge_index = edge_index.to(self.device)
        user_emb, item_emb = self.model(edge_index)
        
        # 计算所有用户-物品得分
        all_scores = torch.matmul(user_emb, item_emb.t())  # [num_users, num_items]
        
        recalls = []
        ndcgs = []
        
        for user_id, ground_truth_items in test_samples.items():
            scores = all_scores[user_id].cpu().numpy()
            
            # Top-k推荐
            top_k_items = np.argsort(scores)[-k:][::-1]
            
            # Recall@k
            hits = len(set(top_k_items) & set(ground_truth_items))
            recall = hits / len(ground_truth_items)
            recalls.append(recall)
            
            # NDCG@k
            dcg = sum([1 / np.log2(i + 2) for i, item in enumerate(top_k_items) if item in ground_truth_items])
            idcg = sum([1 / np.log2(i + 2) for i in range(min(len(ground_truth_items), k))])
            ndcg = dcg / idcg if idcg > 0 else 0
            ndcgs.append(ndcg)
        
        return np.mean(recalls), np.mean(ndcgs)
