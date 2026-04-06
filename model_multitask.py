# -*- coding: utf-8 -*-
"""
多任务DeepFM模型 - 联合预测借阅和续借
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MultiTaskDeepFM(nn.Module):
    """
    多任务DeepFM模型
    - 任务1: 预测是否借阅（二分类）
    - 任务2: 预测续借次数（回归）
    
    共享底层特征表示，顶层分别预测
    """
    
    def __init__(self, feature_sizes, embedding_size=32, hidden_dims=[768, 384, 192],
                 dropout=[0.3, 0.3, 0.3], num_continuous_features=20,  # 🔥 修复: 20个连续特征（移除renew_count后 + 4个时序特征）
                 text_embedding_dim=128, use_attention=True, use_residual=True,
                 use_cuda=True, verbose=True):
        """
        参数:
        - feature_sizes: 每个类别特征的大小（列表）
        - embedding_size: embedding维度
        - hidden_dims: DNN隐藏层维度
        - dropout: dropout比例
        - num_continuous_features: 连续特征数量
        - text_embedding_dim: 文本embedding维度
        - use_attention: 是否使用注意力机制
        - use_residual: 是否使用残差连接
        """
        super(MultiTaskDeepFM, self).__init__()
        
        self.feature_sizes = feature_sizes
        self.embedding_size = embedding_size
        self.num_fields = len(feature_sizes)
        self.num_continuous_features = num_continuous_features
        self.text_embedding_dim = text_embedding_dim
        self.use_attention = use_attention
        self.use_residual = use_residual
        self.use_cuda = use_cuda
        
        if verbose:
            print("\n" + "=" * 60)
            print("构建多任务DeepFM模型")
            print("=" * 60)
            print(f"特征域数量: {self.num_fields}")
            print(f"Embedding维度: {embedding_size}")
            print(f"DNN隐藏层: {hidden_dims}")
            print(f"连续特征数: {num_continuous_features}")
            print(f"文本Embedding维度: {text_embedding_dim}")
            print(f"使用注意力: {use_attention}")
            print(f"使用残差: {use_residual}")
        
        # ========== Embedding层 ==========
        self.embeddings = nn.ModuleList([
            nn.Embedding(feature_size, embedding_size)
            for feature_size in feature_sizes
        ])
        
        # ========== FM部分 ==========
        # 一阶权重
        self.fm_first_order_embeddings = nn.ModuleList([
            nn.Embedding(feature_size, 1)
            for feature_size in feature_sizes
        ])
        
        # 偏置项
        self.fm_bias = nn.Parameter(torch.zeros(1))
        
        # ========== 注意力机制（可选）==========
        if use_attention:
            self.attention = nn.Sequential(
                nn.Linear(embedding_size, embedding_size // 2),
                nn.ReLU(),
                nn.Linear(embedding_size // 2, 1),
                nn.Softmax(dim=1)
            )
        
        # ========== DNN部分（共享） ==========
        # 输入维度 = embedding总维度 + 连续特征 + 文本embedding
        input_dim = self.num_fields * embedding_size + num_continuous_features + text_embedding_dim
        
        dnn_layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            dnn_layers.append(nn.Linear(prev_dim, hidden_dim))
            dnn_layers.append(nn.BatchNorm1d(hidden_dim))
            dnn_layers.append(nn.ReLU())
            dnn_layers.append(nn.Dropout(dropout[i]))
            
            # 残差连接（维度匹配时）
            if use_residual and prev_dim == hidden_dim:
                # 会在forward中处理
                pass
            
            prev_dim = hidden_dim
        
        self.dnn = nn.Sequential(*dnn_layers)
        self.dnn_output_dim = prev_dim
        
        # ========== 任务特定头 ==========
        # 任务1: 借阅预测（二分类）
        self.borrow_head = nn.Sequential(
            nn.Linear(prev_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
        # 任务2: 续借预测（回归）
        self.renew_head = nn.Sequential(
            nn.Linear(prev_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
        # ========== 初始化 ==========
        self._init_weights()
        
        if use_cuda and torch.cuda.is_available():
            self.cuda()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.01)
    
    def forward(self, xi, xv, xc, text_emb):
        """
        前向传播
        
        参数:
        - xi: 类别特征索引 [batch_size, num_fields]
        - xv: 类别特征值（通常为1） [batch_size, num_fields]
        - xc: 连续特征 [batch_size, num_continuous_features]
        - text_emb: 文本embedding [batch_size, text_embedding_dim]
        
        返回:
        - borrow_output: 借阅预测 [batch_size, 1]
        - renew_output: 续借预测 [batch_size, 1]
        """
        # ========== FM一阶项 ==========
        fm_first_order = sum([
            emb(xi[:, i]).squeeze(1) * xv[:, i]  # squeeze(1)而不是squeeze(2)，因为输出是[batch, 1]
            for i, emb in enumerate(self.fm_first_order_embeddings)
        ])
        fm_first_order = fm_first_order.unsqueeze(1)  # [batch_size, 1]
        
        # ========== FM二阶项（特征交互）==========
        # 获取所有embedding
        embeddings = [
            emb(xi[:, i]) * xv[:, i].unsqueeze(1)  # unsqueeze(1)而不是unsqueeze(2)
            for i, emb in enumerate(self.embeddings)
        ]
        embeddings = torch.stack(embeddings, dim=1)  # [batch_size, num_fields, embedding_size]
        
        # 注意力机制（可选）
        if self.use_attention:
            attention_scores = self.attention(embeddings)  # [batch_size, num_fields, 1]
            embeddings = embeddings * attention_scores
        
        # FM二阶交互: 0.5 * (sum^2 - sum_of_square)
        sum_of_embeddings = embeddings.sum(dim=1)  # [batch_size, embedding_size]
        sum_of_square = (embeddings ** 2).sum(dim=1)  # [batch_size, embedding_size]
        
        fm_second_order = 0.5 * (sum_of_embeddings ** 2 - sum_of_square)
        fm_second_order = fm_second_order.sum(dim=1, keepdim=True)  # [batch_size, 1]
        
        # ========== DNN部分 ==========
        # 拼接所有特征
        dnn_input = torch.cat([
            embeddings.view(embeddings.size(0), -1),  # flatten embeddings
            xc,  # 连续特征
            text_emb  # 文本embedding
        ], dim=1)
        
        dnn_output = self.dnn(dnn_input)  # [batch_size, dnn_output_dim]
        
        # ========== 任务特定预测 ==========
        # 任务1: 借阅预测
        borrow_output = self.borrow_head(dnn_output)  # [batch_size, 1]
        borrow_output = borrow_output + fm_first_order + fm_second_order + self.fm_bias
        
        # 任务2: 续借预测（非负）
        renew_output = self.renew_head(dnn_output)  # [batch_size, 1]
        renew_output = F.relu(renew_output)  # 续借次数非负
        
        return borrow_output, renew_output
    
    def fit(self, train_loader, val_loader, optimizer, epochs=100, 
            verbose=True, print_every=50, save_path='best_multitask_model.pth',
            borrow_weight=1.0, renew_weight=0.5, scheduler=None,
            gradient_clip=1.0, patience=15):
        """
        训练模型（多任务学习）
        
        🔥 优化：续借任务只在正样本（label=1）上计算损失
        
        参数:
        - train_loader: 训练数据加载器
        - val_loader: 验证数据加载器
        - optimizer: 优化器
        - epochs: 训练轮数
        - borrow_weight: 借阅任务权重
        - renew_weight: 续借任务权重
        - scheduler: 学习率调度器
        - gradient_clip: 梯度裁剪阈值
        - patience: 早停耐心值
        """
        # 损失函数
        borrow_criterion = nn.BCEWithLogitsLoss()  # 借阅预测（二分类）
        renew_criterion = nn.MSELoss()  # 续借预测（回归）
        
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # ========== 训练阶段 ==========
            self.train()
            train_loss = 0.0
            train_borrow_loss = 0.0
            train_renew_loss = 0.0
            
            for batch_idx, (xi, xv, xc, text_emb, borrow_label, renew_label) in enumerate(train_loader):
                if self.use_cuda:
                    xi, xv, xc = xi.cuda(), xv.cuda(), xc.cuda()
                    text_emb = text_emb.cuda()
                    borrow_label, renew_label = borrow_label.cuda(), renew_label.cuda()
                
                # 前向传播
                borrow_pred, renew_pred = self(xi, xv, xc, text_emb)
                
                # 计算借阅损失
                loss_borrow = borrow_criterion(borrow_pred, borrow_label)
                
                # 🔥 优化：续借损失只在正样本上计算
                positive_mask = (borrow_label.squeeze() > 0.5).float()  # label=1 的样本
                if positive_mask.sum() > 0:
                    # 只计算正样本的续借损失
                    renew_pred_masked = renew_pred[positive_mask > 0.5]
                    renew_label_masked = renew_label[positive_mask > 0.5]
                    loss_renew = renew_criterion(renew_pred_masked, renew_label_masked)
                else:
                    # 如果这个batch没有正样本，续借损失为0
                    loss_renew = torch.tensor(0.0, device=borrow_pred.device)
                
                # 多任务总损失
                loss = borrow_weight * loss_borrow + renew_weight * loss_renew
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪
                if gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.parameters(), gradient_clip)
                
                optimizer.step()
                
                train_loss += loss.item()
                train_borrow_loss += loss_borrow.item()
                train_renew_loss += loss_renew.item()
            
            train_loss /= len(train_loader)
            train_borrow_loss /= len(train_loader)
            train_renew_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # ========== 验证阶段 ==========
            self.eval()
            val_loss = 0.0
            val_borrow_loss = 0.0
            val_renew_loss = 0.0
            
            with torch.no_grad():
                for xi, xv, xc, text_emb, borrow_label, renew_label in val_loader:
                    if self.use_cuda:
                        xi, xv, xc = xi.cuda(), xv.cuda(), xc.cuda()
                        text_emb = text_emb.cuda()
                        borrow_label, renew_label = borrow_label.cuda(), renew_label.cuda()
                    
                    borrow_pred, renew_pred = self(xi, xv, xc, text_emb)
                    
                    loss_borrow = borrow_criterion(borrow_pred, borrow_label)
                    
                    # 🔥 优化：验证集同样只在正样本上计算续借损失
                    positive_mask = (borrow_label.squeeze() > 0.5).float()
                    if positive_mask.sum() > 0:
                        renew_pred_masked = renew_pred[positive_mask > 0.5]
                        renew_label_masked = renew_label[positive_mask > 0.5]
                        loss_renew = renew_criterion(renew_pred_masked, renew_label_masked)
                    else:
                        loss_renew = torch.tensor(0.0, device=borrow_pred.device)
                    
                    loss = borrow_weight * loss_borrow + renew_weight * loss_renew
                    
                    val_loss += loss.item()
                    val_borrow_loss += loss_borrow.item()
                    val_renew_loss += loss_renew.item()
            
            val_loss /= len(val_loader)
            val_borrow_loss /= len(val_loader)
            val_renew_loss /= len(val_loader)
            val_losses.append(val_loss)
            
            # ========== 学习率调度 ==========
            if scheduler is not None:
                scheduler.step(val_loss)
            
            # ========== 打印进度 ==========
            if verbose and (epoch + 1) % print_every == 0:
                print(f"Epoch {epoch+1}/{epochs}")
                print(f"  Train - Total: {train_loss:.4f}, Borrow: {train_borrow_loss:.4f}, Renew: {train_renew_loss:.4f}")
                print(f"  Val   - Total: {val_loss:.4f}, Borrow: {val_borrow_loss:.4f}, Renew: {val_renew_loss:.4f}")
                if scheduler:
                    print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            # ========== 保存最佳模型 ==========
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({
                    'model_state_dict': self.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'val_loss': val_loss
                }, save_path)
                if verbose:
                    print(f"  ✓ 保存最佳模型 (val_loss: {val_loss:.4f})")
            else:
                patience_counter += 1
            
            # ========== 早停 ==========
            if patience_counter >= patience:
                print(f"\n早停触发！已连续 {patience} 轮验证损失未改善")
                break
        
        print(f"\n训练完成！最佳验证损失: {best_val_loss:.4f}")
        
        return train_losses, val_losses

