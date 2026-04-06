# -*- coding: utf-8 -*-
"""
高校图书馆借阅预测推荐系统 - DeepFM 模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


class FocalLoss(nn.Module):
    """Focal Loss: 关注难分类样本"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        # pred: (batch_size,)  未经sigmoid的logits
        # target: (batch_size,)  标签 0 or 1
        
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce_loss)  # pt是预测概率
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        return focal_loss.mean()


class DeepFM(nn.Module):
    """
    DeepFM 模型实现
    
    DeepFM 结合了 FM（因子分解机）和 DNN（深度神经网络）：
    - FM 部分：捕捉低阶特征交互（一阶和二阶）
    - DNN 部分：捕捉高阶非线性特征交互
    
    最终输出 = FM输出 + DNN输出
    """
    
    def __init__(self, feature_sizes, embedding_size=16, 
                 hidden_dims=[512, 256, 128], dropout=[0.3, 0.3, 0.3],
                 num_continuous_features=14,  # 增加到14个
                 use_attention=True,  # 添加注意力机制
                 use_residual=True,  # 使用残差连接
                 use_cuda=True, verbose=False):
        """
        初始化 DeepFM 模型
        
        参数:
        - feature_sizes: 列表，每个类别特征的取值数量
        - embedding_size: 嵌入维度
        - hidden_dims: DNN 隐藏层维度列表
        - dropout: 每层的 dropout 比例
        - num_continuous_features: 连续特征数量
        - use_cuda: 是否使用 GPU
        - verbose: 是否打印详细信息
        """
        super(DeepFM, self).__init__()
        
        self.field_size = len(feature_sizes)
        self.feature_sizes = feature_sizes
        self.embedding_size = embedding_size
        self.hidden_dims = hidden_dims
        self.num_continuous_features = num_continuous_features
        self.use_attention = use_attention
        self.use_residual = use_residual
        self.dtype = torch.long
        
        # 偏置项
        self.bias = nn.Parameter(torch.randn(1))
        
        # 设备
        if use_cuda and torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        
        if verbose:
            print(f"使用设备: {self.device}")
            print(f"特征域数量: {self.field_size}")
            print(f"嵌入维度: {self.embedding_size}")
        
        # ===== FM 部分 =====
        # 一阶特征的嵌入（线性部分）
        self.fm_first_order_embeddings = nn.ModuleList([
            nn.Embedding(feature_size, 1) 
            for feature_size in self.feature_sizes
        ])
        
        # 二阶特征的嵌入（交互部分）
        self.fm_second_order_embeddings = nn.ModuleList([
            nn.Embedding(feature_size, self.embedding_size) 
            for feature_size in self.feature_sizes
        ])
        
        # 连续特征的线性变换（一阶）
        self.continuous_linear = nn.Linear(num_continuous_features, 1)
        
        # 连续特征的嵌入变换（二阶）
        self.continuous_embedding = nn.Linear(
            num_continuous_features, 
            self.embedding_size
        )
        
        # ===== DNN 部分（带残差连接）=====
        # 输入维度 = 类别特征嵌入 + 连续特征嵌入
        input_dim = self.field_size * self.embedding_size + self.embedding_size
        
        all_dims = [input_dim] + self.hidden_dims
        
        # 构建多层感知机
        self.deep_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        # 残差连接的投影层（用于维度匹配）
        if self.use_residual:
            self.residual_projections = nn.ModuleList()
        
        for i in range(len(self.hidden_dims)):
            self.deep_layers.append(
                nn.Linear(all_dims[i], all_dims[i + 1])
            )
            self.batch_norms.append(
                nn.BatchNorm1d(all_dims[i + 1])
            )
            self.dropouts.append(
                nn.Dropout(dropout[i])
            )
            
            # 为残差连接添加投影层（如果维度不匹配）
            if self.use_residual and all_dims[i] != all_dims[i + 1]:
                self.residual_projections.append(
                    nn.Linear(all_dims[i], all_dims[i + 1])
                )
            else:
                self.residual_projections.append(None)
        
        # 最终输出层
        self.output_layer = nn.Linear(self.hidden_dims[-1], 1)
        
        # ===== 注意力机制 =====
        if self.use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=self.embedding_size,
                num_heads=4,
                dropout=0.1,
                batch_first=True
            )
            # 注意力输出层
            self.attention_fc = nn.Linear(self.embedding_size, 1)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)
    
    def forward(self, Xi, Xv, Xc):
        """
        前向传播
        
        参数:
        - Xi: 类别特征索引, shape: (batch_size, field_size)
        - Xv: 类别特征值（通常为1）, shape: (batch_size, field_size)
        - Xc: 连续特征值, shape: (batch_size, num_continuous_features)
        
        返回:
        - 预测分数, shape: (batch_size,)
        """
        # ===== FM 一阶部分 =====
        # 类别特征的一阶
        fm_first_order_cat = []
        for i, emb in enumerate(self.fm_first_order_embeddings):
            # (batch_size, 1) * (batch_size, 1) -> (batch_size, 1)
            emb_out = emb(Xi[:, i])  # (batch_size, 1)
            weighted = emb_out.squeeze(1) * Xv[:, i]  # (batch_size,)
            fm_first_order_cat.append(weighted)
        
        fm_first_order_cat = torch.stack(fm_first_order_cat, dim=1)  # (batch_size, field_size)
        
        # 连续特征的一阶
        fm_first_order_cont = self.continuous_linear(Xc)  # (batch_size, 1)
        
        # 合并一阶项
        fm_first_order = torch.sum(fm_first_order_cat, dim=1) + fm_first_order_cont.squeeze(1)
        
        # ===== FM 二阶部分（特征交互）=====
        # 类别特征的二阶嵌入
        fm_second_order_emb = []
        for i, emb in enumerate(self.fm_second_order_embeddings):
            # (batch_size, embedding_size)
            emb_out = emb(Xi[:, i])
            weighted = emb_out * Xv[:, i].unsqueeze(1)  # (batch_size, embedding_size)
            fm_second_order_emb.append(weighted)
        
        # 连续特征的二阶嵌入
        cont_emb = self.continuous_embedding(Xc)  # (batch_size, embedding_size)
        fm_second_order_emb.append(cont_emb)
        
        # FM 交互项计算：0.5 * ((sum(x))^2 - sum(x^2))
        fm_sum = sum(fm_second_order_emb)  # (batch_size, embedding_size)
        fm_sum_square = fm_sum * fm_sum  # (batch_size, embedding_size)
        
        fm_square_sum = sum([emb * emb for emb in fm_second_order_emb])  # (batch_size, embedding_size)
        
        fm_second_order = 0.5 * (fm_sum_square - fm_square_sum)
        fm_second_order = torch.sum(fm_second_order, dim=1)  # (batch_size,)
        
        # ===== DNN 部分（带残差连接）=====
        # 将所有嵌入拼接作为 DNN 输入
        deep_input = torch.cat(fm_second_order_emb, dim=1)  # (batch_size, total_embedding_dim)
        
        # 通过多层感知机（带残差连接）
        deep_out = deep_input
        for i in range(len(self.hidden_dims)):
            # 保存输入用于残差
            residual = deep_out
            
            # 主路径
            deep_out = self.deep_layers[i](deep_out)
            deep_out = self.batch_norms[i](deep_out)
            
            # 残差连接
            if self.use_residual:
                if self.residual_projections[i] is not None:
                    # 需要投影匹配维度
                    residual = self.residual_projections[i](residual)
                deep_out = deep_out + residual  # 残差连接
            
            deep_out = F.relu(deep_out)
            deep_out = self.dropouts[i](deep_out)
        
        # DNN 最终输出
        deep_out = self.output_layer(deep_out).squeeze(1)  # (batch_size,)
        
        # ===== 注意力机制 =====
        attn_out = torch.tensor(0.0, device=self.device)
        if self.use_attention:
            # 将嵌入转换为序列形式 (batch, seq_len, embed_dim)
            embeddings_seq = torch.stack(fm_second_order_emb, dim=1)  # (batch, field_size+1, embedding_size)
            
            # 应用多头注意力
            attn_output, _ = self.attention(embeddings_seq, embeddings_seq, embeddings_seq)
            
            # 池化并输出
            attn_pooled = torch.mean(attn_output, dim=1)  # (batch, embedding_size)
            attn_out = self.attention_fc(attn_pooled).squeeze(1)  # (batch,)
        
        # ===== 合并 FM、DNN 和 Attention 输出 =====
        total = fm_first_order + fm_second_order + deep_out + attn_out + self.bias
        
        return total
    
    def fit(self, train_loader, val_loader, optimizer, epochs=100, 
            verbose=True, print_every=100, save_path='best_model.pth',
            use_focal_loss=True, scheduler=None, 
            gradient_clip=1.0, patience=10, label_smoothing=0.0):
        """
        训练模型
        
        参数:
        - train_loader: 训练数据加载器
        - val_loader: 验证数据加载器
        - optimizer: 优化器
        - epochs: 训练轮数
        - verbose: 是否打印训练过程
        - print_every: 每隔多少个 batch 打印一次
        - save_path: 最佳模型保存路径
        """
        model = self.train().to(device=self.device)
        
        # 使用Focal Loss或BCE Loss
        if use_focal_loss:
            criterion = FocalLoss(alpha=0.25, gamma=2.0)
            print("使用 Focal Loss（关注难样本）")
        else:
            # 加权BCE Loss（正样本权重更高）
            pos_weight = torch.tensor([3.0], device=self.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            print("使用加权 BCE Loss")
        
        best_val_loss = float('inf')
        train_losses = []
        val_losses = []
        patience_counter = 0  # 早停计数器
        
        for epoch in range(epochs):
            # ===== 训练阶段 =====
            model.train()
            epoch_loss = 0.0
            num_batches = 0
            
            # 使用tqdm进度条
            train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [训练]', ncols=100)
            
            for batch_idx, (xi, xv, xc, y) in enumerate(train_pbar):
                xi = xi.to(device=self.device, dtype=self.dtype)
                xv = xv.to(device=self.device, dtype=torch.float)
                xc = xc.to(device=self.device, dtype=torch.float)
                y = y.to(device=self.device, dtype=torch.float)
                
                # 标签平滑（如果启用）
                if label_smoothing > 0:
                    y_smooth = y * (1 - label_smoothing) + 0.5 * label_smoothing
                else:
                    y_smooth = y
                
                # 前向传播
                output = model(xi, xv, xc)
                loss = criterion(output, y_smooth)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪（防止梯度爆炸）
                if gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                
                # 更新进度条显示
                train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train_loss = epoch_loss / num_batches
            train_losses.append(avg_train_loss)
            
            # ===== 验证阶段 =====
            val_loss, val_acc = self.evaluate(val_loader, model)
            val_losses.append(val_loss)
            
            print(f'\nEpoch [{epoch+1}/{epochs}] Summary:')
            print(f'  Train Loss: {avg_train_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
            
            # 学习率调度
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
                print(f'  Learning Rate: {current_lr:.6f}')
            
            print('-' * 60)
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0  # 重置计数器
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': val_loss,
                }, save_path)
                print(f'  *** 保存最佳模型（Val Loss: {val_loss:.4f}）***\n')
            else:
                patience_counter += 1
                print(f'  早停计数: {patience_counter}/{patience}\n')
                
                # 早停
                if patience_counter >= patience:
                    print(f'验证损失连续{patience}个epoch未改善，提前停止训练！')
                    break
        
        return train_losses, val_losses
    
    def evaluate(self, data_loader, model=None):
        """
        评估模型
        
        参数:
        - data_loader: 数据加载器
        - model: 模型（如果为None，使用self）
        
        返回:
        - 平均损失, 准确率
        """
        if model is None:
            model = self
        
        model.eval()
        criterion = nn.BCEWithLogitsLoss()
        
        total_loss = 0.0
        num_correct = 0
        num_samples = 0
        
        with torch.no_grad():
            val_pbar = tqdm(data_loader, desc='验证中', ncols=100, leave=False)
            for xi, xv, xc, y in val_pbar:
                xi = xi.to(device=self.device, dtype=self.dtype)
                xv = xv.to(device=self.device, dtype=torch.float)
                xc = xc.to(device=self.device, dtype=torch.float)
                y = y.to(device=self.device, dtype=torch.float)
                
                output = model(xi, xv, xc)
                loss = criterion(output, y)
                
                total_loss += loss.item()
                
                # 计算准确率
                preds = (torch.sigmoid(output) > 0.5).float()
                num_correct += (preds == y).sum().item()
                num_samples += y.size(0)
                
                # 更新进度条
                val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(data_loader)
        accuracy = num_correct / num_samples
        
        return avg_loss, accuracy
    
    def predict(self, data_loader):
        """
        预测
        
        参数:
        - data_loader: 数据加载器
        
        返回:
        - 预测概率列表
        """
        self.eval()
        predictions = []
        
        with torch.no_grad():
            for xi, xv, xc in data_loader:
                xi = xi.to(device=self.device, dtype=self.dtype)
                xv = xv.to(device=self.device, dtype=torch.float)
                xc = xc.to(device=self.device, dtype=torch.float)
                
                output = self(xi, xv, xc)
                probs = torch.sigmoid(output)
                predictions.extend(probs.cpu().numpy().tolist())
        
        return predictions

