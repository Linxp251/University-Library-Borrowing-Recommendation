# -*- coding: utf-8 -*-
"""
扩展多任务学习模块
支持更多辅助任务：类别预测、评分预测等
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExtendedMultiTaskDeepFM(nn.Module):
    """
    扩展的多任务DeepFM
    
    任务列表：
    1. 借阅预测（主任务）
    2. 续借次数预测
    3. 类别预测（预测用户下次借什么类别）
    4. 借阅时长预测（可选）
    """
    
    def __init__(self, base_model, num_categories=50, num_tasks=3, 
                 task_weights=None, use_uncertainty_weighting=False):
        super(ExtendedMultiTaskDeepFM, self).__init__()
        
        self.base_model = base_model
        self.num_tasks = num_tasks
        
        # 获取共享层输出维度
        if hasattr(base_model, 'dnn_output_dim'):
            shared_dim = base_model.dnn_output_dim
        else:
            shared_dim = 192  # 默认值
        
        # 任务1: 借阅预测
        self.borrow_head = nn.Sequential(
            nn.Linear(shared_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
        # 任务2: 续借次数预测
        self.renew_head = nn.Sequential(
            nn.Linear(shared_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
        # 任务3: 类别预测
        self.category_head = nn.Sequential(
            nn.Linear(shared_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_categories)
        )
        
        # 任务权重（如果使用不确定性加权）
        self.use_uncertainty_weighting = use_uncertainty_weighting
        if use_uncertainty_weighting:
            self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        else:
            if task_weights is None:
                task_weights = [1.0, 0.3, 0.2]  # 默认权重
            self.register_buffer('task_weights', torch.FloatTensor(task_weights))
    
    def forward(self, xi, xv, xc):
        """
        前向传播
        
        Returns:
            borrow_logit, renew_pred, category_logits
        """
        # 获取共享表示
        if hasattr(self.base_model, 'get_shared_representation'):
            shared_repr = self.base_model.get_shared_representation(xi, xv, xc)
        else:
            # 如果基础模型没有该方法，需要修改基础模型
            # 这里暂时用完整前向传播的输出
            shared_repr = self.base_model.dnn(
                torch.cat([
                    self.base_model.embeddings[i](xi[:, i]) * xv[:, i].unsqueeze(1)
                    for i in range(len(self.base_model.embeddings))
                ] + [xc], dim=1).view(xi.size(0), -1)
            )
        
        # 各任务预测
        borrow_logit = self.borrow_head(shared_repr)
        renew_pred = F.relu(self.renew_head(shared_repr))  # 非负
        category_logits = self.category_head(shared_repr)
        
        return borrow_logit, renew_pred, category_logits
    
    def compute_loss(self, borrow_logit, renew_pred, category_logits,
                     borrow_label, renew_label, category_label):
        """
        计算多任务损失
        """
        # 任务1: 借阅预测（BCE）
        borrow_loss = F.binary_cross_entropy_with_logits(
            borrow_logit, borrow_label.unsqueeze(1)
        )
        
        # 任务2: 续借预测（MSE）
        renew_loss = F.mse_loss(renew_pred, renew_label.unsqueeze(1))
        
        # 任务3: 类别预测（CrossEntropy）
        category_loss = F.cross_entropy(category_logits, category_label.long())
        
        losses = torch.stack([borrow_loss, renew_loss, category_loss])
        
        # 加权
        if self.use_uncertainty_weighting:
            # 不确定性加权（自动学习权重）
            precision = torch.exp(-self.log_vars)
            weighted_loss = (precision * losses + self.log_vars).sum()
        else:
            weighted_loss = (self.task_weights * losses).sum()
        
        return weighted_loss, {
            'borrow_loss': borrow_loss.item(),
            'renew_loss': renew_loss.item(),
            'category_loss': category_loss.item(),
            'total_loss': weighted_loss.item()
        }


class MMoEMultiTask(nn.Module):
    """
    Multi-gate Mixture-of-Experts多任务模型
    更先进的多任务学习架构
    """
    
    def __init__(self, input_dim, num_experts=3, expert_dim=128, 
                 num_tasks=3, num_categories=50):
        super(MMoEMultiTask, self).__init__()
        
        self.num_experts = num_experts
        self.num_tasks = num_tasks
        
        # 专家网络
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(expert_dim, expert_dim),
                nn.ReLU()
            )
            for _ in range(num_experts)
        ])
        
        # 每个任务的门控网络
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, num_experts),
                nn.Softmax(dim=1)
            )
            for _ in range(num_tasks)
        ])
        
        # 任务特定的tower
        self.task_towers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(expert_dim, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1 if i < 2 else num_categories)
            )
            for i in range(num_tasks)
        ])
    
    def forward(self, x):
        """
        Args:
            x: [batch_size, input_dim] 输入特征
        
        Returns:
            List of task outputs
        """
        # 所有专家的输出
        expert_outputs = [expert(x) for expert in self.experts]
        expert_outputs = torch.stack(expert_outputs, dim=1)  # [batch, num_experts, expert_dim]
        
        task_outputs = []
        
        for task_id in range(self.num_tasks):
            # 该任务的门控权重
            gate_weights = self.gates[task_id](x)  # [batch, num_experts]
            gate_weights = gate_weights.unsqueeze(2)  # [batch, num_experts, 1]
            
            # 加权专家输出
            task_input = (expert_outputs * gate_weights).sum(dim=1)  # [batch, expert_dim]
            
            # 任务tower
            task_output = self.task_towers[task_id](task_input)
            task_outputs.append(task_output)
        
        return task_outputs


class TaskWeightLearner(nn.Module):
    """
    动态任务权重学习（基于不确定性）
    参考: "Multi-Task Learning Using Uncertainty to Weigh Losses"
    """
    
    def __init__(self, num_tasks):
        super(TaskWeightLearner, self).__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
    
    def forward(self, losses):
        """
        Args:
            losses: [num_tasks] 各任务损失
        
        Returns:
            weighted_loss: 加权后的总损失
        """
        precision = torch.exp(-self.log_vars)
        weighted_loss = (precision * losses + self.log_vars).sum()
        return weighted_loss
    
    def get_weights(self):
        """返回当前学习到的权重"""
        return torch.exp(-self.log_vars).detach()


def prepare_category_labels(inter_df, category_encoder):
    """
    准备类别预测的标签
    
    对于每个用户，预测其下一次借阅的类别
    """
    print("准备类别预测标签...")
    
    # 按用户和时间排序
    df = inter_df.sort_values(['user_id', 'timestamp'])
    
    # 为每条记录标注"下一本书的类别"
    df['next_category'] = df.groupby('user_id')['一级分类'].shift(-1)
    
    # 编码类别
    df['next_category_encoded'] = df['next_category'].map(category_encoder)
    
    # 填充缺失值（最后一条记录没有下一本）
    df['next_category_encoded'] = df['next_category_encoded'].fillna(0).astype(int)
    
    return df['next_category_encoded'].values


class MultiTaskTrainer:
    """多任务模型训练器"""
    
    def __init__(self, model, optimizer, device='cuda'):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.model.to(device)
    
    def train_epoch(self, train_loader, verbose=True):
        self.model.train()
        total_loss = 0
        task_losses = {
            'borrow': 0, 'renew': 0, 'category': 0
        }
        
        for batch_idx, (xi, xv, xc, borrow_label, renew_label, cat_label) in enumerate(train_loader):
            xi, xv, xc = xi.to(self.device), xv.to(self.device), xc.to(self.device)
            borrow_label = borrow_label.to(self.device)
            renew_label = renew_label.to(self.device)
            cat_label = cat_label.to(self.device)
            
            # 前向传播
            borrow_logit, renew_pred, cat_logits = self.model(xi, xv, xc)
            
            # 计算损失
            loss, loss_dict = self.model.compute_loss(
                borrow_logit, renew_pred, cat_logits,
                borrow_label, renew_label, cat_label
            )
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            for key in task_losses:
                if key + '_loss' in loss_dict:
                    task_losses[key] += loss_dict[key + '_loss']
        
        avg_loss = total_loss / len(train_loader)
        avg_task_losses = {k: v / len(train_loader) for k, v in task_losses.items()}
        
        return avg_loss, avg_task_losses
