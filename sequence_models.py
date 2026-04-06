# -*- coding: utf-8 -*-
"""
序列建模模块
包含LSTM、GRU、Transformer等序列编码器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LSTMSequenceEncoder(nn.Module):
    """LSTM序列编码器"""
    
    def __init__(self, embedding_size=64, hidden_size=128, num_layers=2, dropout=0.3):
        super(LSTMSequenceEncoder, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=embedding_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        
    def forward(self, sequence, sequence_lengths=None):
        """
        Args:
            sequence: [batch_size, seq_len, embedding_size]
            sequence_lengths: [batch_size] 实际序列长度
        
        Returns:
            [batch_size, hidden_size] 序列表示
        """
        # LSTM编码
        lstm_out, (hidden, cell) = self.lstm(sequence)  # [batch, seq_len, hidden]
        
        # 注意力池化
        attn_weights = self.attention(lstm_out)  # [batch, seq_len, 1]
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # 加权求和
        context = (lstm_out * attn_weights).sum(dim=1)  # [batch, hidden]
        
        return context


class GRUSequenceEncoder(nn.Module):
    """GRU序列编码器（更轻量）"""
    
    def __init__(self, embedding_size=64, hidden_size=128, num_layers=2, dropout=0.3):
        super(GRUSequenceEncoder, self).__init__()
        
        self.gru = nn.GRU(
            input_size=embedding_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, sequence, sequence_lengths=None):
        gru_out, hidden = self.gru(sequence)
        
        attn_weights = self.attention(gru_out)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        context = (gru_out * attn_weights).sum(dim=1)
        
        return context


class TransformerSequenceEncoder(nn.Module):
    """Transformer序列编码器"""
    
    def __init__(self, embedding_size=64, d_model=128, nhead=4, num_layers=2, 
                 dim_feedforward=512, dropout=0.3):
        super(TransformerSequenceEncoder, self).__init__()
        
        self.d_model = d_model
        
        # 投影到d_model维度
        self.input_proj = nn.Linear(embedding_size, d_model)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=100)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, sequence, mask=None):
        """
        Args:
            sequence: [batch_size, seq_len, embedding_size]
            mask: [batch_size, seq_len] 掩码（0表示padding）
        """
        # 投影
        x = self.input_proj(sequence)  # [batch, seq_len, d_model]
        
        # 添加位置编码
        x = self.pos_encoder(x)
        
        # Transformer编码
        # 创建padding mask
        if mask is not None:
            src_key_padding_mask = (mask == 0)
        else:
            src_key_padding_mask = None
        
        output = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        
        # 平均池化
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).expand_as(output)
            sum_output = (output * mask_expanded).sum(dim=1)
            count = mask.sum(dim=1, keepdim=True)
            output = sum_output / count.clamp(min=1)
        else:
            output = output.mean(dim=1)
        
        return output


class PositionalEncoding(nn.Module):
    """位置编码"""
    
    def __init__(self, d_model, dropout=0.1, max_len=100):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class DeepFMWithSequence(nn.Module):
    """DeepFM + 序列建模的组合模型"""
    
    def __init__(self, deepfm_model, sequence_encoder, fusion_weight=0.3):
        super(DeepFMWithSequence, self).__init__()
        
        self.deepfm = deepfm_model
        self.sequence_encoder = sequence_encoder
        self.fusion_weight = fusion_weight
        
        # 融合层
        seq_output_dim = sequence_encoder.hidden_size if hasattr(sequence_encoder, 'hidden_size') else sequence_encoder.d_model
        self.fusion = nn.Linear(seq_output_dim, 1)
        
    def forward(self, xi, xv, xc, user_sequence, seq_mask=None):
        """
        Args:
            xi, xv, xc: DeepFM输入
            user_sequence: [batch, seq_len, embedding_size] 用户历史序列
            seq_mask: [batch, seq_len] 序列mask
        """
        # DeepFM输出
        deepfm_output = self.deepfm(xi, xv, xc)  # [batch, 1]
        
        # 序列编码
        if seq_mask is not None:
            seq_repr = self.sequence_encoder(user_sequence, seq_mask)
        else:
            seq_repr = self.sequence_encoder(user_sequence)  # [batch, hidden]
        
        seq_output = self.fusion(seq_repr)  # [batch, 1]
        
        # 加权融合
        final_output = deepfm_output + self.fusion_weight * seq_output
        
        return final_output


def prepare_user_sequences(user_history, book_embeddings, max_seq_len=10):
    """
    准备用户历史序列
    
    Args:
        user_history: dict {user_id: [book_id1, book_id2, ...]}
        book_embeddings: dict {book_id: embedding_vector}
        max_seq_len: 最大序列长度
    
    Returns:
        user_sequences: dict {user_id: sequence_tensor}
        user_seq_masks: dict {user_id: mask_tensor}
    """
    user_sequences = {}
    user_seq_masks = {}
    
    for user_id, books in user_history.items():
        # 取最近max_seq_len本书
        recent_books = books[-max_seq_len:]
        
        # 获取embeddings
        embeddings = []
        for book_id in recent_books:
            if book_id in book_embeddings:
                embeddings.append(book_embeddings[book_id])
            else:
                # 未知书籍用零向量
                emb_dim = len(next(iter(book_embeddings.values())))
                embeddings.append(np.zeros(emb_dim))
        
        # Padding
        seq_len = len(embeddings)
        if seq_len < max_seq_len:
            emb_dim = len(embeddings[0]) if embeddings else 64
            padding = [np.zeros(emb_dim)] * (max_seq_len - seq_len)
            embeddings = padding + embeddings
            mask = [0] * (max_seq_len - seq_len) + [1] * seq_len
        else:
            mask = [1] * max_seq_len
        
        user_sequences[user_id] = torch.FloatTensor(embeddings)
        user_seq_masks[user_id] = torch.FloatTensor(mask)
    
    return user_sequences, user_seq_masks


class SequenceDataset(torch.utils.data.Dataset):
    """带序列的数据集"""
    
    def __init__(self, base_dataset, user_sequences, user_seq_masks):
        self.base_dataset = base_dataset
        self.user_sequences = user_sequences
        self.user_seq_masks = user_seq_masks
        
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        xi, xv, xc, label = self.base_dataset[idx]
        
        # 获取user_id（假设在xi的第一个位置）
        user_id = xi[0].item()
        
        # 获取序列
        if user_id in self.user_sequences:
            sequence = self.user_sequences[user_id]
            seq_mask = self.user_seq_masks[user_id]
        else:
            # 没有历史的用户，返回零序列
            seq_len = 10  # 默认长度
            emb_dim = 64  # 默认维度
            sequence = torch.zeros(seq_len, emb_dim)
            seq_mask = torch.zeros(seq_len)
        
        return xi, xv, xc, sequence, seq_mask, label
