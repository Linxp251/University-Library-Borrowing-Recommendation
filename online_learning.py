# -*- coding: utf-8 -*-
"""
在线学习机制 - 增量更新模型
"""

import pandas as pd
import numpy as np
import torch
import pickle
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class OnlineLearningManager:
    """
    在线学习管理器
    
    功能：
    1. 监控新的借阅数据
    2. 增量更新统计特征
    3. 微调模型（Fine-tuning）
    4. 更新Re-ranker
    """
    
    def __init__(self, base_data_path='data', processed_data_path='processed_data'):
        """
        参数:
        - base_data_path: 原始数据路径
        - processed_data_path: 处理后数据路径
        """
        self.base_data_path = base_data_path
        self.processed_data_path = processed_data_path
        self.update_log = []
    
    def load_new_interactions(self, new_interactions_path):
        """
        加载新的借阅记录
        
        参数:
        - new_interactions_path: 新交互数据文件路径
        
        返回:
        - new_interactions: 新交互DataFrame
        """
        print(f"正在加载新交互数据: {new_interactions_path}")
        
        new_interactions = pd.read_csv(new_interactions_path)
        
        # 标准化字段
        if '借阅时间' in new_interactions.columns:
            new_interactions['timestamp'] = pd.to_datetime(
                new_interactions['借阅时间'], errors='coerce'
            ).astype(np.int64) // 10**9
        
        print(f"新交互记录数: {len(new_interactions)}")
        
        return new_interactions
    
    def update_statistics(self, new_interactions, encoders):
        """
        增量更新统计特征
        
        参数:
        - new_interactions: 新交互数据
        - encoders: 现有编码器字典
        
        返回:
        - updated_encoders: 更新后的编码器
        """
        print("\n正在增量更新统计特征...")
        
        updated_encoders = encoders.copy()
        
        # 1. 更新用户借阅计数
        user_borrow_count = updated_encoders.get('user_borrow_count', {})
        for user_id in new_interactions['user_id'].unique():
            count = len(new_interactions[new_interactions['user_id'] == user_id])
            user_borrow_count[user_id] = user_borrow_count.get(user_id, 0) + count
        updated_encoders['user_borrow_count'] = user_borrow_count
        
        # 2. 更新图书热度
        book_borrow_count = updated_encoders.get('book_borrow_count', {})
        for book_id in new_interactions['book_id'].unique():
            count = len(new_interactions[new_interactions['book_id'] == book_id])
            book_borrow_count[book_id] = book_borrow_count.get(book_id, 0) + count
        updated_encoders['book_borrow_count'] = book_borrow_count
        
        # 3. 更新续借统计
        if '续借次数' in new_interactions.columns:
            user_renew_count = updated_encoders.get('user_renew_count', {})
            book_renew_count = updated_encoders.get('book_renew_count', {})
            
            for _, row in new_interactions.iterrows():
                user_id = row['user_id']
                book_id = row['book_id']
                renew_count = row.get('续借次数', 0)
                
                user_renew_count[user_id] = user_renew_count.get(user_id, 0) + renew_count
                book_renew_count[book_id] = book_renew_count.get(book_id, 0) + renew_count
            
            updated_encoders['user_renew_count'] = user_renew_count
            updated_encoders['book_renew_count'] = book_renew_count
        
        # 4. 更新用户类别偏好
        if '一级分类' in new_interactions.columns:
            user_category1_pref = updated_encoders.get('user_category1_pref', {})
            user_category2_pref = updated_encoders.get('user_category2_pref', {})
            
            for _, row in new_interactions.iterrows():
                user_id = row['user_id']
                cat1 = row.get('一级分类')
                cat2 = row.get('二级分类')
                
                if pd.notna(cat1):
                    if user_id not in user_category1_pref:
                        user_category1_pref[user_id] = {}
                    user_category1_pref[user_id][cat1] = user_category1_pref[user_id].get(cat1, 0) + 1
                
                if pd.notna(cat2):
                    if user_id not in user_category2_pref:
                        user_category2_pref[user_id] = {}
                    user_category2_pref[user_id][cat2] = user_category2_pref[user_id].get(cat2, 0) + 1
            
            updated_encoders['user_category1_pref'] = user_category1_pref
            updated_encoders['user_category2_pref'] = user_category2_pref
        
        # 5. 更新新书列表（从新书中移除已被借阅的书）
        new_books = set(updated_encoders.get('new_books', []))
        borrowed_new_books = set(new_interactions['book_id'].unique()) & new_books
        
        if len(borrowed_new_books) > 0:
            new_books = new_books - borrowed_new_books
            trained_books = set(updated_encoders.get('trained_books', []))
            trained_books.update(borrowed_new_books)
            
            updated_encoders['new_books'] = list(new_books)
            updated_encoders['trained_books'] = list(trained_books)
            
            print(f"  从新书中移除 {len(borrowed_new_books)} 本已借阅的书")
        
        print("统计特征更新完成")
        
        return updated_encoders
    
    def fine_tune_model(self, model, new_data_loader, optimizer, epochs=5, 
                       learning_rate=0.0001, device='cuda'):
        """
        微调模型（Fine-tuning）
        
        参数:
        - model: 待微调的模型
        - new_data_loader: 新数据加载器
        - optimizer: 优化器
        - epochs: 微调轮数
        - learning_rate: 学习率（较小）
        - device: 设备
        """
        print(f"\n正在微调模型（{epochs} epochs, lr={learning_rate}）...")
        
        model.train()
        
        # 使用较小的学习率
        for param_group in optimizer.param_groups:
            param_group['lr'] = learning_rate
        
        criterion = torch.nn.BCEWithLogitsLoss()
        
        for epoch in range(epochs):
            total_loss = 0.0
            
            for batch_idx, (xi, xv, xc, text_emb, labels) in enumerate(new_data_loader):
                if device == 'cuda' and torch.cuda.is_available():
                    xi, xv, xc = xi.cuda(), xv.cuda(), xc.cuda()
                    text_emb = text_emb.cuda()
                    labels = labels.cuda()
                
                # 前向传播
                if hasattr(model, 'forward'):
                    # 多任务模型
                    borrow_pred, renew_pred = model(xi, xv, xc, text_emb)
                    loss = criterion(borrow_pred, labels)
                else:
                    # 单任务模型
                    output = model(xi, xv, xc)
                    loss = criterion(output, labels)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(new_data_loader)
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        print("模型微调完成")
        
        return model
    
    def save_updated_data(self, updated_encoders, save_path=None):
        """
        保存更新后的数据
        
        参数:
        - updated_encoders: 更新后的编码器
        - save_path: 保存路径（默认覆盖原文件）
        """
        if save_path is None:
            save_path = os.path.join(self.processed_data_path, 'encoders.pkl')
        
        # 备份原文件
        backup_path = save_path.replace('.pkl', f'_backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl')
        if os.path.exists(save_path):
            import shutil
            shutil.copy(save_path, backup_path)
            print(f"原文件已备份到: {backup_path}")
        
        # 保存更新后的数据
        with open(save_path, 'wb') as f:
            pickle.dump(updated_encoders, f)
        
        print(f"更新后的数据已保存到: {save_path}")
    
    def run_incremental_update(self, new_interactions_path, model=None, 
                               model_path='final_deepfm_model.pth',
                               fine_tune=True, save_updates=True):
        """
        执行完整的增量更新流程
        
        参数:
        - new_interactions_path: 新交互数据路径
        - model: 模型对象（可选）
        - model_path: 模型文件路径
        - fine_tune: 是否微调模型
        - save_updates: 是否保存更新
        
        返回:
        - updated_encoders: 更新后的编码器
        - updated_model: 更新后的模型（如果进行了微调）
        """
        print("=" * 60)
        print("在线学习 - 增量更新")
        print("=" * 60)
        
        # 1. 加载现有编码器
        encoders_path = os.path.join(self.processed_data_path, 'encoders.pkl')
        with open(encoders_path, 'rb') as f:
            encoders = pickle.load(f)
        
        # 2. 加载新交互数据
        new_interactions = self.load_new_interactions(new_interactions_path)
        
        # 3. 更新统计特征
        updated_encoders = self.update_statistics(new_interactions, encoders)
        
        # 4. 微调模型（可选）
        updated_model = model
        if fine_tune and model is not None:
            # 这里需要准备新数据加载器
            # 为简化，暂时跳过
            print("\n注意：模型微调需要准备新数据加载器，暂时跳过")
            pass
        
        # 5. 保存更新
        if save_updates:
            self.save_updated_data(updated_encoders)
        
        # 6. 记录更新日志
        update_info = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'new_interactions_count': len(new_interactions),
            'new_users': len(set(new_interactions['user_id'].unique()) - 
                           set(encoders.get('user_borrow_count', {}).keys())),
            'new_books_borrowed': len(set(new_interactions['book_id'].unique()) - 
                                    set(encoders.get('book_borrow_count', {}).keys()))
        }
        self.update_log.append(update_info)
        
        print("\n" + "=" * 60)
        print("增量更新完成！")
        print("=" * 60)
        print(f"更新时间: {update_info['timestamp']}")
        print(f"新交互记录: {update_info['new_interactions_count']}")
        print(f"新用户数: {update_info['new_users']}")
        print(f"新书籍借阅数: {update_info['new_books_borrowed']}")
        
        return updated_encoders, updated_model
    
    def get_update_log(self):
        """获取更新日志"""
        return pd.DataFrame(self.update_log)


if __name__ == '__main__':
    # 使用示例
    print("在线学习模块已就绪")
    print("\n使用方法：")
    print("1. 创建管理器: manager = OnlineLearningManager()")
    print("2. 运行增量更新: manager.run_incremental_update('new_interactions.csv')")
    print("3. 查看更新日志: manager.get_update_log()")

