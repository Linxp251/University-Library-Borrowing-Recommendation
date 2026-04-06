# -*- coding: utf-8 -*-
"""
LightGBM Re-ranking层 - 二阶排序优化
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
import warnings
warnings.filterwarnings('ignore')


class LightGBMReranker:
    """
    LightGBM Re-ranker
    
    功能：
    1. 使用DeepFM预测分数作为基础特征
    2. 结合多维规则特征
    3. 使用LightGBM进行二阶排序
    """
    
    def __init__(self, params=None):
        """
        参数:
        - params: LightGBM参数字典
        """
        if params is None:
            params = {
                'objective': 'lambdarank',  # 排序任务
                'metric': 'ndcg',
                'ndcg_eval_at': [1, 3, 5, 10],
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'num_threads': 4
            }
        
        self.params = params
        self.model = None
        self.feature_names = None
    
    def extract_rerank_features(self, features_df, encoders, user_interactions,
                                items_df, interactions_df):
        """
        为re-ranking提取丰富特征
        
        输入:
        - features_df: 包含基础特征和模型预测分的DataFrame
        - encoders: 编码器字典
        - user_interactions: 当前用户的交互记录
        - items_df: 图书信息
        - interactions_df: 全局交互数据
        
        输出:
        - rerank_features: 用于re-ranking的特征矩阵
        """
        rerank_features = []
        
        user_id = user_interactions.iloc[0]['user_id']
        current_time = user_interactions['timestamp'].max()
        
        # 预构建映射
        bid_to_cat1 = items_df.set_index('book_id')['一级分类']
        bid_to_cat2 = items_df.set_index('book_id')['二级分类']
        book_last_time = user_interactions.groupby('book_id')['timestamp'].max()
        book_borrow_freq = user_interactions.groupby('book_id').size()
        
        borrowed_books = set(user_interactions['book_id'].unique())
        
        for _, row in features_df.iterrows():
            book_id = int(row['book_id'])
            
            # ========== 基础特征 ==========
            feat = {}
            
            # 1. 模型预测分（最重要）
            feat['model_score'] = row.get('pred_score', 0.0)
            feat['borrow_pred'] = row.get('borrow_pred', 0.0)  # 多任务借阅预测
            feat['renew_pred'] = row.get('renew_pred', 0.0)    # 多任务续借预测
            
            # 2. 候选类型
            feat['is_reborrow'] = 1.0 if book_id in borrowed_books else 0.0
            feat['is_newbook'] = row.get('is_newbook', 0.0)
            
            # 3. 用户-书籍交互特征
            feat['user_book_renews'] = row.get('user_book_renews', 0.0)
            feat['user_cat1_pref'] = row.get('user_cat1_pref', 0.0)
            feat['user_cat2_pref'] = row.get('user_cat2_pref', 0.0)
            feat['user_author_match'] = row.get('user_author_match', 0.0)
            feat['user_publisher_match'] = row.get('user_publisher_match', 0.0)
            
            # 4. 图书统计特征
            feat['book_popularity'] = row.get('book_popularity', 0.0)
            feat['book_trend'] = row.get('book_trend', 1.0)
            feat['book_renew_rate'] = row.get('book_renew_rate', 0.0)
            
            # 5. 用户统计特征
            feat['user_total_borrows'] = row.get('user_total_borrows', 0.0)
            feat['user_total_renews'] = row.get('user_total_renews', 0.0)
            feat['user_borrow_freq'] = row.get('user_borrow_freq', 0.0)
            feat['user_diversity'] = row.get('user_diversity', 0.0)
            
            # ========== 高级特征 ==========
            
            # 6. 时间特征
            if book_id in book_last_time.index:
                days_ago = (current_time - book_last_time[book_id]) / 86400
                feat['days_since_last_borrow'] = days_ago
                feat['time_decay'] = np.exp(-days_ago / 30)  # 30天衰减
            else:
                feat['days_since_last_borrow'] = 999
                feat['time_decay'] = 0.0
            
            # 7. 借阅频次特征
            if book_id in book_borrow_freq.index:
                feat['borrow_frequency'] = book_borrow_freq[book_id]
                feat['is_multi_borrow'] = 1.0 if book_borrow_freq[book_id] > 1 else 0.0
            else:
                feat['borrow_frequency'] = 0.0
                feat['is_multi_borrow'] = 0.0
            
            # 8. 最近借阅信号
            recent_3_books = user_interactions.head(3)['book_id'].values
            recent_10_books = user_interactions.head(int(len(user_interactions) * 0.1) + 1)['book_id'].values
            
            feat['in_recent_3'] = 1.0 if book_id in recent_3_books else 0.0
            feat['in_recent_10pct'] = 1.0 if book_id in recent_10_books else 0.0
            feat['is_last_borrowed'] = 1.0 if book_id == user_interactions.iloc[0]['book_id'] else 0.0
            
            # 9. 类别连续性特征
            if len(user_interactions) > 0:
                last_book_id = int(user_interactions.iloc[0]['book_id'])
                last_cat1 = bid_to_cat1.get(last_book_id, None)
                last_cat2 = bid_to_cat2.get(last_book_id, None)
                curr_cat1 = bid_to_cat1.get(book_id, None)
                curr_cat2 = bid_to_cat2.get(book_id, None)
                
                feat['same_cat1_as_last'] = 1.0 if (pd.notna(last_cat1) and curr_cat1 == last_cat1) else 0.0
                feat['same_cat2_as_last'] = 1.0 if (pd.notna(last_cat2) and curr_cat2 == last_cat2) else 0.0
            else:
                feat['same_cat1_as_last'] = 0.0
                feat['same_cat2_as_last'] = 0.0
            
            # 10. 文本相似度（如果可用）
            feat['text_similarity'] = row.get('text_similarity', 0.0)
            
            # 11. 交叉特征
            feat['borrow_freq_x_recency'] = feat['borrow_frequency'] * feat['time_decay']
            feat['popularity_x_cat_match'] = feat['book_popularity'] * feat['user_cat2_pref']
            feat['model_x_reborrow'] = feat['model_score'] * feat['is_reborrow']
            feat['model_x_newbook'] = feat['model_score'] * feat['is_newbook']
            
            rerank_features.append(feat)
        
        # 转换为DataFrame
        rerank_df = pd.DataFrame(rerank_features)
        self.feature_names = rerank_df.columns.tolist()
        
        return rerank_df
    
    def train(self, train_data, train_labels, train_groups, 
              val_data=None, val_labels=None, val_groups=None,
              num_boost_round=500, early_stopping_rounds=50):
        """
        训练LightGBM re-ranker
        
        参数:
        - train_data: 训练特征 [n_samples, n_features]
        - train_labels: 训练标签（相关性分数） [n_samples]
        - train_groups: 每个查询（用户）的样本数 [n_queries]
        - val_data, val_labels, val_groups: 验证集
        - num_boost_round: 最大迭代次数
        - early_stopping_rounds: 早停轮数
        """
        print("\n正在训练LightGBM Re-ranker...")
        
        # 创建LightGBM Dataset
        train_dataset = lgb.Dataset(
            train_data, 
            label=train_labels,
            group=train_groups,
            feature_name=self.feature_names
        )
        
        valid_sets = [train_dataset]
        valid_names = ['train']
        
        if val_data is not None:
            val_dataset = lgb.Dataset(
                val_data,
                label=val_labels,
                group=val_groups,
                reference=train_dataset,
                feature_name=self.feature_names
            )
            valid_sets.append(val_dataset)
            valid_names.append('valid')
        
        # 训练
        self.model = lgb.train(
            self.params,
            train_dataset,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=[
                lgb.early_stopping(early_stopping_rounds),
                lgb.log_evaluation(period=50)
            ]
        )
        
        print("LightGBM Re-ranker训练完成")
        
        # 打印特征重要性
        print("\nTop 10 重要特征:")
        importance = self.model.feature_importance(importance_type='gain')
        feature_importance = list(zip(self.feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        for feat, imp in feature_importance[:10]:
            print(f"  {feat}: {imp:.2f}")
        
        return self.model
    
    def predict(self, features_df):
        """
        使用LightGBM进行re-ranking预测
        
        参数:
        - features_df: 特征DataFrame
        
        返回:
        - scores: 预测分数
        """
        if self.model is None:
            raise ValueError("模型未训练！请先调用train()方法")
        
        # 确保特征顺序一致
        if self.feature_names is not None:
            features_df = features_df[self.feature_names]
        
        scores = self.model.predict(features_df.values)
        
        return scores
    
    def save(self, filepath='processed_data/reranker.pkl'):
        """保存re-ranker"""
        print(f"正在保存Re-ranker到 {filepath}...")
        
        data = {
            'model': self.model,
            'params': self.params,
            'feature_names': self.feature_names
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print("Re-ranker保存完成")
    
    @staticmethod
    def load(filepath='processed_data/reranker.pkl'):
        """加载re-ranker"""
        print(f"正在加载Re-ranker从 {filepath}...")
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        reranker = LightGBMReranker(params=data['params'])
        reranker.model = data['model']
        reranker.feature_names = data['feature_names']
        
        print("Re-ranker加载完成")
        
        return reranker


if __name__ == '__main__':
    # 测试示例
    print("LightGBM Re-ranker模块已就绪")
    print("使用方法：")
    print("1. 提取re-ranking特征: rerank_features = reranker.extract_rerank_features(...)")
    print("2. 训练: reranker.train(train_data, train_labels, train_groups)")
    print("3. 预测: scores = reranker.predict(features_df)")
    print("4. 保存/加载: reranker.save() / LightGBMReranker.load()")

