# -*- coding: utf-8 -*-
"""
高级推荐生成脚本
- 使用多任务DeepFM模型
- 可选LightGBM Re-ranking
- 全局候选（从item.csv）
"""

import pandas as pd
import numpy as np
import pickle
import torch
import os
import sys
from tqdm import tqdm
from collections import defaultdict

from model_multitask import MultiTaskDeepFM


def load_model_and_data():
    """加载模型和数据"""
    print("\n" + "=" * 60)
    print("加载模型和数据")
    print("=" * 60)
    
    # 加载编码器
    with open('processed_data/encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    print("✓ 编码器加载完成")
    
    # 加载归一化参数
    with open('processed_data/norm_params.pkl', 'rb') as f:
        norm_params = pickle.load(f)
    print("✓ 归一化参数加载完成")
    
    # 加载用户历史
    with open('processed_data/user_history.pkl', 'rb') as f:
        user_history = pickle.load(f)
    print(f"✓ 用户历史加载完成，共 {len(user_history)} 个用户")
    
    # 加载图书数据
    items_df = pd.read_csv('processed_data/items.csv')
    print(f"✓ 图书数据加载完成，共 {len(items_df)} 本书")
    
    # 加载交互数据
    interactions_df = pd.read_csv('processed_data/interactions.csv')
    print(f"✓ 交互数据加载完成")
    
    # 尝试加载文本特征
    text_features = None
    if os.path.exists('processed_data/text_features.pkl'):
        with open('processed_data/text_features.pkl', 'rb') as f:
            text_features = pickle.load(f)
        print(f"✓ 文本特征加载完成，共 {len(text_features)} 本书")
    else:
        print("⚠️  未找到文本特征")
    
    # 加载多任务模型
    print("\n加载多任务DeepFM模型...")
    model_path = 'best_multitask_model.pth'
    if not os.path.exists(model_path):
        model_path = 'final_multitask_model.pth'
    
    if not os.path.exists(model_path):
        print("❌ 未找到训练好的模型！")
        print("   请先运行: python train_multitask.py")
        sys.exit(1)
    
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # 获取特征大小（需要是最大索引值+1）
    cat_features = ['gender', 'dept', 'category1', 'category2', 'publisher', 'author']
    encoder_keys = {
        'gender': 'gender_encoder',
        'dept': 'dept_encoder',
        'category1': 'category1_encoder',
        'category2': 'category2_encoder',
        'publisher': 'publisher_encoder',
        'author': 'author_encoder'
    }
    
    feature_sizes = []
    for feat in cat_features:
        encoder = encoders[encoder_keys[feat]]
        if len(encoder) > 0:
            max_idx = max(encoder.values())
            feature_size = max_idx + 1
        else:
            feature_size = 1
        feature_sizes.append(feature_size)
    
    # 获取文本维度
    if 'text_embedding_dim' in checkpoint:
        text_dim = checkpoint['text_embedding_dim']
    else:
        text_dim = 128
    
    # 创建模型
    model = MultiTaskDeepFM(
        feature_sizes=feature_sizes,
        embedding_size=checkpoint.get('embedding_size', 32),
        hidden_dims=checkpoint.get('hidden_dims', [768, 384, 192]),
        num_continuous_features=14,
        text_embedding_dim=text_dim,
        use_attention=True,
        use_residual=True,
        use_cuda=False,
        verbose=False
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✓ 模型加载完成")
    
    return model, encoders, norm_params, user_history, items_df, interactions_df, text_features


def generate_candidates(user_id, user_history, items_df, interactions_df, encoders, top_k=100):
    """
    为用户生成候选图书（全局候选）
    
    策略：
    1. 用户历史中的书（复借候选）
    2. 用户偏好类别的书（偏好候选）
    3. 热门新书（探索候选）
    """
    candidates = set()
    
    # 用户借阅历史
    user_books = set(user_history.get(user_id, []))
    
    # 1. 复借候选（最近借阅的书）
    if len(user_books) > 0:
        recent_books = list(user_books)[-20:]  # 最近20本
        candidates.update(recent_books)
    
    # 2. 获取用户偏好
    user_interactions = interactions_df[interactions_df['user_id'] == user_id]
    
    # 用户偏好的类别
    if len(user_interactions) > 0:
        # 一级分类偏好
        cat1_counts = user_interactions['一级分类'].value_counts()
        top_cat1 = cat1_counts.head(3).index.tolist()
        
        # 二级分类偏好
        cat2_counts = user_interactions['二级分类'].value_counts()
        top_cat2 = cat2_counts.head(5).index.tolist()
        
        # 从偏好类别中随机采样
        for cat1 in top_cat1:
            cat_books = items_df[items_df['一级分类'] == cat1]['book_id'].tolist()
            if len(cat_books) > 0:
                sampled = np.random.choice(cat_books, size=min(10, len(cat_books)), replace=False)
                candidates.update(sampled)
        
        for cat2 in top_cat2:
            cat_books = items_df[items_df['二级分类'] == cat2]['book_id'].tolist()
            if len(cat_books) > 0:
                sampled = np.random.choice(cat_books, size=min(10, len(cat_books)), replace=False)
                candidates.update(sampled)
    
    # 3. 热门书籍（全局）
    if 'book_borrow_count' in encoders:
        book_popularity = encoders['book_borrow_count']
        # 获取最热门的100本书
        sorted_books = sorted(book_popularity.items(), key=lambda x: x[1], reverse=True)
        top_books = [bid for bid, _ in sorted_books[:100]]
        candidates.update(top_books)
    
    # 4. 随机探索（新书）
    if 'new_books' in encoders:
        new_books = list(encoders['new_books'])
        if len(new_books) > 0:
            sampled_new = np.random.choice(new_books, size=min(30, len(new_books)), replace=False)
            candidates.update(sampled_new)
    
    # 5. 随机全局采样
    all_books = items_df['book_id'].tolist()
    random_books = np.random.choice(all_books, size=min(50, len(all_books)), replace=False)
    candidates.update(random_books)
    
    # 转换为列表
    candidates = list(candidates)
    
    # 限制候选数量
    if len(candidates) > top_k:
        candidates = np.random.choice(candidates, size=top_k, replace=False).tolist()
    
    return candidates


def predict_for_candidates(user_id, candidates, model, encoders, norm_params, 
                          items_df, interactions_df, text_features):
    """
    为候选书籍预测分数
    """
    scores = []
    
    # 获取用户信息
    user_interactions = interactions_df[interactions_df['user_id'] == user_id]
    if len(user_interactions) == 0:
        # 新用户，返回空
        return []
    
    user_info = user_interactions.iloc[0]
    gender = user_info['性别']
    dept = user_info['DEPT']
    
    # 用户统计特征
    user_total_borrows = encoders.get('user_borrow_count', {}).get(user_id, 0)
    user_total_renews = encoders.get('user_renew_count', {}).get(user_id, 0)
    user_borrow_freq = encoders.get('user_borrow_freq', {}).get(user_id, 0.0)
    user_diversity = encoders.get('user_diversity', {}).get(user_id, 0.0)
    user_interval_std = encoders.get('user_interval_std', {}).get(user_id, 0.0)
    
    # 文本embedding维度
    text_dim = 128
    if text_features and len(text_features) > 0:
        sample_emb = next(iter(text_features.values()))
        if isinstance(sample_emb, np.ndarray):
            text_dim = sample_emb.shape[0]
    
    # 为每个候选书籍构建特征
    for book_id in candidates:
        book_info = items_df[items_df['book_id'] == book_id]
        if len(book_info) == 0:
            continue
        
        book_info = book_info.iloc[0]
        category1 = book_info['一级分类']
        category2 = book_info['二级分类']
        publisher = book_info['出版社']
        author = book_info['作者']
        
        # 图书特征
        book_popularity = encoders.get('book_borrow_count', {}).get(book_id, 0)
        book_trend = encoders.get('book_popularity_trend', {}).get(book_id, 1.0)
        book_renew_rate = encoders.get('book_avg_renew_rate', {}).get(book_id, 0.0)
        
        # 用户-图书匹配特征
        user_cat1_pref = encoders.get('user_category1_pref', {}).get(user_id, {}).get(category1, 0)
        user_cat2_pref = encoders.get('user_category2_pref', {}).get(user_id, {}).get(category2, 0)
        user_author_match = encoders.get('user_author_pref', {}).get(user_id, {}).get(author, 0)
        user_publisher_match = encoders.get('user_publisher_pref', {}).get(user_id, {}).get(publisher, 0)
        user_book_renews = encoders.get('user_book_renews', {}).get((user_id, book_id), 0)
        
        # 续借次数（用于预测）
        renew_count = user_book_renews
        
        # 构建特征向量
        # 类别特征
        encoder_keys_map = {
            'gender': 'gender_encoder',
            'dept': 'dept_encoder',
            'category1': 'category1_encoder',
            'category2': 'category2_encoder',
            'publisher': 'publisher_encoder',
            'author': 'author_encoder'
        }
        
        xi = []
        xv = []
        for feat, val in [('gender', gender), ('dept', dept), ('category1', category1),
                          ('category2', category2), ('publisher', publisher), ('author', author)]:
            encoder = encoders[encoder_keys_map[feat]]
            if val in encoder:
                xi.append(encoder[val])
                xv.append(1.0)
            else:
                xi.append(0)
                xv.append(0.0)
        
        xi = torch.LongTensor(xi).unsqueeze(0)  # [1, 6]
        xv = torch.FloatTensor(xv).unsqueeze(0)  # [1, 6]
        
        # 连续特征
        xc = [
            user_total_borrows, user_total_renews, book_popularity,
            user_book_renews, user_cat1_pref, user_cat2_pref,
            user_author_match, user_publisher_match,
            user_borrow_freq, user_diversity, user_interval_std,
            book_trend, book_renew_rate, renew_count
        ]
        
        # 归一化
        xc_normalized = []
        continuous_feat_names = ['user_total_borrows', 'user_total_renews', 'book_popularity',
                                'user_book_renews', 'user_cat1_pref', 'user_cat2_pref',
                                'user_author_match', 'user_publisher_match',
                                'user_borrow_freq', 'user_diversity', 'user_interval_std',
                                'book_trend', 'book_renew_rate', 'renew_count']
        
        for i, val in enumerate(xc):
            feat_name = continuous_feat_names[i]
            
            if feat_name in norm_params:
                mean, std = norm_params[feat_name]
                # 确保所有值都是数值类型
                try:
                    val = float(val)
                    mean = float(mean)
                    std = float(std)
                    val_norm = (val - mean) / (std + 1e-8)
                except (ValueError, TypeError) as e:
                    # 如果转换失败，使用原值
                    val_norm = 0.0 if val == 0 else float(val)
            else:
                try:
                    val_norm = float(val)
                except:
                    val_norm = 0.0
            xc_normalized.append(val_norm)
        
        xc = torch.FloatTensor(xc_normalized).unsqueeze(0)  # [1, 14]
        
        # 文本特征
        if text_features and book_id in text_features:
            text_emb = text_features[book_id]
            if isinstance(text_emb, np.ndarray):
                text_emb = torch.FloatTensor(text_emb).unsqueeze(0)
            else:
                text_emb = torch.FloatTensor(text_emb).unsqueeze(0)
        else:
            text_emb = torch.zeros(1, text_dim)
        
        # 模型预测
        with torch.no_grad():
            borrow_score, renew_score = model(xi, xv, xc, text_emb)
            borrow_prob = torch.sigmoid(borrow_score).item()
            renew_pred = renew_score.item()
        
        # 综合得分：借阅概率 + 续借预测
        final_score = borrow_prob + 0.1 * renew_pred
        
        scores.append({
            'book_id': book_id,
            'borrow_prob': borrow_prob,
            'renew_pred': renew_pred,
            'final_score': final_score
        })
    
    # 按分数排序
    scores.sort(key=lambda x: x['final_score'], reverse=True)
    
    return scores


def generate_recommendations(model, encoders, norm_params, user_history, 
                            items_df, interactions_df, text_features,
                            output_path='submission_advanced.csv'):
    """生成推荐"""
    print("\n" + "=" * 60)
    print("生成高级推荐")
    print("=" * 60)
    
    # 获取所有用户
    all_users = sorted(user_history.keys())
    print(f"用户数量: {len(all_users)}")
    
    recommendations = []
    
    for user_id in tqdm(all_users, desc="生成推荐"):
        # 生成候选
        candidates = generate_candidates(
            user_id, user_history, items_df, interactions_df, encoders, top_k=100
        )
        
        # 预测分数
        scores = predict_for_candidates(
            user_id, candidates, model, encoders, norm_params,
            items_df, interactions_df, text_features
        )
        
        # 选择Top-1
        if len(scores) > 0:
            best_book = scores[0]['book_id']
        else:
            # 降级：随机推荐一本书
            best_book = items_df['book_id'].iloc[0]
        
        recommendations.append({
            'user_id': user_id,
            'book_id': best_book
        })
    
    # 保存结果
    result_df = pd.DataFrame(recommendations)
    result_df.to_csv(output_path, index=False)
    
    print(f"\n✓ 推荐结果已保存到: {output_path}")
    print(f"  共生成 {len(recommendations)} 条推荐")
    
    return result_df


def main():
    """主函数"""
    print("\n" + "=" * 80)
    print(" " * 20 + "高级推荐生成")
    print("=" * 80)
    
    # 加载模型和数据
    model, encoders, norm_params, user_history, items_df, interactions_df, text_features = load_model_and_data()
    
    # 生成推荐
    result_df = generate_recommendations(
        model=model,
        encoders=encoders,
        norm_params=norm_params,
        user_history=user_history,
        items_df=items_df,
        interactions_df=interactions_df,
        text_features=text_features,
        output_path='submission_advanced.csv'
    )
    
    print("\n✓ 高级推荐生成完成！")
    print("\n提示：您可以使用基础评估脚本评估结果")
    print("  python evaluate.py")


if __name__ == '__main__':
    main()

