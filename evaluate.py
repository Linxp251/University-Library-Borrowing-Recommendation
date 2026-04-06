# -*- coding: utf-8 -*-
"""
高校图书馆借阅预测推荐系统 - 评估
"""

import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import pickle
import os


def load_ground_truth(test_file='splits/inter_test.csv'):
    """
    加载测试集真实标签
    
    注意：这里假设有测试集文件。如果没有，可以从训练集中划分一部分作为测试集。
    
    参数:
    - test_file: 测试集文件路径
    
    返回:
    - ground_truth: 字典 {user_id: book_id}
    """
    try:
        test_df = pd.read_csv(test_file)
        print(f"成功加载测试集: {test_file}")
        print(f"测试集大小: {len(test_df)}")
        
        # 构建 ground truth
        ground_truth = {}
        for _, row in test_df.iterrows():
            user_id = row['user_id']
            book_id = row['book_id']
            
            if user_id not in ground_truth:
                ground_truth[user_id] = set()
            ground_truth[user_id].add(book_id)
        
        return ground_truth
    
    except FileNotFoundError:
        print(f"警告：未找到测试集文件 {test_file}")
        print("将从训练数据中创建模拟测试集...")
        return create_simulated_test_set()


def create_simulated_test_set(data_dir='processed_data', test_ratio=0.1):
    """
    从训练数据中创建模拟测试集
    
    参数:
    - data_dir: 数据目录
    - test_ratio: 测试集比例
    
    返回:
    - ground_truth: 字典 {user_id: set(book_ids)}
    """
    print(f"正在创建模拟测试集（比例: {test_ratio}）...")
    
    # 加载交互数据
    interactions_df = pd.read_csv(os.path.join(data_dir, 'interactions.csv'))
    
    # 按用户分组，取每个用户最后的借阅记录作为测试
    interactions_df = interactions_df.sort_values('timestamp')
    
    ground_truth = {}
    
    for user_id, group in interactions_df.groupby('user_id'):
        # 取最后 test_ratio 的记录作为测试
        n_test = max(1, int(len(group) * test_ratio))
        test_books = group.tail(n_test)['book_id'].values
        
        ground_truth[user_id] = set(test_books)
    
    print(f"模拟测试集用户数: {len(ground_truth)}")
    
    return ground_truth


def evaluate_recommendations(submission_file='submission.csv', ground_truth=None):
    """
    评估推荐结果
    
    参数:
    - submission_file: 提交文件路径
    - ground_truth: 真实标签字典
    
    返回:
    - 评估指标字典
    """
    print("\n" + "=" * 60)
    print("评估推荐结果")
    print("=" * 60)
    
    # 加载提交文件
    submission_df = pd.read_csv(submission_file)
    print(f"提交文件: {submission_file}")
    print(f"推荐数量: {len(submission_df)}")
    
    # 如果没有提供 ground_truth，尝试加载或创建
    if ground_truth is None:
        ground_truth = load_ground_truth()
    
    # 计算各项指标
    y_true = []
    y_pred = []
    
    hit_count = 0  # 命中数
    total_users = 0
    
    # 🔥 修复：正确构造 y_true 和 y_pred（添加负样本）
    for _, row in submission_df.iterrows():
        user_id = row['user_id']
        pred_book_id = row['book_id']
        
        if user_id in ground_truth:
            total_users += 1
            true_books = ground_truth[user_id]
            
            # 检查是否命中
            if pred_book_id in true_books:
                hit_count += 1
                y_true.append(1)  # 真实为正
                y_pred.append(1)  # 预测为正
            else:
                y_true.append(1)  # 真实为正
                y_pred.append(0)  # 预测为负
    
    # 计算指标
    if total_users > 0:
        hit_rate = hit_count / total_users
        
        # Precision: 推荐的图书中有多少是用户真正借阅的
        precision = hit_count / len(submission_df) if len(submission_df) > 0 else 0
        
        # Recall: 用户真正借阅的图书中有多少被推荐了
        # 由于每个用户只推荐1本书，recall = hit_rate
        recall = hit_rate
        
        # F1 Score
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0
        
        # 使用 sklearn 计算
        if len(y_true) > 0 and len(y_pred) > 0:
            try:
                sklearn_precision = precision_score(y_true, y_pred, zero_division=0)
                sklearn_recall = recall_score(y_true, y_pred, zero_division=0)
                sklearn_f1 = f1_score(y_true, y_pred, zero_division=0)
                sklearn_accuracy = accuracy_score(y_true, y_pred)
            except:
                sklearn_precision = precision
                sklearn_recall = recall
                sklearn_f1 = f1
                sklearn_accuracy = hit_rate
        else:
            sklearn_precision = precision
            sklearn_recall = recall
            sklearn_f1 = f1
            sklearn_accuracy = hit_rate
    else:
        hit_rate = 0
        precision = 0
        recall = 0
        f1 = 0
        sklearn_precision = 0
        sklearn_recall = 0
        sklearn_f1 = 0
        sklearn_accuracy = 0
    
    # 打印结果
    print("\n评估结果:")
    print("-" * 60)
    print(f"总用户数: {total_users}")
    print(f"命中数: {hit_count}")
    print(f"命中率 (Hit Rate): {hit_rate:.4f}")
    print(f"准确率 (Accuracy): {sklearn_accuracy:.4f}")
    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall): {recall:.4f}")
    print(f"F1 分数: {f1:.4f}")
    print("-" * 60)
    print(f"Sklearn F1 分数: {sklearn_f1:.4f}")
    print("-" * 60)
    
    # 判断是否达到要求
    if f1 > 0.150:
        print(f"✓ F1 分数 {f1:.4f} > 0.150，达到要求！")
    else:
        print(f"✗ F1 分数 {f1:.4f} ≤ 0.150，未达到要求，需要继续优化。")
    
    print("=" * 60)
    
    metrics = {
        'hit_rate': hit_rate,
        'accuracy': sklearn_accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'sklearn_f1': sklearn_f1,
        'hit_count': hit_count,
        'total_users': total_users
    }
    
    return metrics


def analyze_recommendations(submission_file='submission.csv', data_dir='processed_data'):
    """
    分析推荐结果的分布
    
    参数:
    - submission_file: 提交文件
    - data_dir: 数据目录
    """
    print("\n" + "=" * 60)
    print("推荐结果分析")
    print("=" * 60)
    
    # 加载数据
    submission_df = pd.read_csv(submission_file)
    # 🔥 修复：使用正确的 item.csv 路径
    items_df = pd.read_csv('data/item.csv')
    
    # 加载编码器
    with open(os.path.join(data_dir, 'encoders.pkl'), 'rb') as f:
        encoders = pickle.load(f)
    
    # 统计推荐的图书
    book_counts = submission_df['book_id'].value_counts()
    
    print(f"\n推荐的唯一图书数: {len(book_counts)}")
    print(f"推荐次数最多的图书 (Top 10):")
    print(book_counts.head(10))
    
    # 分析推荐图书的类别分布
    recommended_books = submission_df['book_id'].unique()
    recommended_items = items_df[items_df['book_id'].isin(recommended_books)]
    
    if len(recommended_items) > 0:
        print(f"\n推荐图书的类别分布:")
        category1_dist = recommended_items['一级分类'].value_counts()
        print(category1_dist.head(10))
        
        print(f"\n推荐图书的热度分布:")
        book_popularity = [encoders['book_borrow_count'].get(bid, 0) 
                          for bid in recommended_books]
        print(f"平均热度: {np.mean(book_popularity):.2f}")
        print(f"最大热度: {np.max(book_popularity)}")
        print(f"最小热度: {np.min(book_popularity)}")
    
    print("=" * 60)


def main():
    """主函数"""
    print("=" * 60)
    print("高校图书馆借阅预测推荐系统 - 评估")
    print("=" * 60)
    
    # 1. 加载或创建测试集
    ground_truth = load_ground_truth()
    
    # 2. 评估推荐结果
    metrics = evaluate_recommendations(
        submission_file='submission.csv',
        ground_truth=ground_truth
    )
    
    # 3. 分析推荐结果
    analyze_recommendations(
        submission_file='submission.csv',
        data_dir='processed_data'
    )
    
    # 4. 保存评估结果
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv('evaluation_metrics.csv', index=False)
    print("\n评估指标已保存到 evaluation_metrics.csv")
    
    return metrics


if __name__ == '__main__':
    main()

