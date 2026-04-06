# -*- coding: utf-8 -*-
"""用户借阅模式深度分析"""
import pandas as pd
import numpy as np
from collections import Counter

# 加载数据
train = pd.read_csv('inter_merged_enriched.csv')
test = pd.read_csv('splits/inter_test.csv')
items = pd.read_csv('data/item.csv')

# 合并书籍信息
train = train.merge(items[['book_id', '题名', '作者', '出版社', '一级分类', '二级分类']], on='book_id', how='left')

print("="*80)
print("用户模式1：复借同一本书 vs 复借不同书")
print("="*80)

user_patterns = []
for user_id in train['user_id'].unique():
    user_data = train[train['user_id']==user_id]
    total_records = len(user_data)
    unique_books = user_data['book_id'].nunique()
    
    # 复借率 = (总记录数 - 唯一书籍数) / 总记录数
    if total_records > 0:
        reborrow_rate = (total_records - unique_books) / total_records
        
        # 找出被多次借阅的书
        book_counts = user_data['book_id'].value_counts()
        multi_borrow_books = book_counts[book_counts > 1]
        
        # 分析：是集中复借少数几本，还是分散复借多本？
        if len(multi_borrow_books) > 0:
            concentration = multi_borrow_books.max() / total_records
            pattern = 'focused' if concentration > 0.3 else 'diversified'
        else:
            pattern = 'no_reborrow'
            concentration = 0
        
        user_patterns.append({
            'user_id': user_id,
            'total_records': total_records,
            'unique_books': unique_books,
            'reborrow_rate': reborrow_rate,
            'multi_borrow_count': len(multi_borrow_books),
            'pattern': pattern,
            'concentration': concentration
        })

pattern_df = pd.DataFrame(user_patterns)
print(f"\n复借模式分布:")
print(pattern_df['pattern'].value_counts())
print(f"\n不同模式的用户在Test中的表现（采样分析）:")

# 分析不同模式用户的Test命中特征
for pattern in ['focused', 'diversified', 'no_reborrow']:
    pattern_users = pattern_df[pattern_df['pattern']==pattern]['user_id'].values[:20]
    if len(pattern_users) > 0:
        hit_books = []
        for uid in pattern_users:
            if uid in test['user_id'].values:
                test_books = set(test[test['user_id']==uid]['book_id'])
                train_books = set(train[train['user_id']==uid]['book_id'])
                train_multi = train[train['user_id']==uid]['book_id'].value_counts()
                multi_books = set(train_multi[train_multi > 1].index)
                
                # Test中的书有多少是用户多次借过的？
                if len(test_books) > 0:
                    multi_hit_rate = len(test_books & multi_books) / len(test_books)
                    hit_books.append(multi_hit_rate)
        
        if len(hit_books) > 0:
            print(f"{pattern}: Test中命中多次借阅书的比例 = {np.mean(hit_books):.2%}")

print("\n" + "="*80)
print("用户模式2：类别偏好模式")
print("="*80)

category_patterns = []
for user_id in pre['user_id'].unique()[:200]:  # 采样200个用户
    user_data = pre[pre['user_id']==user_id]
    if len(user_data) >= 3:
        # 分析二级分类多样性
        cat2_dist = user_data['二级分类'].value_counts()
        cat2_entropy = -np.sum((cat2_dist / len(user_data)) * np.log(cat2_dist / len(user_data) + 1e-10))
        
        # 分析作者多样性
        author_dist = user_data['作者'].value_counts()
        author_concentration = author_dist.iloc[0] / len(user_data) if len(author_dist) > 0 else 0
        
        category_patterns.append({
            'user_id': user_id,
            'cat2_unique': cat2_dist.nunique(),
            'cat2_entropy': cat2_entropy,
            'author_concentration': author_concentration,
            'total_books': len(user_data)
        })

cat_df = pd.DataFrame(category_patterns)
print(f"\n类别熵统计:")
print(cat_df['cat2_entropy'].describe())
print(f"\n作者集中度统计:")
print(cat_df['author_concentration'].describe())

# 高熵用户 vs 低熵用户
high_entropy_users = cat_df[cat_df['cat2_entropy'] > cat_df['cat2_entropy'].median()]['user_id'].values
low_entropy_users = cat_df[cat_df['cat2_entropy'] <= cat_df['cat2_entropy'].median()]['user_id'].values

print(f"\n高熵用户（探索型）样本: {len(high_entropy_users)}")
print(f"低熵用户（专注型）样本: {len(low_entropy_users)}")

print("\n" + "="*80)
print("用户模式3：题名文本相似性分析")
print("="*80)

# 分析：用户借阅的书，题名是否有共同关键词？
def extract_keywords(title):
    """简单提取题名关键词"""
    if not isinstance(title, str):
        return set()
    import re
    # 提取中文2-gram和英文单词
    cn_words = re.findall(r'[\u4e00-\u9fa5]{2,}', title)
    keywords = set()
    for w in cn_words:
        if len(w) >= 2:
            keywords.add(w[:2])
            if len(w) >= 3:
                keywords.add(w[:3])
    return keywords

text_similarity_scores = []
for user_id in pre['user_id'].unique()[:100]:
    user_data = pre[pre['user_id']==user_id]
    if len(user_data) >= 3:
        titles = user_data['题名'].tolist()
        all_keywords = [extract_keywords(t) for t in titles]
        
        # 计算两两相似度
        similarities = []
        for i in range(len(all_keywords)):
            for j in range(i+1, len(all_keywords)):
                if len(all_keywords[i]) > 0 and len(all_keywords[j]) > 0:
                    overlap = len(all_keywords[i] & all_keywords[j])
                    union = len(all_keywords[i] | all_keywords[j])
                    sim = overlap / union if union > 0 else 0
                    similarities.append(sim)
        
        if len(similarities) > 0:
            avg_sim = np.mean(similarities)
            text_similarity_scores.append(avg_sim)

if len(text_similarity_scores) > 0:
    print(f"\n题名相似度统计:")
    print(f"均值: {np.mean(text_similarity_scores):.3f}")
    print(f"中位数: {np.median(text_similarity_scores):.3f}")
    print(f"高相似度用户（>0.3）: {np.sum(np.array(text_similarity_scores) > 0.3)}")

print("\n" + "="*80)
print("用户模式4：借阅量分析与Test命中")
print("="*80)

borrow_count_analysis = []
for user_id in train['user_id'].unique():
    user_train = train[train['user_id']==user_id]
    user_test = test[test['user_id']==user_id]
    
    if len(user_test) > 0:
        # 最近借的书（top 10%）
        user_train_sorted = user_train.sort_values('借阅时间', ascending=False)
        recent_pct = max(1, int(len(user_train) * 0.1))
        recent_books = set(user_train_sorted.head(recent_pct)['book_id'])
        test_books = set(user_test['book_id'])
        
        recent_hit_rate = len(recent_books & test_books) / len(test_books) if len(test_books) > 0 else 0
        
        borrow_count_analysis.append({
            'user_id': user_id,
            'total_borrows': len(user_pre),
            'test_count': len(user_test),
            'recent_10pct_hit_rate': recent_hit_rate
        })

bc_df = pd.DataFrame(borrow_count_analysis)
print(f"\n借阅量 vs 最近10%命中率:")
print(bc_df.groupby(pd.cut(bc_df['total_borrows'], bins=[0, 5, 20, 50, 1000]))['recent_10pct_hit_rate'].mean())

print("\n完成分析！")

