# -*- coding: utf-8 -*-
"""深度分析：找出Test集中被推荐书籍的特征"""
import pandas as pd
import numpy as np

# 加载数据
train = pd.read_csv('inter_merged_enriched.csv')
test = pd.read_csv('splits/inter_test.csv')
items = pd.read_csv('data/item.csv')

# 合并书籍信息
test_with_items = test.merge(items[['book_id', '题名', '作者', '一级分类', '二级分类']], on='book_id', how='left')
train_with_items = train.merge(items[['book_id', '题名', '作者', '一级分类', '二级分类']], on='book_id', how='left')

print("="*80)
print("关键发现1：Test中的书在Train中的复借情况")
print("="*80)

# 统计每个用户在Train中的所有借阅
train_user_books = train.groupby('user_id')['book_id'].apply(set).to_dict()

test_reborrow_stats = []
for user_id in test['user_id'].unique():
    user_test_books = set(test[test['user_id']==user_id]['book_id'])
    user_train_books = train_user_books.get(user_id, set())
    
    # Test中的书有多少是用户在Train中借过的？
    reborrow_books = user_test_books & user_train_books
    reborrow_ratio = len(reborrow_books) / len(user_test_books) if len(user_test_books) > 0 else 0
    
    test_reborrow_stats.append({
        'user_id': user_id,
        'test_books_count': len(user_test_books),
        'reborrow_count': len(reborrow_books),
        'reborrow_ratio': reborrow_ratio
    })

reborrow_df = pd.DataFrame(test_reborrow_stats)
print(f"\nTest中的书是复借的比例统计：")
print(reborrow_df['reborrow_ratio'].describe())
print(f"\n完全复借（100%）的用户数：{(reborrow_df['reborrow_ratio']==1.0).sum()}")
print(f"部分复借（>0%且<100%）的用户数：{((reborrow_df['reborrow_ratio']>0)&(reborrow_df['reborrow_ratio']<1.0)).sum()}")
print(f"完全新书（0%）的用户数：{(reborrow_df['reborrow_ratio']==0.0).sum()}")

print("\n" + "="*80)
print("关键发现2：Test中最后一本书的特征")
print("="*80)

# 为每个用户找出Train中的最后一本书
train['借阅时间'] = pd.to_datetime(train['借阅时间'])
train_sorted = train.sort_values(['user_id', '借阅时间'])
last_books_train = train_sorted.groupby('user_id').tail(1)[['user_id', 'book_id']].rename(columns={'book_id': 'last_book_train'})

# Test中的第一本书（时间最早的）
test['借阅时间'] = pd.to_datetime(test['借阅时间'])
test_sorted = test.sort_values(['user_id', '借阅时间'])
first_books_test = test_sorted.groupby('user_id').head(1)[['user_id', 'book_id']].rename(columns={'book_id': 'first_book_test'})

# 合并分析
comparison = last_books_train.merge(first_books_test, on='user_id', how='inner')
comparison['is_same'] = comparison['last_book_train'] == comparison['first_book_test']
print(f"\nTrain最后一本 == Test第一本的用户数：{comparison['is_same'].sum()} / {len(comparison)}")
print(f"占比：{comparison['is_same'].sum() / len(comparison):.2%}")

print("\n" + "="*80)
print("关键发现3：Test中书籍的时间衰减模式")
print("="*80)

# 分析：距离Train结束时间越近的书，是否更可能在Test中出现？
train_max_time = train.groupby('user_id')['借阅时间'].max().to_dict()

test_time_analysis = []
for user_id in test['user_id'].unique()[:50]:  # 采样50个用户分析
    user_train_max = train_max_time.get(user_id)
    if user_train_max is None:
        continue
    
    user_train = train[train['user_id']==user_id].copy()
    user_train['days_before_split'] = (user_train_max - user_train['借阅时间']).dt.total_seconds() / 86400
    
    user_test_books = set(test[test['user_id']==user_id]['book_id'])
    
    # 统计：最近借的书（7天、30天、90天内）在Test中的命中率
    for days in [7, 30, 90, 180]:
        recent_books = set(user_train[user_train['days_before_split'] <= days]['book_id'])
        if len(recent_books) > 0:
            hit_rate = len(recent_books & user_test_books) / len(recent_books)
            test_time_analysis.append({
                'user_id': user_id,
                'window_days': days,
                'recent_books_count': len(recent_books),
                'hit_rate': hit_rate
            })

if len(test_time_analysis) > 0:
    time_df = pd.DataFrame(test_time_analysis)
    print("\n最近借阅的书在Test中的命中率（按时间窗口）：")
    print(time_df.groupby('window_days')['hit_rate'].mean())

print("\n" + "="*80)
print("关键发现4：Test中高频书籍的特征")
print("="*80)

# 哪些书在Test中被多个用户借阅？
test_book_freq = test['book_id'].value_counts()
top_test_books = test_book_freq.head(20)
print("\nTest中被借阅最多的20本书：")
for book_id, count in top_test_books.items():
    book_info = items[items['book_id']==book_id]
    if len(book_info) > 0:
        title = book_info.iloc[0]['题名'][:30]
        cat1 = book_info.iloc[0]['一级分类']
        print(f"book_id={book_id}, 被{count}个用户借阅, {title}, {cat1}")

# 这些书在Train中的热度如何？
train_book_freq = train['book_id'].value_counts()
print("\n这些Test高频书在Train中的热度：")
for book_id in top_test_books.head(10).index:
    train_freq = train_book_freq.get(book_id, 0)
    test_freq = top_test_books[book_id]
    print(f"book_id={book_id}: Train={train_freq}, Test={test_freq}, 比例={test_freq/train_freq if train_freq>0 else 'N/A'}")

print("\n" + "="*80)
print("关键发现5：用户借阅模式分析")
print("="*80)

# 用户的借阅间隔
user_intervals = []
for user_id in test['user_id'].unique()[:100]:
    user_all = train[train['user_id']==user_id].sort_values('借阅时间')
    if len(user_all) >= 2:
        intervals = user_all['借阅时间'].diff().dt.total_seconds() / 86400
        avg_interval = intervals.mean()
        user_intervals.append(avg_interval)

if len(user_intervals) > 0:
    print(f"\n用户平均借阅间隔（天）：")
    print(f"均值：{np.mean(user_intervals):.1f}")
    print(f"中位数：{np.median(user_intervals):.1f}")

print("\n完成分析！")

