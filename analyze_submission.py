# -*- coding: utf-8 -*-
"""
分析推荐结果中的新书比例
"""

import pandas as pd

# 读取submission.csv
submission = pd.read_csv('submission.csv')
recommended_books = set(submission['book_id'].unique())
print(f'推荐结果中的书籍总数: {len(recommended_books)}')
print(f'推荐总条数: {len(submission)}')

# 读取item.csv
items = pd.read_csv('data/item.csv')
all_books = set(items['book_id'].unique())
print(f'\nitem.csv中的书籍总数: {len(all_books)}')

# 读取训练集（用于确定哪些书是被借阅过的）
train = pd.read_csv('inter_merged_enriched.csv')
borrowed_books = set(train['book_id'].unique())
print(f'训练集中出现过的书籍: {len(borrowed_books)}')

# 找出新书（只在item中，不在训练集中）
new_books = all_books - borrowed_books
print(f'\n新书总数（只在item.csv中）: {len(new_books)}')

# 统计推荐结果中有多少新书
recommended_new_books = recommended_books & new_books
recommended_old_books = recommended_books - new_books

print(f'\n' + '=' * 60)
print('【推荐结果分析】')
print('=' * 60)
print(f'推荐的新书数量: {len(recommended_new_books)}')
print(f'推荐的旧书数量（曾被借阅过）: {len(recommended_old_books)}')
print(f'新书推荐比例: {len(recommended_new_books)/len(recommended_books)*100:.2f}%')
print(f'旧书推荐比例: {len(recommended_old_books)/len(recommended_books)*100:.2f}%')

# 详细统计
print(f'\n' + '=' * 60)
print('【用户维度分析】')
print('=' * 60)

# 统计有多少用户被推荐了新书
users_with_new_books = submission[submission['book_id'].isin(recommended_new_books)]['user_id'].nunique()
total_users = submission['user_id'].nunique()
print(f'被推荐新书的用户数: {users_with_new_books} / {total_users} ({users_with_new_books/total_users*100:.2f}%)')

# 显示一些推荐的新书示例
if len(recommended_new_books) > 0:
    print(f'\n' + '=' * 60)
    print('【推荐的新书示例】（前20个）')
    print('=' * 60)
    
    new_book_details = []
    for book_id in list(recommended_new_books)[:20]:
        # 找到这本书在submission中被推荐给了哪些用户
        users = submission[submission['book_id'] == book_id]['user_id'].tolist()
        # 获取书籍信息
        book_info = items[items['book_id'] == book_id].iloc[0]
        new_book_details.append({
            'book_id': book_id,
            'title': book_info['题名'][:30] if len(book_info['题名']) > 30 else book_info['题名'],
            'category1': book_info['一级分类'],
            'category2': book_info['二级分类'],
            'user_count': len(users)
        })
    
    for i, detail in enumerate(new_book_details, 1):
        print(f"{i:2d}. ID:{detail['book_id']:5d} | {detail['title']:30s} | {detail['category1']:10s} | 推荐给{detail['user_count']}个用户")

# 显示一些推荐的旧书示例
if len(recommended_old_books) > 0:
    print(f'\n' + '=' * 60)
    print('【推荐的旧书示例】（前10个，历史上被借阅过）')
    print('=' * 60)
    
    old_book_details = []
    for book_id in list(recommended_old_books)[:10]:
        users = submission[submission['book_id'] == book_id]['user_id'].tolist()
        book_info = items[items['book_id'] == book_id].iloc[0]
        # 统计这本书在历史上被借阅的次数
        borrow_count = len(train[train['book_id'] == book_id])
        old_book_details.append({
            'book_id': book_id,
            'title': book_info['题名'][:30] if len(book_info['题名']) > 30 else book_info['题名'],
            'category1': book_info['一级分类'],
            '历史借阅次数': borrow_count,
            'user_count': len(users)
        })
    
    for i, detail in enumerate(old_book_details, 1):
        print(f"{i:2d}. ID:{detail['book_id']:5d} | {detail['title']:30s} | 历史借阅:{detail['历史借阅次数']:3d}次 | 推荐给{detail['user_count']}个用户")

print(f'\n✓ 分析完成！')

