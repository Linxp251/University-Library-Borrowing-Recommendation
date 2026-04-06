"""
测试数据同步功能
验证 SyncManager 是否能同时更新 DB 和 CSV
"""
import sys
import io
import os
import pandas as pd
import time

# 修复Windows控制台编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from database.sync_manager import get_sync_manager, SyncManager
from database.db_manager import get_db_manager  # 添加此行

def test_sync_interaction():
    """测试借阅记录同步"""
    print("\n" + "="*60)
    print("测试1：借阅记录同步 (DB + CSV)")
    print("="*60)
    
    sm = get_sync_manager()
    
    # 准备测试数据
    user_id = 999
    book_id = 100
    borrow_time = time.strftime('%Y-%m-%d %H:%M:%S')
    
    print(f"📝 添加借阅记录: 用户{user_id} -> 图书{book_id} ({borrow_time})")
    
    # 执行同步写入
    success = sm.add_interaction(user_id, book_id, borrow_time)
    
    if not success:
        print("❌ 写入操作报告失败")
        # 不直接返回，继续检查可能的部分成功
        
    # 验证1：检查数据库
    print("\n🔍 检查数据库...")
    db = get_db_manager()
    interactions_db = db.get_user_interactions(user_id)
    
    # 查找刚才插入的记录
    found_db = False
    for _, row in interactions_db.iterrows():
        if str(row['borrow_time']) == borrow_time and row['book_id'] == book_id:
            found_db = True
            break
            
    if found_db:
        print("   ✅ 数据库中找到记录")
    else:
        print("   ❌ 数据库中未找到记录")
        
    # 验证2：检查CSV
    print("\n🔍 检查CSV文件...")
    csv_path = os.path.join('processed_data', 'interactions.csv')
    
    if os.path.exists(csv_path):
        # 重新读取整个CSV，不使用tail
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            # 转换列名以便验证（如果包含中文列名）
            column_map = {
                '借阅时间': 'borrow_time',
                '还书时间': 'return_time',
                'user_id': 'user_id', 
                'book_id': 'book_id'
            }
            df = df.rename(columns=column_map)
            
            # 转换为字符串比较，避免类型问题
            if 'book_id' in df.columns:
                df['book_id'] = df['book_id'].astype(str)
            if 'user_id' in df.columns:
                df['user_id'] = df['user_id'].astype(str)
            
            target_time = borrow_time
            # 某些CSV可能只存了日期，或者格式不同，这里做精确匹配尝试
            
            found_csv = False
            if 'borrow_time' in df.columns:
                found_csv = len(df[
                    (df['user_id'] == str(user_id)) & 
                    (df['book_id'] == str(book_id)) & 
                    (df['borrow_time'].astype(str) == target_time)
                ]) > 0
            else:
                print("   ❌ CSV中缺少 borrow_time 列")
                print(f"   现有列: {df.columns.tolist()}")
            
            if found_csv:
                print("   ✅ CSV文件中找到记录")
            else:
                print("   ❌ CSV文件中未找到记录")
                print(f"   (总行数: {len(df)})")
        except Exception as e:
            print(f"   ❌ CSV读取失败: {e}")
            found_csv = False
    else:
        print(f"   ❌ CSV文件不存在: {csv_path}")
        found_csv = False
        
    return found_db and found_csv

def test_sync_interests():
    """测试兴趣同步"""
    print("\n" + "="*60)
    print("测试2：用户兴趣同步 (DB + CSV)")
    print("="*60)
    
    sm = get_sync_manager()
    
    user_id = 888
    # 使用有效的类型 'category'
    interests = [
        {'type': 'category', 'value': 'SyncTest', 'score': 9.9}
    ]
    
    print(f"📝 添加用户兴趣: {interests}")
    sm.save_user_interests(user_id, interests)
    
    # 验证DB
    print("\n🔍 检查数据库...")
    db = get_db_manager()
    db_interests = db.get_user_interests(user_id)
    found_db = len(db_interests[db_interests['interest_value'] == 'SyncTest']) > 0
    print(f"   {'✅' if found_db else '❌'} 数据库验证")
    
    # 验证CSV
    print("\n🔍 检查CSV文件...")
    csv_path = os.path.join('processed_data', 'user_interests.csv')
    found_csv = False
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        found_csv = len(df[(df['user_id'] == user_id) & (df['interest_value'] == 'SyncTest')]) > 0
    print(f"   {'✅' if found_csv else '❌'} CSV验证")
    
    return found_db and found_csv

def main():
    test_sync_interaction()
    test_sync_interests()

if __name__ == '__main__':
    main()
