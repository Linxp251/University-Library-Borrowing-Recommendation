"""
检查用户密码哈希问题
"""
import sys
import os

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'rc-backend-api'))

from database.db_manager import get_db_manager

try:
    db = get_db_manager()
    
    # 检查user_id 1-1451的密码哈希
    with db.get_connection() as conn:
        with conn.cursor() as cursor:
            # 检查密码哈希格式
            cursor.execute('''
                SELECT user_id, username, password_hash, 
                       CASE 
                           WHEN password_hash IS NULL OR password_hash = '' THEN 'empty'
                           WHEN password_hash LIKE '%%2a%%' OR password_hash LIKE '%%2b%%' OR password_hash LIKE '%%2y%%' THEN 'valid_bcrypt'
                           ELSE 'invalid'
                       END as hash_status
                FROM users 
                WHERE user_id BETWEEN 1 AND 1451
                LIMIT 10
            ''')
            results = cursor.fetchall()
            
            print(f'检查了 {len(results)} 个用户的密码哈希状态:')
            print('-' * 80)
            for row in results:
                user_id, username, password_hash, hash_status = row
                hash_preview = password_hash[:20] + '...' if password_hash and len(password_hash) > 20 else password_hash
                print(f'用户ID: {user_id}, 用户名: {username}, 状态: {hash_status}, 哈希预览: {hash_preview}')
                
            # 统计各种状态
            cursor.execute('''
                SELECT 
                    CASE 
                        WHEN password_hash IS NULL OR password_hash = '' THEN 'empty'
                        WHEN password_hash LIKE '%%2a%%' OR password_hash LIKE '%%2b%%' OR password_hash LIKE '%%2y%%' THEN 'valid_bcrypt'
                        ELSE 'invalid'
                    END as hash_status,
                    COUNT(*) as count
                FROM users 
                WHERE user_id BETWEEN 1 AND 1451
                GROUP BY hash_status
            ''')
            stats = cursor.fetchall()
            
            print('\n密码哈希状态统计:')
            print('-' * 80)
            for status, count in stats:
                print(f'{status}: {count} 个用户')
                
except Exception as e:
    print(f'错误: {e}')
    sys.exit(1)