import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'rc-backend-api'))

from database.db_manager import get_db_manager
from app.core.security import verify_password

try:
    db = get_db_manager()
    
    with db.get_connection() as conn:
        with conn.cursor() as cursor:
            # 检查user_id 1-1451的密码哈希
            cursor.execute('''
                SELECT user_id, username, password_hash 
                FROM users 
                WHERE user_id BETWEEN 1 AND 1451
                LIMIT 5
            ''')
            results = cursor.fetchall()
            
            print('检查用户密码哈希:')
            print('-' * 80)
            for row in results:
                user_id, username, password_hash = row
                
                # 检查密码哈希是否有效
                try:
                    # 尝试验证一个测试密码
                    is_valid = verify_password('test', password_hash)
                    status = 'valid'
                except Exception as e:
                    status = f'invalid: {str(e)[:50]}'
                
                hash_preview = password_hash[:30] + '...' if password_hash and len(password_hash) > 30 else password_hash
                print(f'用户ID: {user_id}, 用户名: {username}, 状态: {status}')
                print(f'  哈希预览: {hash_preview}')
                print()
                
except Exception as e:
    print(f'错误: {e}')
    import traceback
    traceback.print_exc()
    sys.exit(1)