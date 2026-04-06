"""
检查所有用户密码哈希状态
"""
import pymysql

try:
    conn = pymysql.connect(host='localhost', user='root', password='123456', database='library_recommend')
    cursor = conn.cursor()
    
    # 检查所有用户的密码哈希
    cursor.execute('''
        SELECT user_id, username, password_hash 
        FROM users 
        WHERE user_id BETWEEN 11 AND 1451
        LIMIT 20
    ''')
    results = cursor.fetchall()
    
    print('检查用户密码哈希 (user_id 11-1451):')
    print('-' * 80)
    
    invalid_count = 0
    for row in results:
        user_id, username, password_hash = row
        
        # 检查密码哈希是否有效
        if password_hash:
            if password_hash.startswith('$2a$') or password_hash.startswith('$2b$') or password_hash.startswith('$2y$'):
                status = '有效'
            else:
                status = '无效'
                invalid_count += 1
        else:
            status = '空'
            invalid_count += 1
        
        hash_preview = password_hash[:40] + '...' if password_hash and len(password_hash) > 40 else password_hash
        print(f'用户ID: {user_id}, 用户名: {username}, 状态: {status}')
        print(f'  哈希预览: {hash_preview}')
        print()
    
    # 统计所有无效密码
    cursor.execute('''
        SELECT COUNT(*) as count
        FROM users 
        WHERE user_id BETWEEN 11 AND 1451
        AND (password_hash IS NULL OR password_hash = '' 
             OR (password_hash NOT LIKE '$2a$%' 
                 AND password_hash NOT LIKE '$2b$%' 
                 AND password_hash NOT LIKE '$2y$%'))
    ''')
    invalid_total = cursor.fetchone()[0]
    
    print(f'\n统计结果:')
    print('-' * 80)
    print(f'user_id 11-1451 范围内无效密码哈希总数: {invalid_total}')
    
    cursor.close()
    conn.close()
    
except Exception as e:
    print(f'错误: {e}')
    import traceback
    traceback.print_exc()