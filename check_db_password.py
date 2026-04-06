import pymysql

try:
    conn = pymysql.connect(host='localhost', user='root', password='123456', database='library_recommend')
    cursor = conn.cursor()
    
    # 检查user_id 1-1451的密码哈希
    cursor.execute('''
        SELECT user_id, username, password_hash 
        FROM users 
        WHERE user_id BETWEEN 1 AND 1451
        LIMIT 10
    ''')
    results = cursor.fetchall()
    
    print('检查用户密码哈希:')
    print('-' * 80)
    for row in results:
        user_id, username, password_hash = row
        
        # 检查密码哈希是否有效
        if password_hash:
            if password_hash.startswith('$2a$') or password_hash.startswith('$2b$') or password_hash.startswith('$2y$'):
                status = '有效'
            else:
                status = '无效'
        else:
            status = '空'
        
        hash_preview = password_hash[:40] + '...' if password_hash and len(password_hash) > 40 else password_hash
        print(f'用户ID: {user_id}, 用户名: {username}, 状态: {status}')
        print(f'  哈希预览: {hash_preview}')
        print()
    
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
    
    cursor.close()
    conn.close()
    
except Exception as e:
    print(f'错误: {e}')
    import traceback
    traceback.print_exc()