"""
修复所有受影响用户的密码哈希
为user_id 11-1451的所有用户重新生成正确的bcrypt密码哈希
"""
import pymysql
from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# 默认密码（可以修改）
DEFAULT_PASSWORD = "123456"

try:
    conn = pymysql.connect(host='localhost', user='root', password='123456', database='library_recommend')
    cursor = conn.cursor()
    
    # 获取所有需要修复的用户
    cursor.execute('''
        SELECT user_id, username
        FROM users 
        WHERE user_id BETWEEN 11 AND 1451
        AND (password_hash IS NULL OR password_hash = '' 
             OR (password_hash NOT LIKE '$2a$%' 
                 AND password_hash NOT LIKE '$2b$%' 
                 AND password_hash NOT LIKE '$2y$%'))
    ''')
    users_to_fix = cursor.fetchall()
    
    total_users = len(users_to_fix)
    print(f'开始修复 {total_users} 个用户的密码哈希...')
    print('-' * 80)
    
    fixed_count = 0
    for idx, (user_id, username) in enumerate(users_to_fix, 1):
        # 生成新的bcrypt密码哈希
        new_hash = pwd_context.hash(DEFAULT_PASSWORD)
        
        # 更新密码哈希
        cursor.execute('UPDATE users SET password_hash = %s WHERE user_id = %s', (new_hash, user_id))
        
        fixed_count += 1
        
        # 每修复100个用户显示一次进度
        if idx % 100 == 0 or idx == total_users:
            print(f'进度: {idx}/{total_users} ({idx/total_users*100:.1f}%) - 已修复 {fixed_count} 个用户')
    
    # 提交更改
    conn.commit()
    
    print()
    print('✅ 密码哈希修复完成！')
    print(f'✅ 已修复 {fixed_count} 个用户的密码哈希')
    print(f'✅ 这些用户现在可以使用密码 "{DEFAULT_PASSWORD}" 登录')
    
    cursor.close()
    conn.close()
    
except Exception as e:
    print(f'❌ 错误: {e}')
    import traceback
    traceback.print_exc()