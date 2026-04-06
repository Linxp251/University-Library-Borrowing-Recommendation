"""
修复用户密码哈希问题
为user_id 1-10的用户重新生成正确的bcrypt密码哈希
"""
import pymysql
from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# 默认密码（可以修改）
DEFAULT_PASSWORD = "123456"

try:
    conn = pymysql.connect(host='localhost', user='root', password='123456', database='library_recommend')
    cursor = conn.cursor()
    
    # 修复user_id 1-10的密码哈希
    print('开始修复用户密码哈希...')
    print('-' * 80)
    
    for user_id in range(1, 11):
        # 获取用户信息
        cursor.execute('SELECT username FROM users WHERE user_id = %s', (user_id,))
        result = cursor.fetchone()
        
        if not result:
            print(f'用户ID {user_id} 不存在，跳过')
            continue
        
        username = result[0]
        
        # 生成新的bcrypt密码哈希
        new_hash = pwd_context.hash(DEFAULT_PASSWORD)
        
        # 更新密码哈希
        cursor.execute('UPDATE users SET password_hash = %s WHERE user_id = %s', (new_hash, user_id))
        
        print(f'✅ 用户ID: {user_id}, 用户名: {username}, 新密码: {DEFAULT_PASSWORD}')
        print(f'   新哈希: {new_hash[:50]}...')
        print()
    
    # 提交更改
    conn.commit()
    
    print('✅ 密码哈希修复完成！')
    print(f'✅ 已修复 {10} 个用户的密码哈希')
    print(f'✅ 这些用户现在可以使用密码 "{DEFAULT_PASSWORD}" 登录')
    
    cursor.close()
    conn.close()
    
except Exception as e:
    print(f'❌ 错误: {e}')
    import traceback
    traceback.print_exc()