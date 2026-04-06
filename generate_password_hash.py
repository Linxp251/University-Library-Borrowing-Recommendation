"""
生成测试账号的密码哈希
"""
from passlib.context import CryptContext

# 创建密码加密上下文
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# 生成密码哈希
admin_password = "admin123"
user_password = "user123"

admin_hash = pwd_context.hash(admin_password)
user_hash = pwd_context.hash(user_password)

print("=" * 60)
print("测试账号密码哈希")
print("=" * 60)
print(f"\n管理员账号:")
print(f"  用户名: admin")
print(f"  密码: {admin_password}")
print(f"  哈希: {admin_hash}")

print(f"\n普通用户账号:")
print(f"  用户名: user001")
print(f"  密码: {user_password}")
print(f"  哈希: {user_hash}")

# 验证哈希是否正确
print("\n" + "=" * 60)
print("验证密码哈希")
print("=" * 60)
print(f"admin123 验证: {pwd_context.verify(admin_password, admin_hash)}")
print(f"user123 验证: {pwd_context.verify(user_password, user_hash)}")

# 生成SQL更新语句
print("\n" + "=" * 60)
print("SQL更新语句")
print("=" * 60)
print(f"""
-- 更新管理员密码
UPDATE users 
SET password_hash = '{admin_hash}'
WHERE username = 'admin';

-- 更新普通用户密码
UPDATE users 
SET password_hash = '{user_hash}'
WHERE username = 'user001';
""")
