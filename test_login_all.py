"""
测试所有受影响用户的登录功能
"""
import requests
import json

# 测试不同范围的用户
test_users = [
    {"username": "user0001", "password": "123456"},  # 之前修复的
    {"username": "user0011", "password": "123456"},  # 刚修复的
    {"username": "user0100", "password": "123456"},  # 刚修复的
    {"username": "user0500", "password": "123456"},  # 刚修复的
    {"username": "user1000", "password": "123456"},  # 刚修复的
    {"username": "user1451", "password": "123456"},  # 刚修复的最后一个
]

print("测试登录功能...")
print("-" * 80)

success_count = 0
fail_count = 0

for user in test_users:
    try:
        response = requests.post(
            "http://localhost:8000/api/v1/auth/login",
            json=user,
            timeout=5
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ {user['username']} 登录成功！")
            print(f"   用户ID: {data.get('user', {}).get('id')}")
            print(f"   用户角色: {data.get('user', {}).get('role')}")
            success_count += 1
        else:
            print(f"❌ {user['username']} 登录失败！")
            print(f"   状态码: {response.status_code}")
            print(f"   响应: {response.text[:200]}")
            fail_count += 1
        
        print()
        
    except Exception as e:
        print(f"❌ {user['username']} 测试时出错: {e}")
        fail_count += 1
        print()

print("-" * 80)
print(f"测试结果: 成功 {success_count} 个, 失败 {fail_count} 个")