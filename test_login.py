"""
测试登录功能
"""
import requests
import json

# 测试用户登录
test_users = [
    {"username": "user0001", "password": "123456"},
    {"username": "user0002", "password": "123456"},
    {"username": "user0005", "password": "123456"},
]

print("测试登录功能...")
print("-" * 80)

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
            print(f"   Token: {data.get('access_token', '')[:50]}...")
        else:
            print(f"❌ {user['username']} 登录失败！")
            print(f"   状态码: {response.status_code}")
            print(f"   响应: {response.text[:200]}")
        
        print()
        
    except Exception as e:
        print(f"❌ {user['username']} 测试时出错: {e}")
        print()