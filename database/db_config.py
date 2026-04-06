"""
数据库配置文件
"""
import os

# MySQL数据库配置
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': int(os.getenv('DB_PORT', 3306)),
    'user': os.getenv('DB_USER', 'root'),
    'password': os.getenv('DB_PASSWORD', '123456'),  # 默认密码，生产环境请使用环境变量
    'database': os.getenv('DB_NAME', 'library_recommend'),
    'charset': 'utf8mb4'
}

# 连接池配置
POOL_CONFIG = {
    'pool_size': 5,
    'max_overflow': 10,
    'pool_timeout': 30,
    'pool_recycle': 3600
}
