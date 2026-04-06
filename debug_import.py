import sys
import os

# 添加路径
sys.path.append(os.getcwd())

try:
    import database.sync_manager as sm
    print(f"File: {sm.__file__}")
    print(f"Dir: {dir(sm)}")
except Exception as e:
    print(e)
