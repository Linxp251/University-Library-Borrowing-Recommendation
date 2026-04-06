"""
查看训练日志工具
显示最新的训练日志或指定的日志文件
"""
import os
import glob
from datetime import datetime

def view_latest_log():
    """查看最新的训练日志"""
    log_dir = 'logs'
    
    if not os.path.exists(log_dir):
        print("❌ logs 目录不存在")
        print("提示: 请先运行 python train_with_log.py 开始训练")
        return
    
    # 查找所有日志文件
    log_files = glob.glob(os.path.join(log_dir, 'training_*.log'))
    
    if not log_files:
        print("❌ 未找到训练日志文件")
        print("提示: 请先运行 python train_with_log.py 开始训练")
        return
    
    # 按修改时间排序，获取最新的
    log_files.sort(key=os.path.getmtime, reverse=True)
    latest_log = log_files[0]
    
    # 获取文件信息
    file_size = os.path.getsize(latest_log)
    mod_time = datetime.fromtimestamp(os.path.getmtime(latest_log))
    
    print("=" * 60)
    print("📋 训练日志查看器")
    print("=" * 60)
    print(f"日志文件: {latest_log}")
    print(f"文件大小: {file_size / 1024:.2f} KB")
    print(f"最后更新: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print()
    
    # 读取并显示日志内容
    with open(latest_log, 'r', encoding='utf-8') as f:
        content = f.read()
        print(content)
    
    print()
    print("=" * 60)
    print(f"✅ 日志显示完毕 (共 {len(content)} 字符)")
    print("=" * 60)

def list_all_logs():
    """列出所有训练日志"""
    log_dir = 'logs'
    
    if not os.path.exists(log_dir):
        print("❌ logs 目录不存在")
        return
    
    log_files = glob.glob(os.path.join(log_dir, 'training_*.log'))
    
    if not log_files:
        print("❌ 未找到训练日志文件")
        return
    
    log_files.sort(key=os.path.getmtime, reverse=True)
    
    print("=" * 60)
    print("📚 所有训练日志")
    print("=" * 60)
    for i, log_file in enumerate(log_files, 1):
        file_size = os.path.getsize(log_file) / 1024
        mod_time = datetime.fromtimestamp(os.path.getmtime(log_file))
        print(f"{i}. {os.path.basename(log_file)}")
        print(f"   大小: {file_size:.2f} KB | 时间: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'list':
            list_all_logs()
        elif sys.argv[1] == 'latest':
            view_latest_log()
        else:
            print("用法:")
            print("  python view_training_log.py latest  # 查看最新日志")
            print("  python view_training_log.py list    # 列出所有日志")
    else:
        # 默认显示最新日志
        view_latest_log()
