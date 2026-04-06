"""
模型训练日志记录工具
运行训练时自动记录所有日志到文件
"""
import sys
import os
from datetime import datetime
import subprocess

class Logger:
    """同时输出到控制台和文件的日志记录器"""
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # 实时写入文件
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()

if __name__ == '__main__':
    # 创建日志目录
    os.makedirs('logs', exist_ok=True)
    
    # 生成日志文件名（带时间戳）
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f'logs/training_{timestamp}.log'
    
    print(f"🔥 开始训练，日志将保存到: {log_file}")
    print("=" * 60)
    
    # 重定向输出到日志文件
    sys.stdout = Logger(log_file)
    sys.stderr = sys.stdout
    
    # 执行训练脚本
    print(f"训练开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # 导入并运行训练
    from train import main
    main()
    
    print("=" * 60)
    print(f"训练结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"完整日志已保存到: {log_file}")
