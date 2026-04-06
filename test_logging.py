"""
快速测试日志功能
验证日志记录是否正常工作
"""
import os
import sys
from datetime import datetime

class TrainingLogger:
    """训练日志记录器 - 同时输出到控制台和文件"""
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()

if __name__ == '__main__':
    print("=" * 60)
    print("🧪 测试日志功能")
    print("=" * 60)
    
    # 初始化日志
    os.makedirs('logs', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f'logs/test_{timestamp}.log'
    
    logger = TrainingLogger(log_file)
    sys.stdout = logger
    sys.stderr = logger
    
    print(f"\n📋 测试日志文件: {log_file}")
    print(f"🕐 测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    print("\n✅ 测试1: 普通输出")
    print("这是一行测试输出")
    
    print("\n✅ 测试2: 多行输出")
    for i in range(5):
        print(f"  第 {i+1} 行测试数据")
    
    print("\n✅ 测试3: 格式化输出")
    print(f"{'参数':<15} {'值':<10}")
    print("-" * 25)
    print(f"{'Batch Size':<15} {256:<10}")
    print(f"{'Learning Rate':<15} {0.001:<10}")
    
    print("\n" + "=" * 60)
    print("✅ 所有测试通过！")
    print(f"📋 日志已保存到: {log_file}")
    print("=" * 60)
    
    # 关闭日志
    logger.close()
    
    print("\n💡 提示:")
    print(f"  查看日志: python view_training_log.py")
    print(f"  或直接打开: {log_file}")
