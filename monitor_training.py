"""
实时监控训练进度
提取损失、准确率等关键指标
"""
import re
import os
import glob
from datetime import datetime

def extract_training_metrics(log_file):
    """从日志中提取训练指标"""
    if not os.path.exists(log_file):
        print(f"❌ 日志文件不存在: {log_file}")
        return
    
    with open(log_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print("=" * 60)
    print("📊 训练指标监控")
    print("=" * 60)
    print(f"日志文件: {log_file}")
    print()
    
    # 提取训练参数
    print("🔧 训练参数:")
    params = {
        'Batch Size': r'Batch Size:\s*(\d+)',
        'Learning Rate': r'Learning Rate:\s*([\d.e-]+)',
        'Epochs': r'Epochs:\s*(\d+)',
        'Embedding Size': r'Embedding Size:\s*(\d+)',
    }
    
    for param_name, pattern in params.items():
        match = re.search(pattern, content)
        if match:
            print(f"  {param_name}: {match.group(1)}")
    print()
    
    # 提取每个epoch的损失
    print("📈 训练进度:")
    epoch_pattern = r'Epoch\s+(\d+)/(\d+)'
    loss_pattern = r'Train Loss:\s*([\d.]+).*?Val Loss:\s*([\d.]+)'
    
    epochs = re.findall(epoch_pattern, content)
    losses = re.findall(loss_pattern, content)
    
    if losses:
        print(f"{'Epoch':<8} {'训练损失':<12} {'验证损失':<12} {'状态':<10}")
        print("-" * 50)
        
        best_val_loss = float('inf')
        for i, (train_loss, val_loss) in enumerate(losses[-20:], 1):  # 显示最后20个epoch
            train_loss = float(train_loss)
            val_loss = float(val_loss)
            status = "✅ 最佳" if val_loss < best_val_loss else ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            
            # 只显示真实的epoch编号
            actual_epoch = len(losses) - 20 + i if len(losses) > 20 else i
            print(f"{actual_epoch:<8} {train_loss:<12.4f} {val_loss:<12.4f} {status:<10}")
        
        print()
        print(f"📊 统计:")
        print(f"  总Epoch数: {len(losses)}")
        print(f"  最佳验证损失: {best_val_loss:.4f}")
        print(f"  最终训练损失: {float(losses[-1][0]):.4f}")
        print(f"  最终验证损失: {float(losses[-1][1]):.4f}")
    else:
        print("⚠️  未找到损失数据（训练可能正在进行中）")
    
    print()
    
    # 提取训练总结
    summary_pattern = r'训练总结.*?最终训练损失:\s*([\d.]+).*?最终验证损失:\s*([\d.]+).*?最佳验证损失:\s*([\d.]+)'
    summary = re.search(summary_pattern, content, re.DOTALL)
    
    if summary:
        print("=" * 60)
        print("✅ 训练已完成")
        print("=" * 60)
        print(f"最终训练损失: {summary.group(1)}")
        print(f"最终验证损失: {summary.group(2)}")
        print(f"最佳验证损失: {summary.group(3)}")
    else:
        print("⚠️  训练可能尚未完成")
    
    print("=" * 60)

def monitor_latest():
    """监控最新的训练日志"""
    log_dir = 'logs'
    
    if not os.path.exists(log_dir):
        print("❌ logs 目录不存在")
        print("提示: 请先运行 python train_with_log.py 开始训练")
        return
    
    log_files = glob.glob(os.path.join(log_dir, 'training_*.log'))
    
    if not log_files:
        print("❌ 未找到训练日志文件")
        return
    
    latest_log = max(log_files, key=os.path.getmtime)
    extract_training_metrics(latest_log)

if __name__ == '__main__':
    monitor_latest()
