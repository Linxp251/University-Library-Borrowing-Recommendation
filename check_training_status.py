"""
检查训练状态和可用日志
"""
import os
import glob
from datetime import datetime

print("=" * 60)
print("🔍 训练状态检查")
print("=" * 60)
print()

# 1. 检查模型文件
print("📦 已保存的模型:")
model_files = {
    'best_deepfm_model.pth': '最佳DeepFM模型',
    'final_deepfm_model.pth': '最终DeepFM模型',
    'best_multitask_model.pth': '最佳多任务模型',
    'final_multitask_model.pth': '最终多任务模型',
}

has_models = False
for model_file, desc in model_files.items():
    if os.path.exists(model_file):
        size = os.path.getsize(model_file) / (1024 * 1024)  # MB
        mod_time = datetime.fromtimestamp(os.path.getmtime(model_file))
        print(f"  ✅ {desc}")
        print(f"      文件: {model_file}")
        print(f"      大小: {size:.2f} MB")
        print(f"      时间: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
        has_models = True

if not has_models:
    print("  ❌ 未找到已训练的模型文件")
    print("  提示: 运行 python train.py 开始训练")

print()

# 2. 检查训练日志
print("📋 训练日志:")
if os.path.exists('logs'):
    log_files = glob.glob('logs/training_*.log')
    if log_files:
        log_files.sort(key=os.path.getmtime, reverse=True)
        print(f"  ✅ 找到 {len(log_files)} 个日志文件")
        print()
        print("  最近3个日志:")
        for log_file in log_files[:3]:
            size = os.path.getsize(log_file) / 1024
            mod_time = datetime.fromtimestamp(os.path.getmtime(log_file))
            print(f"    • {os.path.basename(log_file)}")
            print(f"      大小: {size:.2f} KB | 时间: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        print("  ❌ logs目录为空")
        print("  提示: 运行 python train_with_log.py 开始带日志的训练")
else:
    print("  ❌ 未找到logs目录")
    print("  提示: 运行 python train_with_log.py 自动创建并记录日志")

print()

# 3. 检查其他训练相关文件
print("📊 其他训练文件:")
other_files = {
    'processed_data/train_samples.csv': '训练样本',
    'processed_data/encoders.pkl': '特征编码器',
    'processed_data/norm_params.pkl': '归一化参数',
    'splits/inter_val.csv': '验证集',
}

for file_path, desc in other_files.items():
    if os.path.exists(file_path):
        if file_path.endswith('.csv'):
            import pandas as pd
            try:
                df = pd.read_csv(file_path)
                print(f"  ✅ {desc}: {len(df)} 行")
            except:
                size = os.path.getsize(file_path) / 1024
                print(f"  ✅ {desc}: {size:.2f} KB")
        else:
            size = os.path.getsize(file_path) / 1024
            print(f"  ✅ {desc}: {size:.2f} KB")
    else:
        print(f"  ⚠️  {desc}: 未找到")

print()
print("=" * 60)
print("💡 操作建议:")
print("=" * 60)

if has_models:
    print("✅ 已有训练好的模型，可以:")
    print("   1. 运行 python predict.py 生成预测")
    print("   2. 运行 python evaluate.py 评估模型")
    if os.path.exists('logs') and glob.glob('logs/training_*.log'):
        print("   3. 运行 python monitor_training.py 查看训练历史")
    else:
        print("   3. 如需重新训练，运行 python train_with_log.py（带日志）")
else:
    print("⚠️  尚未训练模型，建议:")
    print("   1. 运行 python train_with_log.py 开始训练（自动记录日志）")
    print("   2. 训练时在另一窗口运行 python monitor_training.py 监控进度")

print("=" * 60)
