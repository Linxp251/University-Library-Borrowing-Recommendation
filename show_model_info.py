"""
显示已训练模型的信息
"""
import torch
import os
from datetime import datetime

def show_model_info(model_path):
    """显示单个模型的详细信息"""
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    print(f"\n📦 {model_path}")
    print("-" * 60)
    
    # 文件信息
    size = os.path.getsize(model_path) / (1024 * 1024)
    mod_time = datetime.fromtimestamp(os.path.getmtime(model_path))
    print(f"文件大小: {size:.2f} MB")
    print(f"训练时间: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 加载模型查看内部信息
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        
        if isinstance(checkpoint, dict):
            print("\n模型配置:")
            if 'feature_sizes' in checkpoint:
                print(f"  特征维度: {checkpoint['feature_sizes']}")
            if 'embedding_size' in checkpoint:
                print(f"  Embedding大小: {checkpoint['embedding_size']}")
            if 'hidden_dims' in checkpoint:
                print(f"  隐藏层: {checkpoint['hidden_dims']}")
            if 'categorical_features' in checkpoint:
                print(f"  类别特征数: {len(checkpoint['categorical_features'])}")
            if 'continuous_features' in checkpoint:
                print(f"  连续特征数: {len(checkpoint['continuous_features'])}")
                print(f"  连续特征: {checkpoint['continuous_features']}")
            
            # 统计模型参数量
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                total_params = sum(p.numel() for p in state_dict.values())
                print(f"\n模型参数量: {total_params:,} ({total_params/1e6:.2f}M)")
        else:
            # 旧版本格式
            total_params = sum(p.numel() for p in checkpoint.values() if hasattr(p, 'numel'))
            print(f"模型参数量: {total_params:,} ({total_params/1e6:.2f}M)")
            
    except Exception as e:
        print(f"⚠️  无法读取模型详情: {e}")

def main():
    print("=" * 60)
    print("🔍 已训练模型信息")
    print("=" * 60)
    
    models = [
        ('best_deepfm_model.pth', '最佳DeepFM模型（验证集最优）'),
        ('final_deepfm_model.pth', '最终DeepFM模型（训练完成）'),
        ('best_multitask_model.pth', '最佳多任务模型（验证集最优）'),
        ('final_multitask_model.pth', '最终多任务模型（训练完成）'),
    ]
    
    found_models = 0
    for model_file, description in models:
        if os.path.exists(model_file):
            print(f"\n✅ {description}")
            show_model_info(model_file)
            found_models += 1
    
    if found_models == 0:
        print("\n❌ 未找到已训练的模型")
        print("运行 python train.py 开始训练")
    else:
        print("\n" + "=" * 60)
        print(f"✅ 找到 {found_models} 个训练好的模型")
        print("=" * 60)
        print("\n💡 后续操作:")
        print("  1. python predict.py - 使用模型生成预测")
        print("  2. python evaluate.py - 评估模型性能")
        print("  3. python train_with_log.py - 重新训练（带日志记录）")

if __name__ == '__main__':
    main()
