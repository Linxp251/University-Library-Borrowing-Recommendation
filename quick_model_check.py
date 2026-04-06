import torch
import os
from datetime import datetime

models = {
    'best_deepfm_model.pth': '最佳DeepFM模型',
    'final_deepfm_model.pth': '最终DeepFM模型',
    'best_multitask_model.pth': '最佳多任务模型',
    'final_multitask_model.pth': '最终多任务模型',
}

print("已训练模型:")
for model_file, desc in models.items():
    if os.path.exists(model_file):
        size = os.path.getsize(model_file) / (1024 * 1024)
        mod_time = datetime.fromtimestamp(os.path.getmtime(model_file))
        print(f"{desc}: {size:.1f}MB, {mod_time.strftime('%Y-%m-%d %H:%M')}")
        
        # 尝试加载
        try:
            ckpt = torch.load(model_file, map_location='cpu')
            if isinstance(ckpt, dict) and 'embedding_size' in ckpt:
                print(f"  - Embedding: {ckpt['embedding_size']}, Hidden: {ckpt.get('hidden_dims', 'N/A')}")
        except:
            pass
