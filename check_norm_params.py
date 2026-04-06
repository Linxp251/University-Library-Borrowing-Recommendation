import pickle
import os

# 检查norm_params.pkl文件内容
norm_params_path = 'processed_data/norm_params.pkl'

if os.path.exists(norm_params_path):
    with open(norm_params_path, 'rb') as f:
        norm_params = pickle.load(f)
    
    print(f"norm_params类型: {type(norm_params)}")
    print(f"norm_params键数量: {len(norm_params.keys())}")
    print(f"norm_params键列表: {list(norm_params.keys())}")
    
    # 检查第一个键的内容
    if norm_params:
        first_key = next(iter(norm_params.keys()))
        print(f"\n第一个键 '{first_key}' 的内容:")
        print(f"  类型: {type(norm_params[first_key])}")
        print(f"  值: {norm_params[first_key]}")
    
    # 检查是否所有值都是字典，并且包含'mean'和'std'键
    print(f"\n检查所有值的结构:")
    all_have_mean_std = True
    for key, value in list(norm_params.items())[:5]:  # 只检查前5个
        if isinstance(value, dict) and 'mean' in value and 'std' in value:
            print(f"  ✅ 键 '{key}' 包含 mean 和 std")
            print(f"     mean: {value['mean']}, std: {value['std']}")
        else:
            print(f"  ❌ 键 '{key}' 缺少 mean 或 std")
            all_have_mean_std = False
    
    if all_have_mean_std:
        print(f"\n✅ 所有值都包含 mean 和 std 键")
    else:
        print(f"\n❌ 部分值缺少 mean 或 std 键")
else:
    print("❌ 文件不存在！")