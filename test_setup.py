# -*- coding: utf-8 -*-
"""
环境配置测试脚本
"""

import sys


def test_imports():
    """测试必要的库是否已安装"""
    print("=" * 60)
    print("测试环境配置")
    print("=" * 60)
    
    # 测试基本库
    libraries = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'torch': 'PyTorch',
        'sklearn': 'scikit-learn'
    }
    
    all_ok = True
    
    for module_name, display_name in libraries.items():
        try:
            if module_name == 'sklearn':
                import sklearn
                version = sklearn.__version__
            elif module_name == 'torch':
                import torch
                version = torch.__version__
            elif module_name == 'pandas':
                import pandas
                version = pandas.__version__
            elif module_name == 'numpy':
                import numpy
                version = numpy.__version__
            
            print(f"✓ {display_name:20s} 版本: {version}")
        except ImportError:
            print(f"✗ {display_name:20s} 未安装")
            all_ok = False
    
    print()
    
    # 测试 CUDA
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA 可用: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA 版本: {torch.version.cuda}")
        else:
            print("○ CUDA 不可用（将使用 CPU 训练）")
    except:
        print("○ 无法检测 CUDA")
    
    print()
    
    # 测试模块导入
    print("测试项目模块:")
    modules = [
        'preprocess',
        'model',
        'dataset',
        'train',
        'predict',
        'evaluate'
    ]
    
    for module in modules:
        try:
            __import__(module)
            print(f"✓ {module}.py 可以导入")
        except Exception as e:
            print(f"✗ {module}.py 导入失败: {e}")
            all_ok = False
    
    print()
    print("=" * 60)
    
    if all_ok:
        print("✓ 环境配置正常！可以开始使用。")
    else:
        print("✗ 环境配置有问题，请安装缺失的库。")
        print("\n运行以下命令安装依赖：")
        print("  pip install torch pandas numpy scikit-learn")
    
    print("=" * 60)
    
    return all_ok


def test_data_files():
    """测试数据文件是否存在"""
    import os
    
    print("\n" + "=" * 60)
    print("测试数据文件")
    print("=" * 60)
    
    data_files = [
        'inter_merged_enriched.csv',
        'data/item.csv'
    ]
    
    all_exist = True
    
    for file_path in data_files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"✓ {file_path:40s} ({size:.2f} MB)")
        else:
            print(f"✗ {file_path:40s} 不存在")
            all_exist = False
    
    print("=" * 60)
    
    if all_exist:
        print("✓ 数据文件准备完毕！")
    else:
        print("✗ 请确保数据文件存在于 data/ 目录中。")
    
    print("=" * 60)
    
    return all_exist


def main():
    """主函数"""
    print("\n高校图书馆借阅预测推荐系统 - 环境测试\n")
    
    # 测试导入
    imports_ok = test_imports()
    
    # 测试数据文件
    data_ok = test_data_files()
    
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    if imports_ok and data_ok:
        print("✓ 所有测试通过！系统可以正常运行。")
        print("\n下一步：运行 'python run_all.py' 开始训练")
    else:
        if not imports_ok:
            print("✗ 请先安装必要的 Python 库")
        if not data_ok:
            print("✗ 请确保数据文件存在")
    
    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()

