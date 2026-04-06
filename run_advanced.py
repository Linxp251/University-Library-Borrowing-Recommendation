# -*- coding: utf-8 -*-
"""
高级推荐系统 - 一键运行脚本
整合所有高级功能
"""

import os
import sys


def print_menu():
    """打印菜单"""
    print("\n" + "=" * 60)
    print("高级图书推荐系统")
    print("=" * 60)
    print("\n请选择要执行的操作：")
    print()
    print("【数据预处理】")
    print("  1. 基础预处理（原版）")
    print("  2. 高级预处理（含文本特征）✨")
    print("  3. 仅提取文本特征")
    print()
    print("【模型训练】")
    print("  4. 训练单任务DeepFM（原版）")
    print("  5. 训练多任务DeepFM（高级）✨")
    print()
    print("【生成推荐】")
    print("  6. 生成推荐（原版）")
    print("  7. 生成推荐（高级，含Re-ranking）✨")
    print()
    print("【评估与分析】")
    print("  8. 评估推荐结果")
    print("  9. 分析推荐策略分布")
    print()
    print("【在线学习】")
    print("  10. 增量更新（新数据）✨")
    print()
    print("【一键运行】")
    print("  11. 完整流程（基础版）")
    print("  12. 完整流程（高级版）✨")
    print()
    print("  0. 退出")
    print()


def run_basic_preprocess():
    """运行基础预处理"""
    print("\n执行：基础数据预处理（带详细进度条）")
    print("-" * 60)
    print("预处理步骤：")
    print("  ✓ 数据加载与清洗")
    print("  ✓ 用户行为分析（多样性、间隔统计等）")
    print("  ✓ 图书统计特征（流行度趋势等）")
    print("  ✓ 构建图书相似度矩阵")
    print("  ✓ 生成训练样本（正样本+负样本+新书伪样本）")
    print()
    os.system("python preprocess.py")


def run_advanced_preprocess():
    """运行高级预处理"""
    print("\n执行：高级数据预处理（含文本特征，带详细进度条）")
    print("-" * 60)
    print("高级预处理步骤：")
    print("  ✓ 基础预处理（用户行为、图书统计等）")
    print("  ✓ 文本特征提取（TF-IDF + Sentence Embedding）")
    print("  ✓ 文本语料构建（题名、作者、分类等）")
    print()
    os.system("python preprocess_advanced.py")


def run_text_features_only():
    """仅提取文本特征"""
    print("\n执行：提取文本特征")
    print("-" * 60)
    os.system("python text_features.py")


def run_basic_train():
    """训练基础模型"""
    print("\n执行：训练单任务DeepFM模型")
    print("-" * 60)
    os.system("python train.py")


def run_advanced_train():
    """训练高级模型"""
    print("\n执行：训练多任务DeepFM模型")
    print("-" * 60)
    print("⚠️  注意：多任务模型训练脚本需要单独实现")
    print("请参考 '高级系统使用指南.md' 中的train_multitask.py框架")
    input("\n按回车键继续...")


def run_basic_predict():
    """生成基础推荐"""
    print("\n执行：生成推荐（基础版）")
    print("-" * 60)
    os.system("python predict.py")


def run_advanced_predict():
    """生成高级推荐"""
    print("\n执行：生成推荐（高级版，含Re-ranking）")
    print("-" * 60)
    print("⚠️  注意：高级预测脚本需要单独实现")
    print("请参考 '高级系统使用指南.md' 中的predict_advanced.py框架")
    input("\n按回车键继续...")


def run_evaluate():
    """评估结果"""
    print("\n执行：评估推荐结果")
    print("-" * 60)
    os.system("python evaluate.py")


def run_analyze_strategy():
    """分析推荐策略"""
    print("\n执行：分析推荐策略分布")
    print("-" * 60)
    
    import pandas as pd
    
    try:
        strategy_df = pd.read_csv('submission_strategy.csv')
        print("\n推荐策略分布：")
        print(strategy_df['source'].value_counts())
        
        # 计算新书占比
        if 'newbook' in strategy_df['source'].values:
            newbook_ratio = (strategy_df['source'] == 'newbook').sum() / len(strategy_df)
            print(f"\n新书推荐占比: {newbook_ratio * 100:.2f}%")
        
    except FileNotFoundError:
        print("⚠️  未找到 submission_strategy.csv 文件")
        print("请先运行预测生成推荐结果")
    except Exception as e:
        print(f"⚠️  分析失败: {e}")
    
    input("\n按回车键继续...")


def run_online_update():
    """在线学习更新"""
    print("\n执行：在线学习增量更新")
    print("-" * 60)
    
    new_data_path = input("请输入新交互数据文件路径（或按回车跳过）: ").strip()
    
    if not new_data_path:
        print("⚠️  未提供新数据路径，跳过更新")
        input("\n按回车键继续...")
        return
    
    if not os.path.exists(new_data_path):
        print(f"⚠️  文件不存在: {new_data_path}")
        input("\n按回车键继续...")
        return
    
    try:
        from online_learning import OnlineLearningManager
        
        manager = OnlineLearningManager()
        updated_encoders, _ = manager.run_incremental_update(
            new_data_path,
            model=None,
            fine_tune=False,
            save_updates=True
        )
        
        print("\n✓ 增量更新完成")
        
    except Exception as e:
        print(f"⚠️  更新失败: {e}")
    
    input("\n按回车键继续...")


def run_full_pipeline_basic():
    """完整流程（基础版）"""
    print("\n执行：完整流程（基础版）")
    print("-" * 60)
    
    print("\n【步骤1/4】数据预处理...")
    run_basic_preprocess()
    
    print("\n【步骤2/4】模型训练...")
    run_basic_train()
    
    print("\n【步骤3/4】生成推荐...")
    run_basic_predict()
    
    print("\n【步骤4/4】评估结果...")
    run_evaluate()
    
    print("\n" + "=" * 60)
    print("完整流程执行完毕！")
    print("=" * 60)
    input("\n按回车键继续...")


def run_full_pipeline_advanced():
    """完整流程（高级版）"""
    print("\n执行：完整流程（高级版）")
    print("-" * 60)
    
    print("\n【步骤1/4】高级数据预处理（含文本特征）...")
    run_advanced_preprocess()
    
    print("\n【步骤2/4】训练多任务模型...")
    print("⚠️  需要实现 train_multitask.py")
    
    print("\n【步骤3/4】生成高级推荐...")
    print("⚠️  需要实现 predict_advanced.py")
    
    print("\n【步骤4/4】评估结果...")
    print("（使用基础评估）")
    run_evaluate()
    
    print("\n" + "=" * 60)
    print("高级流程部分完成！")
    print("=" * 60)
    print("\n注意：多任务训练和高级预测需要单独实现")
    print("请参考 '高级系统使用指南.md'")
    input("\n按回车键继续...")


def main():
    """主函数"""
    while True:
        print_menu()
        
        choice = input("请输入选项编号: ").strip()
        
        if choice == '0':
            print("\n感谢使用！再见！")
            break
        
        elif choice == '1':
            run_basic_preprocess()
        
        elif choice == '2':
            run_advanced_preprocess()
        
        elif choice == '3':
            run_text_features_only()
        
        elif choice == '4':
            run_basic_train()
        
        elif choice == '5':
            run_advanced_train()
        
        elif choice == '6':
            run_basic_predict()
        
        elif choice == '7':
            run_advanced_predict()
        
        elif choice == '8':
            run_evaluate()
        
        elif choice == '9':
            run_analyze_strategy()
        
        elif choice == '10':
            run_online_update()
        
        elif choice == '11':
            run_full_pipeline_basic()
        
        elif choice == '12':
            run_full_pipeline_advanced()
        
        else:
            print("\n⚠️  无效选项，请重新输入")
            input("\n按回车键继续...")


if __name__ == '__main__':
    main()

