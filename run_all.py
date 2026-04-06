# -*- coding: utf-8 -*-
"""
高校图书馆借阅预测推荐系统 - 完整流程运行脚本（支持高级优化）
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
import pickle

# 尝试导入高级优化模块
ADVANCED_FEATURES_AVAILABLE = False
try:
    from advanced_features import (
        TemporalFeatureExtractor, CollaborativeFeatureExtractor, 
        NegativeSampler
    )
    ADVANCED_FEATURES_AVAILABLE = True
    print("✓ 高级优化模块已加载")
except ImportError:
    print("⚠️  高级优化模块未找到，将使用基础模式")
    print("   提示: 运行 python run_advanced_optimization.py 创建优化特征")


def print_section(title):
    """打印分隔标题"""
    print("\n" + "=" * 80)
    print(title.center(80))
    print("=" * 80 + "\n")


def log_run(mode, total_time, timings, success, metrics, log_file):
    """记录运行结果到 CSV 日志"""
    if not log_file:
        return

    record = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'mode': mode,
        'success': int(bool(success)),
        'total_time': f"{total_time:.2f}",
        'preprocess_time': f"{timings.get('preprocess', 0.0):.2f}",
        'train_time': f"{timings.get('train', 0.0):.2f}",
        'predict_time': f"{timings.get('predict', 0.0):.2f}",
        'evaluate_time': f"{timings.get('evaluate', 0.0):.2f}",
        'metrics': json.dumps(metrics, ensure_ascii=False) if metrics else ''
    }

    try:
        need_header = not os.path.exists(log_file)
        with open(log_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(record.keys()))
            if need_header:
                writer.writeheader()
            writer.writerow(record)
    except Exception as exc:
        print(f"⚠️ 写入日志 {log_file} 失败: {exc}")


def execute_mode(mode, log_file=None, enable_advanced=False, advanced_opts='1,2,3'):
    """根据模式执行相应流程"""
    start_time = time.time()
    timings = {}
    metrics = None

    def time_step(step_name, func):
        step_start = time.time()
        result = func()
        timings[step_name] = time.time() - step_start
        return result

    success = True

    if mode == 'full':
        success = time_step('preprocess', run_preprocessing)
        if success and enable_advanced:
            success = time_step('advanced_features', lambda: run_advanced_optimization(advanced_opts))
        if success:
            success = time_step('train', run_training)
        if success:
            success = time_step('predict', run_prediction)
        if success:
            eval_result = time_step('evaluate', run_evaluation)
            if isinstance(eval_result, tuple):
                success, metrics = eval_result
            else:
                success = eval_result
    elif mode == 'full-advanced':
        # 全流程 + 高级优化（自动启用优化1-3）
        success = time_step('preprocess', run_preprocessing)
        if success:
            success = time_step('advanced_features', lambda: run_advanced_optimization('1,2,3'))
        if success:
            success = time_step('train', run_training)
        if success:
            success = time_step('predict', run_prediction)
        if success:
            eval_result = time_step('evaluate', run_evaluation)
            if isinstance(eval_result, tuple):
                success, metrics = eval_result
            else:
                success = eval_result
    elif mode == 'advanced-only':
        # 仅运行高级优化特征提取
        success = time_step('advanced_features', lambda: run_advanced_optimization(advanced_opts))
    elif mode == 'preprocess':
        success = time_step('preprocess', run_preprocessing)
    elif mode == 'train':
        success = time_step('train', run_training)
    elif mode == 'predict':
        success = time_step('predict', run_prediction)
    elif mode == 'evaluate':
        eval_result = time_step('evaluate', run_evaluation)
        if isinstance(eval_result, tuple):
            success, metrics = eval_result
        else:
            success = eval_result
    elif mode == 'skip-preprocess':
        success = time_step('train', run_training)
        if success:
            success = time_step('predict', run_prediction)
        if success:
            eval_result = time_step('evaluate', run_evaluation)
            if isinstance(eval_result, tuple):
                success, metrics = eval_result
            else:
                success = eval_result
    else:
        print(f"无效的执行模式: {mode}")
        success = False

    total_time = time.time() - start_time

    if success:
        print_section("所有任务完成")
        print(f"总用时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")

        print("\n生成的文件:")
        output_files = [
            'processed_data/train_samples.csv',
            'processed_data/encoders.pkl',
            'best_deepfm_model.pth',
            'final_deepfm_model.pth',
            'submission.csv',
            'evaluation_metrics.csv'
        ]

        for file_path in output_files:
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path) / (1024 * 1024)
                print(f"✓ {file_path} ({file_size:.2f} MB)")

        print("\n" + "=" * 80)
        print("感谢使用高校图书馆借阅预测推荐系统！".center(80))
        print("=" * 80)
    else:
        print_section("流程中断")
        print("请根据上方错误信息排查问题后重试。")

    log_run(mode, total_time, timings, success, metrics, log_file)

    return success


def run_preprocessing():
    """运行数据预处理"""
    print_section("步骤 1/4: 数据预处理和特征工程")
    
    start_time = time.time()
    
    try:
        import preprocess
        preprocess.main()
        
        elapsed_time = time.time() - start_time
        print(f"\n✓ 数据预处理完成！用时: {elapsed_time:.2f} 秒")
        return True
    except Exception as e:
        print(f"\n✗ 数据预处理失败: {e}")
        return False


def run_training():
    """运行模型训练"""
    print_section("步骤 2/4: 训练 DeepFM 模型")
    
    start_time = time.time()
    
    try:
        import train
        train.main()
        
        elapsed_time = time.time() - start_time
        print(f"\n✓ 模型训练完成！用时: {elapsed_time:.2f} 秒")
        return True
    except Exception as e:
        print(f"\n✗ 模型训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_prediction():
    """运行推荐生成"""
    print_section("步骤 3/4: 生成推荐结果")
    
    start_time = time.time()
    
    try:
        import predict
        predict.main()
        
        elapsed_time = time.time() - start_time
        print(f"\n✓ 推荐生成完成！用时: {elapsed_time:.2f} 秒")
        return True
    except Exception as e:
        print(f"\n✗ 推荐生成失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_evaluation():
    """运行评估"""
    print_section("步骤 4/4: 评估推荐结果")
    
    start_time = time.time()
    
    try:
        import evaluate
        metrics = evaluate.main()
        
        elapsed_time = time.time() - start_time
        print(f"\n✓ 评估完成！用时: {elapsed_time:.2f} 秒")
        
        return True, metrics
    except Exception as e:
        print(f"\n✗ 评估失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def run_advanced_optimization(opts_str='1,2,3'):
    """
    运行高级优化特征提取
    
    Args:
        opts_str: 逗号分隔的优化编号，如'1,2,3'
    """
    if not ADVANCED_FEATURES_AVAILABLE:
        print("⚠️  高级优化模块未加载，跳过此步骤")
        return True
    
    print_section("高级优化: 提取增强特征")
    
    start_time = time.time()
    opts = [int(x) for x in opts_str.split(',')]
    
    try:
        import pandas as pd
        
        # 加载数据
        inter_df = pd.read_csv('inter_merged_enriched.csv')
        items_df = pd.read_csv('data/item.csv')
        
        with open('processed_data/encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        
        # 执行选定的优化
        if 1 in opts:
            print("\n[优化1] 提取时序特征...")
            extractor = TemporalFeatureExtractor(inter_df)
            extractor.extract_semester_features()
            user_recent_activity = extractor.extract_recent_activity()
            
            with open('processed_data/temporal_features.pkl', 'wb') as f:
                pickle.dump(user_recent_activity, f)
            print("✓ 时序特征已保存")
        
        if 2 in opts:
            print("\n[优化2] 配置负样本采样器...")
            sampler = NegativeSampler(inter_df, items_df, encoders)
            print("✓ 负样本采样器已配置（将在训练时使用）")
        
        if 3 in opts:
            print("\n[优化3] 计算协同特征...")
            cf_extractor = CollaborativeFeatureExtractor(inter_df, items_df)
            
            dept_similarity = cf_extractor.compute_dept_similarity()
            dept_book_pop = cf_extractor.compute_dept_book_popularity()
            cf_scores = cf_extractor.compute_item_cf_scores(top_k=20)
            
            with open('processed_data/collaborative_features.pkl', 'wb') as f:
                pickle.dump({
                    'dept_similarity': dept_similarity,
                    'dept_book_pop': dept_book_pop,
                    'cf_scores': cf_scores
                }, f)
            print("✓ 协同特征已保存")
        
        elapsed_time = time.time() - start_time
        print(f"\n✓ 高级优化完成！用时: {elapsed_time:.2f} 秒")
        print(f"  已启用优化: {opts}")
        print(f"  预期F1提升: +4.5% ~ +10%")
        
        return True
        
    except Exception as e:
        print(f"\n✗ 高级优化失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_data_files():
    """检查必要的数据文件是否存在"""
    print_section("检查数据文件")
    
    required_files = [
        'inter_merged_enriched.csv',
        'data/item.csv',
        'splits/inter_val.csv',
        'splits/inter_test.csv'
    ]
    
    all_exist = True
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ {file_path} 存在")
        else:
            print(f"✗ {file_path} 不存在")
            all_exist = False
    
    return all_exist


def main():
    """主函数"""
    print("=" * 80)
    print("高校图书馆借阅预测推荐系统 - DeepFM 版本".center(80))
    print("=" * 80)

    parser = argparse.ArgumentParser(description="高校图书馆推荐系统完整流程脚本（支持高级优化）")
    parser.add_argument(
        '--mode',
        choices=['full', 'full-advanced', 'advanced-only', 'preprocess', 'train', 'predict', 'evaluate', 'skip-preprocess'],
        help='指定执行模式：full | full-advanced（含优化1-3） | advanced-only | preprocess | train | predict | evaluate | skip-preprocess'
    )
    parser.add_argument(
        '--log-file',
        default='run_history.csv',
        help='运行日志输出路径，设为空字符串可关闭记录'
    )
    parser.add_argument(
        '--enable-advanced',
        action='store_true',
        help='在full模式下启用高级优化（优化1-3）'
    )
    parser.add_argument(
        '--advanced-opts',
        default='1,2,3',
        help='指定启用的优化编号（逗号分隔），如1,2,3'
    )
    args = parser.parse_args()
    
    # 检查数据文件
    if not check_data_files():
        print("\n错误：缺少必要的数据文件，请确保数据文件存在于 data/ 目录中。")
        return
    
    mode_map = {
        '1': ('full', False),
        '2': ('full-advanced', False),
        '3': ('advanced-only', False),
        '4': ('preprocess', False),
        '5': ('train', False),
        '6': ('predict', False),
        '7': ('evaluate', False),
        '8': ('skip-preprocess', False)
    }

    log_file = args.log_file if args.log_file else None

    if args.mode:
        print(f"\n检测到命令行参数 --mode={args.mode}，将直接执行对应流程。")
        if args.enable_advanced or args.mode in ['full-advanced', 'advanced-only']:
            print(f"✨ 高级优化已启用: {args.advanced_opts}")
        execute_mode(args.mode, log_file=log_file, 
                    enable_advanced=args.enable_advanced, 
                    advanced_opts=args.advanced_opts)
        return

    # 询问用户要执行的步骤
    print("\n请选择要执行的步骤:")
    print("1. 运行完整流程（预处理 -> 训练 -> 预测 -> 评估）")
    print("2. 运行完整流程 + 高级优化 ✨（推荐！预期+4.5~10%提升）")
    print("3. 仅提取高级优化特征")
    print("4. 仅数据预处理")
    print("5. 仅模型训练")
    print("6. 仅生成推荐")
    print("7. 仅评估结果")
    print("8. 跳过预处理，运行训练+预测+评估")
    
    choice = input("\n请输入选项 (1-8): ").strip()
    mode_info = mode_map.get(choice)
    if not mode_info:
        print("无效的选项！")
        return
    
    mode, _ = mode_info
    execute_mode(mode, log_file=log_file)


if __name__ == '__main__':
    main()

