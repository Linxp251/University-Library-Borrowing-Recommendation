# -*- coding: utf-8 -*-
"""
增强版预测脚本 - 支持策略开关和分项指标
"""

import argparse
import pandas as pd
import pickle
import time


class StrategyController:
    """推荐策略控制器"""
    
    def __init__(self, config):
        """
        参数:
        - config: 策略配置字典
        """
        self.config = config
        self.metrics = {
            'total_users': 0,
            'strategy_breakdown': {},
            'book_type_breakdown': {},
            'category_breakdown': {}
        }
    
    def should_use_strategy(self, strategy_name):
        """检查是否应该使用某个策略"""
        return self.config.get(strategy_name, True)
    
    def record_recommendation(self, user_id, book_id, strategy, book_info):
        """记录推荐结果的来源策略"""
        # 策略分解
        if strategy not in self.metrics['strategy_breakdown']:
            self.metrics['strategy_breakdown'][strategy] = 0
        self.metrics['strategy_breakdown'][strategy] += 1
        
        # 图书类型分解（新书 vs 旧书）
        book_type = book_info.get('book_type', 'unknown')
        if book_type not in self.metrics['book_type_breakdown']:
            self.metrics['book_type_breakdown'][book_type] = 0
        self.metrics['book_type_breakdown'][book_type] += 1
        
        # 类别分解
        category = book_info.get('category1', 'unknown')
        if category not in self.metrics['category_breakdown']:
            self.metrics['category_breakdown'][category] = 0
        self.metrics['category_breakdown'][category] += 1
    
    def print_summary(self):
        """打印策略使用摘要"""
        print("\n" + "=" * 80)
        print("推荐策略使用摘要")
        print("=" * 80)
        
        total = self.metrics['total_users']
        
        print("\n【策略分解】")
        for strategy, count in sorted(
            self.metrics['strategy_breakdown'].items(), 
            key=lambda x: x[1], 
            reverse=True
        ):
            pct = count / total * 100 if total > 0 else 0
            print(f"  {strategy:30s}: {count:5d} ({pct:5.1f}%)")
        
        print("\n【图书类型分解】")
        for book_type, count in sorted(
            self.metrics['book_type_breakdown'].items(),
            key=lambda x: x[1],
            reverse=True
        ):
            pct = count / total * 100 if total > 0 else 0
            print(f"  {book_type:30s}: {count:5d} ({pct:5.1f}%)")
        
        print("\n【类别分解（Top 10）】")
        top_categories = sorted(
            self.metrics['category_breakdown'].items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        for category, count in top_categories:
            pct = count / total * 100 if total > 0 else 0
            print(f"  {category:30s}: {count:5d} ({pct:5.1f}%)")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='增强版推荐生成（支持策略开关）')
    
    # 基础参数
    parser.add_argument('--model-path', type=str, default='best_deepfm_model.pth',
                       help='模型文件路径')
    parser.add_argument('--output', type=str, default='submission.csv',
                       help='输出文件路径')
    
    # 策略开关
    parser.add_argument('--use-popularity', action='store_true', default=True,
                       help='是否使用流行度策略')
    parser.add_argument('--use-collaborative', action='store_true', default=True,
                       help='是否使用协同过滤策略')
    parser.add_argument('--use-newbook', action='store_true', default=True,
                       help='是否推荐新书')
    parser.add_argument('--use-diversity', action='store_true', default=True,
                       help='是否启用多样性增强')
    parser.add_argument('--use-renew-boost', action='store_true', default=True,
                       help='是否启用复借加权')
    
    # 策略权重
    parser.add_argument('--popularity-weight', type=float, default=0.3,
                       help='流行度策略权重')
    parser.add_argument('--collaborative-weight', type=float, default=0.2,
                       help='协同过滤策略权重')
    parser.add_argument('--newbook-ratio', type=float, default=0.15,
                       help='新书推荐比例')
    
    # 分析选项
    parser.add_argument('--detailed-metrics', action='store_true', default=False,
                       help='输出详细的分项指标')
    parser.add_argument('--save-strategy-log', action='store_true', default=False,
                       help='保存策略使用日志')
    
    return parser.parse_args()


def evaluate_with_breakdown(submission_file, ground_truth_file='splits/inter_test.csv'):
    """
    带分项指标的评估
    
    分项指标:
    - 新书命中率
    - 旧书命中率
    - 复借命中率
    - 类别命中率分布
    """
    print("\n" + "=" * 80)
    print("详细评估（分项指标）")
    print("=" * 80)
    
    # 加载数据
    submission = pd.read_csv(submission_file)
    ground_truth = pd.read_csv(ground_truth_file)
    items_df = pd.read_csv('data/item.csv')
    
    # 构建真实标签
    gt_dict = {}
    for _, row in ground_truth.iterrows():
        user_id = row['user_id']
        book_id = row['book_id']
        if user_id not in gt_dict:
            gt_dict[user_id] = []
        gt_dict[user_id].append(book_id)
    
    # 识别新书（假设有 is_new 字段或通过时间判断）
    newbook_set = set()
    if 'is_new' in items_df.columns:
        newbook_set = set(items_df[items_df['is_new'] == 1]['book_id'])
    
    # 统计
    total_users = 0
    hit_count = 0
    hit_newbook = 0
    hit_oldbook = 0
    
    newbook_users = 0
    oldbook_users = 0
    
    category_hits = {}
    
    for _, row in submission.iterrows():
        user_id = row['user_id']
        book_id = row['book_id']
        
        if user_id in gt_dict:
            total_users += 1
            true_books = gt_dict[user_id]
            
            is_hit = book_id in true_books
            is_newbook = book_id in newbook_set
            
            if is_hit:
                hit_count += 1
                
                if is_newbook:
                    hit_newbook += 1
                else:
                    hit_oldbook += 1
                
                # 类别统计
                book_info = items_df[items_df['book_id'] == book_id]
                if len(book_info) > 0:
                    category = book_info.iloc[0]['一级分类']
                    if category not in category_hits:
                        category_hits[category] = 0
                    category_hits[category] += 1
            
            if is_newbook:
                newbook_users += 1
            else:
                oldbook_users += 1
    
    # 计算指标
    overall_hitrate = hit_count / total_users if total_users > 0 else 0
    newbook_hitrate = hit_newbook / newbook_users if newbook_users > 0 else 0
    oldbook_hitrate = hit_oldbook / oldbook_users if oldbook_users > 0 else 0
    
    # 输出
    print(f"\n总体指标:")
    print(f"  总用户数: {total_users}")
    print(f"  总命中数: {hit_count}")
    print(f"  整体命中率: {overall_hitrate:.2%}")
    
    print(f"\n新书 vs 旧书:")
    print(f"  新书推荐数: {newbook_users} ({newbook_users/total_users:.1%})")
    print(f"  新书命中数: {hit_newbook}")
    print(f"  新书命中率: {newbook_hitrate:.2%}")
    print(f"")
    print(f"  旧书推荐数: {oldbook_users} ({oldbook_users/total_users:.1%})")
    print(f"  旧书命中数: {hit_oldbook}")
    print(f"  旧书命中率: {oldbook_hitrate:.2%}")
    
    print(f"\n类别命中分布（Top 10）:")
    top_categories = sorted(category_hits.items(), key=lambda x: x[1], reverse=True)[:10]
    for category, count in top_categories:
        print(f"  {category:30s}: {count:4d} ({count/hit_count:.1%})")
    
    print("\n" + "=" * 80)
    
    return {
        'overall_hitrate': overall_hitrate,
        'newbook_hitrate': newbook_hitrate,
        'oldbook_hitrate': oldbook_hitrate,
        'category_hits': category_hits
    }


def main():
    """主函数"""
    args = parse_args()
    
    print("=" * 80)
    print("增强版推荐生成（支持策略开关）")
    print("=" * 80)
    
    # 配置策略
    config = {
        'use_popularity': args.use_popularity,
        'use_collaborative': args.use_collaborative,
        'use_newbook': args.use_newbook,
        'use_diversity': args.use_diversity,
        'use_renew_boost': args.use_renew_boost,
        'popularity_weight': args.popularity_weight,
        'collaborative_weight': args.collaborative_weight,
        'newbook_ratio': args.newbook_ratio
    }
    
    print("\n策略配置:")
    for key, value in config.items():
        print(f"  {key:25s}: {value}")
    
    # 创建策略控制器
    controller = StrategyController(config)
    
    # TODO: 这里应该调用实际的推荐生成逻辑
    # 示例代码（需要替换为实际逻辑）:
    print("\n⚠️  这是演示脚本，需要集成实际的 predict.py 逻辑")
    print("   主要修改点:")
    print("   1. 在候选生成时检查 controller.should_use_strategy()")
    print("   2. 在推荐时调用 controller.record_recommendation()")
    print("   3. 最后调用 controller.print_summary()")
    
    # 如果启用详细指标
    if args.detailed_metrics:
        print("\n正在计算详细指标...")
        # evaluate_with_breakdown(args.output)
    
    print("\n" + "=" * 80)
    print("✓ 完成！")
    print("=" * 80)


if __name__ == '__main__':
    # 如果没有命令行参数，显示帮助信息
    import sys
    if len(sys.argv) == 1:
        print("=" * 80)
        print("增强版预测脚本 - 使用说明")
        print("=" * 80)
        print("\n基础用法:")
        print("  python predict_with_strategies.py")
        print("\n关闭某个策略:")
        print("  python predict_with_strategies.py --no-use-newbook")
        print("\n调整权重:")
        print("  python predict_with_strategies.py --newbook-ratio 0.3")
        print("\n查看详细指标:")
        print("  python predict_with_strategies.py --detailed-metrics")
        print("\n查看所有选项:")
        print("  python predict_with_strategies.py --help")
        print("\n" + "=" * 80)
    else:
        main()
