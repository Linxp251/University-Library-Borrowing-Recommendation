# -*- coding: utf-8 -*-
"""
测试优化功能
验证最后一本书预测器和时序特征提取器
"""

import pandas as pd
import pickle

print("=" * 60)
print("测试深度优化功能")
print("=" * 60)

# 1. 测试加载数据
print("\n1. 加载测试数据...")
try:
    items_df = pd.read_csv('data/item.csv')
    interactions_df = pd.read_csv('inter_merged_enriched.csv')
    print(f"   ✓ items_df: {len(items_df)} 条记录")
    print(f"   ✓ interactions_df: {len(interactions_df)} 条记录")
except Exception as e:
    print(f"   ✗ 加载数据失败: {e}")
    exit(1)

# 2. 构建用户历史
print("\n2. 构建用户历史...")
try:
    user_history = interactions_df.groupby('user_id')['book_id'].apply(list).to_dict()
    print(f"   ✓ 用户数: {len(user_history)}")
except Exception as e:
    print(f"   ✗ 构建用户历史失败: {e}")
    exit(1)

# 3. 测试最后一本书预测器
print("\n3. 测试最后一本书重复借阅预测器...")
try:
    from last_book_predictor import LastBookReBorrowPredictor
    
    predictor = LastBookReBorrowPredictor(items_df, interactions_df, user_history)
    stats = predictor.get_statistics()
    
    print(f"   ✓ 预测器初始化成功")
    print(f"   ✓ 统计信息: {stats}")
    
    # 测试预测
    test_user_ids = list(user_history.keys())[:5]
    print(f"\n   测试前5个用户的预测结果:")
    
    for user_id in test_user_ids:
        predictions = predictor.predict(user_id, top_n=3)
        if predictions:
            print(f"   用户 {user_id}: {len(predictions)} 个预测")
            for book_id, score, reason in predictions:
                print(f"     - 书籍 {book_id}, 得分 {score:.1f}, 原因: {reason}")
        else:
            print(f"   用户 {user_id}: 无预测 (得分未达阈值)")
    
except Exception as e:
    print(f"   ✗ 最后一本书预测器测试失败: {e}")
    import traceback
    traceback.print_exc()

# 4. 测试时序特征提取器
print("\n4. 测试时序特征提取器...")
try:
    from temporal_features import TemporalFeatureExtractor
    
    temporal_extractor = TemporalFeatureExtractor(interactions_df)
    
    print(f"   ✓ 时序特征提取器初始化成功")
    
    # 测试用户时序特征提取
    test_user_id = test_user_ids[0]
    user_features = temporal_extractor.extract_user_temporal_features(test_user_id)
    
    print(f"\n   用户 {test_user_id} 的时序特征:")
    for key, value in user_features.items():
        print(f"     - {key}: {value:.4f}" if isinstance(value, float) else f"     - {key}: {value}")
    
    # 测试图书时序特征提取
    test_book_id = interactions_df['book_id'].iloc[0]
    book_features = temporal_extractor.extract_book_temporal_features(test_book_id)
    
    print(f"\n   图书 {test_book_id} 的时序特征:")
    for key, value in book_features.items():
        print(f"     - {key}: {value:.4f}" if isinstance(value, float) else f"     - {key}: {value}")
    
    # 测试重复借阅概率
    if len(user_history[test_user_id]) > 0:
        test_book_id = user_history[test_user_id][0]
        reborrow_prob = temporal_extractor.calculate_reborrow_probability(test_user_id, test_book_id)
        print(f"\n   用户 {test_user_id} 对图书 {test_book_id} 的重复借阅概率: {reborrow_prob:.4f}")
    
except Exception as e:
    print(f"   ✗ 时序特征提取器测试失败: {e}")
    import traceback
    traceback.print_exc()

# 5. 测试集成
print("\n5. 测试与predict.py的集成...")
try:
    # 检查predict.py是否已修改
    with open('predict.py', 'r', encoding='utf-8') as f:
        content = f.read()
        if 'LastBookReBorrowPredictor' in content:
            print(f"   ✓ predict.py 已集成 LastBookReBorrowPredictor")
        else:
            print(f"   ✗ predict.py 未集成 LastBookReBorrowPredictor")
        
        if 'TemporalFeatureExtractor' in content:
            print(f"   ✓ predict.py 已集成 TemporalFeatureExtractor")
        else:
            print(f"   ✗ predict.py 未集成 TemporalFeatureExtractor")
        
        if 'last_book_predictor=last_book_predictor' in content:
            print(f"   ✓ predict_for_user 函数已传递 last_book_predictor 参数")
        else:
            print(f"   ✗ predict_for_user 函数未传递 last_book_predictor 参数")
        
        if 'temporal_extractor=temporal_extractor' in content:
            print(f"   ✓ predict_for_user 函数已传递 temporal_extractor 参数")
        else:
            print(f"   ✗ predict_for_user 函数未传递 temporal_extractor 参数")
        
except Exception as e:
    print(f"   ✗ 集成测试失败: {e}")

print("\n" + "=" * 60)
print("测试完成！")
print("=" * 60)
print("\n下一步:")
print("  运行 'python predict.py' 生成推荐结果")
print("  结果将保存到 submission.csv")
print("=" * 60)

