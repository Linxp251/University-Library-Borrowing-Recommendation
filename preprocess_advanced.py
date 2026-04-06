# -*- coding: utf-8 -*-
"""
高级数据预处理 - 整合文本特征
在原有预处理基础上增加文本特征提取
"""

import sys
import os

# 导入原有预处理模块
from preprocess import DataPreprocessor

# 导入文本特征模块
from text_features import TextFeatureExtractor


def main():
    """主函数 - 执行完整的高级预处理"""
    print("=" * 60)
    print("高级数据预处理 - 包含文本特征")
    print("=" * 60)
    
    # ========== 步骤1：执行基础预处理 ==========
    print("\n【步骤1/2】执行基础预处理...")
    
    preprocessor = DataPreprocessor()
    
    preprocessor.load_data() \
                .clean_data() \
                .parse_datetime() \
                .user_behavior_analysis() \
                .item_statistics() \
                .build_book_similarity_matrix() \
                .build_category_transitions() \
                .build_next_book_transitions(top_k=20) \
                .identify_new_books() \
                .build_encoders() \
                .generate_training_samples(negative_ratio=4, newbook_sample_ratio=0.2) \
                .save_processed_data()
    
    print("\n基础预处理完成！")
    
    # ========== 步骤2：提取文本特征 ==========
    print("\n【步骤2/2】提取文本特征...")
    
    # 提取并保存文本特征
    text_extractor = TextFeatureExtractor(max_features=500, embedding_dim=128)
    
    # 构建语料库
    text_corpus, book_ids = text_extractor.build_text_corpus(preprocessor.item_df)
    
    # 提取TF-IDF特征
    tfidf_matrix = text_extractor.extract_tfidf_features(text_corpus, book_ids)
    
    # 生成简化embedding
    text_extractor.generate_simple_embeddings(tfidf_matrix, book_ids)
    
    # 保存
    os.makedirs('processed_data', exist_ok=True)
    text_extractor.save('processed_data/text_features.pkl')
    
    print("\n文本特征提取完成！")
    
    # ========== 完成 ==========
    print("\n" + "=" * 60)
    print("高级预处理全部完成！")
    print("=" * 60)
    print("\n生成的文件：")
    print("  - processed_data/train_samples.csv (训练样本)")
    print("  - processed_data/encoders.pkl (编码器与统计)")
    print("  - processed_data/text_features.pkl (文本特征)")
    print("  - processed_data/items.csv (图书信息)")
    print("  - processed_data/interactions.csv (交互数据)")
    print("  - processed_data/user_history.pkl (用户历史)")
    print("\n下一步：运行 train_advanced.py 训练多任务模型")


if __name__ == '__main__':
    main()

