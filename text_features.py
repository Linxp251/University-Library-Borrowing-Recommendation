# -*- coding: utf-8 -*-
"""
文本特征提取模块 - TF-IDF + Sentence Embedding
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os
import warnings
from tqdm import tqdm
warnings.filterwarnings('ignore')


class TextFeatureExtractor:
    """文本特征提取器"""
    
    def __init__(self, max_features=500, embedding_dim=128):
        """
        参数:
        - max_features: TF-IDF最大特征数
        - embedding_dim: 简化的embedding维度（用于降维）
        """
        self.max_features = max_features
        self.embedding_dim = embedding_dim
        self.tfidf_vectorizer = None
        self.book_text_features = {}
        self.book_embeddings = {}
        
    def build_text_corpus(self, items_df):
        """构建图书文本语料库"""
        print("\n正在构建图书文本语料库...")
        
        # 合并题名、作者、出版社、分类等文本信息
        text_corpus = []
        book_ids = []
        
        print("  构建文本语料...")
        for _, row in tqdm(items_df.iterrows(), total=len(items_df), desc="  文本合并"):
            book_id = row['book_id']
            
            # 合并多个文本字段
            text_parts = []
            
            # 题名（权重最高，重复3次）
            if pd.notna(row.get('题名')):
                text_parts.extend([str(row['题名'])] * 3)
            
            # 作者（重复2次）
            if pd.notna(row.get('作者')):
                text_parts.extend([str(row['作者'])] * 2)
            
            # 出版社
            if pd.notna(row.get('出版社')):
                text_parts.append(str(row['出版社']))
            
            # 一级分类（重复2次）
            if pd.notna(row.get('一级分类')):
                text_parts.extend([str(row['一级分类'])] * 2)
            
            # 二级分类（重复3次）
            if pd.notna(row.get('二级分类')):
                text_parts.extend([str(row['二级分类'])] * 3)
            
            # 合并文本
            text = ' '.join(text_parts)
            text_corpus.append(text)
            book_ids.append(book_id)
        
        print(f"文本语料库构建完成，共 {len(text_corpus)} 本书")
        
        return text_corpus, book_ids
    
    def extract_tfidf_features(self, text_corpus, book_ids):
        """提取TF-IDF特征"""
        print("\n正在提取TF-IDF特征...")
        
        # 使用字符级别的n-gram（适合中文）
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            analyzer='char',
            ngram_range=(1, 3),  # 1-3个字符的n-gram
            min_df=2,
            max_df=0.8
        )
        
        # 训练并转换
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(text_corpus)
        
        print(f"TF-IDF特征维度: {tfidf_matrix.shape}")
        
        # 保存每本书的TF-IDF向量
        for i, book_id in enumerate(book_ids):
            self.book_text_features[book_id] = tfidf_matrix[i].toarray().flatten()
        
        return tfidf_matrix
    
    def generate_simple_embeddings(self, tfidf_matrix, book_ids):
        """通过降维生成简化的文本embedding"""
        print("\n正在生成简化文本Embedding...")
        
        # 使用SVD降维（类似LSA）
        from sklearn.decomposition import TruncatedSVD
        
        svd = TruncatedSVD(n_components=min(self.embedding_dim, tfidf_matrix.shape[1] - 1))
        embeddings = svd.fit_transform(tfidf_matrix)
        
        print(f"Embedding维度: {embeddings.shape}")
        
        # 保存每本书的embedding
        for i, book_id in enumerate(book_ids):
            self.book_embeddings[book_id] = embeddings[i]
        
        self.svd_model = svd
        
        return embeddings
    
    def compute_text_similarity(self, book_id1, book_id2):
        """计算两本书的文本相似度"""
        if book_id1 not in self.book_embeddings or book_id2 not in self.book_embeddings:
            return 0.0
        
        emb1 = self.book_embeddings[book_id1].reshape(1, -1)
        emb2 = self.book_embeddings[book_id2].reshape(1, -1)
        
        similarity = cosine_similarity(emb1, emb2)[0][0]
        return float(similarity)
    
    def get_book_embedding(self, book_id):
        """获取书籍的embedding向量"""
        return self.book_embeddings.get(book_id, np.zeros(self.embedding_dim))
    
    def get_book_tfidf_features(self, book_id):
        """获取书籍的TF-IDF特征向量"""
        return self.book_text_features.get(book_id, np.zeros(self.max_features))
    
    def find_similar_books(self, book_id, top_k=20):
        """基于文本相似度找到最相似的书籍"""
        if book_id not in self.book_embeddings:
            return []
        
        target_emb = self.book_embeddings[book_id].reshape(1, -1)
        
        similarities = []
        for bid, emb in self.book_embeddings.items():
            if bid != book_id:
                sim = cosine_similarity(target_emb, emb.reshape(1, -1))[0][0]
                similarities.append((bid, sim))
        
        # 排序并返回Top-K
        similarities.sort(key=lambda x: x[1], reverse=True)
        return [bid for bid, _ in similarities[:top_k]]
    
    def save(self, filepath='processed_data/text_features.pkl'):
        """保存文本特征提取器"""
        print(f"\n正在保存文本特征到 {filepath}...")
        
        data = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'svd_model': self.svd_model if hasattr(self, 'svd_model') else None,
            'book_text_features': self.book_text_features,
            'book_embeddings': self.book_embeddings,
            'max_features': self.max_features,
            'embedding_dim': self.embedding_dim
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print("文本特征保存完成")
    
    @staticmethod
    def load(filepath='processed_data/text_features.pkl'):
        """加载文本特征提取器"""
        print(f"正在加载文本特征从 {filepath}...")
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        extractor = TextFeatureExtractor(
            max_features=data['max_features'],
            embedding_dim=data['embedding_dim']
        )
        extractor.tfidf_vectorizer = data['tfidf_vectorizer']
        extractor.svd_model = data.get('svd_model')
        extractor.book_text_features = data['book_text_features']
        extractor.book_embeddings = data['book_embeddings']
        
        print("文本特征加载完成")
        
        return extractor


def extract_and_save_text_features(item_path='data/item.csv', 
                                   output_path='processed_data/text_features.pkl'):
    """提取并保存文本特征（独立运行）"""
    print("=" * 60)
    print("文本特征提取")
    print("=" * 60)
    
    # 加载图书数据
    items_df = pd.read_csv(item_path)
    print(f"加载图书数据: {len(items_df)} 本书")
    
    # 创建提取器
    extractor = TextFeatureExtractor(max_features=500, embedding_dim=128)
    
    # 构建语料库
    text_corpus, book_ids = extractor.build_text_corpus(items_df)
    
    # 提取TF-IDF特征
    tfidf_matrix = extractor.extract_tfidf_features(text_corpus, book_ids)
    
    # 生成简化embedding
    extractor.generate_simple_embeddings(tfidf_matrix, book_ids)
    
    # 保存
    os.makedirs('processed_data', exist_ok=True)
    extractor.save(output_path)
    
    print("\n" + "=" * 60)
    print("文本特征提取完成！")
    print("=" * 60)
    
    return extractor


if __name__ == '__main__':
    extractor = extract_and_save_text_features()
    
    # 测试：找相似书籍
    print("\n测试：寻找相似书籍")
    sample_book_id = list(extractor.book_embeddings.keys())[0]
    similar_books = extractor.find_similar_books(sample_book_id, top_k=5)
    print(f"书籍 {sample_book_id} 的相似书籍: {similar_books}")

