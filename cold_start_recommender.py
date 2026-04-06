#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
冷启动推荐模块
用于没有借阅历史的新用户，通过兴趣收集实现初始推荐
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Set, Optional
import pickle
import os


class ColdStartRecommender:
    """
    冷启动推荐器
    
    策略：
    1. 多样化图书采样 - 为新用户展示不同类别的图书
    2. 兴趣标签推荐 - 基于用户选择的兴趣，推荐相关图书
    3. 热门图书推荐 - 结合全局热度和类别热度
    """
    
    def __init__(self, data_dir='processed_data'):
        """
        初始化冷启动推荐器
        
        参数:
            data_dir: 数据目录
        """
        self.data_dir = data_dir
        self.items_df = None
        self.encoders = None
        self.diversity_samples = None
        self.category_books = {}
        self.author_books = {}
        self.publisher_books = {}
        
        # 加载数据
        self._load_data()
        self._build_indices()
    
    def _load_data(self):
        """加载必要的数据"""
        print("🔄 加载冷启动推荐数据...")
        
        # 加载图书信息
        items_path = os.path.join(self.data_dir, 'items.csv')
        self.items_df = pd.read_csv(items_path)
        print(f"   ✅ 加载 {len(self.items_df)} 本图书")
        
        # 加载编码器（获取热度信息）
        encoders_path = os.path.join(self.data_dir, 'encoders.pkl')
        with open(encoders_path, 'rb') as f:
            self.encoders = pickle.load(f)
        print(f"   ✅ 加载编码器和统计信息")
    
    def _build_indices(self):
        """构建索引以加速查询"""
        print("🔨 构建索引...")
        
        # 按一级分类分组
        for cat1, group in self.items_df.groupby('一级分类'):
            self.category_books[cat1] = group['book_id'].tolist()
        
        # 按作者分组
        for author, group in self.items_df.groupby('作者'):
            if pd.notna(author) and author != 'Unknown':
                self.author_books[author] = group['book_id'].tolist()
        
        # 按出版社分组
        for publisher, group in self.items_df.groupby('出版社'):
            if pd.notna(publisher) and publisher != 'Unknown':
                self.publisher_books[publisher] = group['book_id'].tolist()
        
        print(f"   ✅ 索引构建完成")
        print(f"      - 一级分类: {len(self.category_books)}")
        print(f"      - 作者: {len(self.author_books)}")
        print(f"      - 出版社: {len(self.publisher_books)}")
    
    def generate_diversity_samples(self, n_per_category=5, min_popularity=3) -> List[Dict]:
        """
        生成多样化的图书样本（用于兴趣收集）
        
        策略：
        1. 从每个一级分类中选择热门图书
        2. 保证类别多样性
        3. 优先选择有一定热度的图书
        
        参数:
            n_per_category: 每个分类选择的图书数量
            min_popularity: 最小热度阈值
        
        返回:
            图书列表，包含图书信息
        """
        print(f"\n🎲 生成多样化图书样本...")
        print(f"   每类选择: {n_per_category} 本")
        print(f"   最小热度: {min_popularity}")
        
        samples = []
        book_borrow_count = self.encoders.get('book_borrow_count', {})
        
        # 按一级分类采样
        for cat1, book_ids in self.category_books.items():
            # 过滤低热度图书
            candidates = [
                bid for bid in book_ids 
                if book_borrow_count.get(bid, 0) >= min_popularity
            ]
            
            if len(candidates) == 0:
                candidates = book_ids  # 如果没有符合条件的，使用全部
            
            # 按热度排序
            candidates_with_score = [
                (bid, book_borrow_count.get(bid, 0)) 
                for bid in candidates
            ]
            candidates_with_score.sort(key=lambda x: x[1], reverse=True)
            
            # 选择Top-N
            selected_ids = [bid for bid, _ in candidates_with_score[:n_per_category]]
            
            # 获取图书详细信息
            for book_id in selected_ids:
                book_info = self.items_df[self.items_df['book_id'] == book_id]
                if len(book_info) > 0:
                    book_info = book_info.iloc[0]
                    samples.append({
                        'book_id': int(book_id),
                        'title': book_info['题名'],
                        'author': book_info['作者'],
                        'publisher': book_info['出版社'],
                        'category1': book_info['一级分类'],
                        'category2': book_info['二级分类'],
                        'popularity': book_borrow_count.get(book_id, 0),
                        'type': 'diversity_sample'
                    })
        
        # 随机打乱（避免分类偏序）
        np.random.shuffle(samples)
        
        print(f"   ✅ 生成 {len(samples)} 本多样化图书")
        print(f"   覆盖 {len(self.category_books)} 个分类")
        
        return samples
    
    def recommend_by_interests(
        self, 
        selected_books: Optional[List[int]] = None,
        selected_categories: Optional[List[str]] = None,
        selected_authors: Optional[List[str]] = None,
        selected_keywords: Optional[List[str]] = None,
        n_recommendations: int = 20
    ) -> List[Dict]:
        """
        基于用户选择的兴趣推荐图书
        
        参数:
            selected_books: 用户选择的图书ID列表
            selected_categories: 用户选择的分类列表
            selected_authors: 用户选择的作者列表
            selected_keywords: 用户选择的关键词列表
            n_recommendations: 推荐数量
        
        返回:
            推荐图书列表
        """
        print(f"\n🎯 基于兴趣推荐...")
        print(f"   选择图书: {len(selected_books or [])}")
        print(f"   选择分类: {len(selected_categories or [])}")
        print(f"   选择作者: {len(selected_authors or [])}")
        print(f"   选择关键词: {len(selected_keywords or [])}")
        
        # 候选集合
        candidate_books = set()
        book_scores = {}
        book_borrow_count = self.encoders.get('book_borrow_count', {})
        
        # 1. 基于选择的图书推荐相似图书
        if selected_books:
            for book_id in selected_books:
                # 获取该书的分类
                book_info = self.items_df[self.items_df['book_id'] == book_id]
                if len(book_info) > 0:
                    book_info = book_info.iloc[0]
                    cat1 = book_info['一级分类']
                    cat2 = book_info['二级分类']
                    author = book_info['作者']
                    
                    # 同一级分类的书
                    if cat1 in self.category_books:
                        for bid in self.category_books[cat1]:
                            if bid != book_id:
                                candidate_books.add(bid)
                                book_scores[bid] = book_scores.get(bid, 0) + 3.0
                    
                    # 同作者的书
                    if author in self.author_books:
                        for bid in self.author_books[author]:
                            if bid != book_id:
                                candidate_books.add(bid)
                                book_scores[bid] = book_scores.get(bid, 0) + 2.0
        
        # 2. 基于选择的分类推荐
        if selected_categories:
            for cat1 in selected_categories:
                if cat1 in self.category_books:
                    for bid in self.category_books[cat1]:
                        candidate_books.add(bid)
                        book_scores[bid] = book_scores.get(bid, 0) + 2.5
        
        # 3. 基于选择的作者推荐
        if selected_authors:
            for author in selected_authors:
                if author in self.author_books:
                    for bid in self.author_books[author]:
                        candidate_books.add(bid)
                        book_scores[bid] = book_scores.get(bid, 0) + 2.0
        
        # 4. 基于关键词推荐（标题匹配）
        if selected_keywords:
            for keyword in selected_keywords:
                matching_books = self.items_df[
                    self.items_df['题名'].str.contains(keyword, case=False, na=False)
                ]
                for _, book in matching_books.iterrows():
                    bid = book['book_id']
                    candidate_books.add(bid)
                    book_scores[bid] = book_scores.get(bid, 0) + 1.5
        
        # 5. 如果没有任何输入，返回全局热门
        if len(candidate_books) == 0:
            print("   ⚠️  没有兴趣输入，使用全局热门推荐")
            return self.get_popular_books(n_recommendations)
        
        # 6. 计算最终分数（兴趣匹配 + 热度）
        final_scores = []
        for book_id in candidate_books:
            interest_score = book_scores.get(book_id, 0)
            popularity_score = book_borrow_count.get(book_id, 0) * 0.1
            final_score = interest_score + popularity_score
            
            final_scores.append((book_id, final_score))
        
        # 7. 排序并选择Top-N（添加随机性以支持刷新）
        final_scores.sort(key=lambda x: x[1], reverse=True)
        
        # 策略：从Top-3N中随机选择N个，保证质量的同时增加多样性
        candidate_pool_size = min(len(final_scores), n_recommendations * 3)
        candidate_pool = final_scores[:candidate_pool_size]
        
        # 权重随机选择：分数越高，被选中概率越大
        scores_only = np.array([score for _, score in candidate_pool])
        weights = scores_only / scores_only.sum() if scores_only.sum() > 0 else None
        
        # 无放回随机选择
        selected_indices = np.random.choice(
            len(candidate_pool),
            size=min(n_recommendations, len(candidate_pool)),
            replace=False,
            p=weights
        )
        
        top_books = [candidate_pool[i] for i in selected_indices]
        
        # 8. 构建结果
        recommendations = []
        for book_id, score in top_books:
            book_info = self.items_df[self.items_df['book_id'] == book_id]
            if len(book_info) > 0:
                book_info = book_info.iloc[0]
                recommendations.append({
                    'book_id': int(book_id),
                    'title': book_info['题名'],
                    'author': book_info['作者'],
                    'publisher': book_info['出版社'],
                    'category1': book_info['一级分类'],
                    'category2': book_info['二级分类'],
                    'score': float(score),
                    'popularity': book_borrow_count.get(book_id, 0),
                    'reason': self._generate_reason(
                        book_info, 
                        selected_books, 
                        selected_categories, 
                        selected_authors,
                        selected_keywords
                    ),
                    'source': 'cold_start_interest'
                })
        
        print(f"   ✅ 推荐 {len(recommendations)} 本图书")
        
        return recommendations
    
    def get_popular_books(self, n: int = 20, offset: int = 0) -> List[Dict]:
        """
        获取全局热门图书
        
        参数:
            n: 返回数量
            offset: 偏移量（用于分页或获取更多）
        
        返回:
            热门图书列表
        """
        book_borrow_count = self.encoders.get('book_borrow_count', {})
        
        # 按热度排序
        book_scores = [(bid, book_borrow_count.get(bid, 0)) for bid in self.items_df['book_id']]
        book_scores.sort(key=lambda x: x[1], reverse=True)
        
        # 应用偏移量
        book_scores = book_scores[offset:]
        
        # 从Top-100中随机选择，增加多样性
        candidate_pool_size = min(len(book_scores), max(100, n * 3))
        candidate_pool = book_scores[:candidate_pool_size]
        
        # 权重随机选择
        scores_only = np.array([score for _, score in candidate_pool])
        weights = (scores_only + 1) / (scores_only + 1).sum()  # 加1避免0权重
        
        selected_indices = np.random.choice(
            len(candidate_pool),
            size=min(n, len(candidate_pool)),
            replace=False,
            p=weights
        )
        
        top_books = [candidate_pool[i] for i in selected_indices]
        
        # 构建结果
        recommendations = []
        for book_id, popularity in top_books:
            book_info = self.items_df[self.items_df['book_id'] == book_id]
            if len(book_info) > 0:
                book_info = book_info.iloc[0]
                recommendations.append({
                    'book_id': int(book_id),
                    'title': book_info['题名'],
                    'author': book_info['作者'],
                    'publisher': book_info['出版社'],
                    'category1': book_info['一级分类'],
                    'category2': book_info['二级分类'],
                    'score': float(popularity),
                    'popularity': int(popularity),
                    'reason': f"全局热门图书（借阅{int(popularity)}次）",
                    'source': 'cold_start_popular'
                })
        
        return recommendations
    
    def get_category_stats(self) -> Dict:
        """
        获取分类统计信息
        
        返回:
            分类统计字典
        """
        book_borrow_count = self.encoders.get('book_borrow_count', {})
        
        stats = {}
        for cat1, book_ids in self.category_books.items():
            total_books = len(book_ids)
            total_borrows = sum(book_borrow_count.get(bid, 0) for bid in book_ids)
            avg_popularity = total_borrows / total_books if total_books > 0 else 0
            
            stats[cat1] = {
                'name': cat1,
                'book_count': total_books,
                'total_borrows': total_borrows,
                'avg_popularity': avg_popularity
            }
        
        return stats
    
    def _generate_reason(
        self, 
        book_info, 
        selected_books, 
        selected_categories, 
        selected_authors,
        selected_keywords
    ) -> str:
        """生成推荐理由"""
        reasons = []
        
        cat1 = book_info['一级分类']
        author = book_info['作者']
        title = book_info['题名']
        
        # 分类匹配
        if selected_categories and cat1 in selected_categories:
            reasons.append(f'您选择了"{cat1}"分类')
        
        # 作者匹配
        if selected_authors and author in selected_authors:
            reasons.append(f'您喜欢"{author}"的作品')
        
        # 关键词匹配
        if selected_keywords:
            matched_keywords = [kw for kw in selected_keywords if kw.lower() in title.lower()]
            if matched_keywords:
                reasons.append(f'包含关键词"{matched_keywords[0]}"')
        
        # 图书匹配（同类别）
        if selected_books and cat1 in selected_categories:
            reasons.append(f'与您选择的图书同属"{cat1}"类')
        
        # 默认
        if len(reasons) == 0:
            reasons.append("基于您的兴趣偏好")
        
        return "，".join(reasons)
    
    def recommend_by_content_similarity(
        self, 
        selected_categories: List[str] = None,
        n_recommendations: int = 10
    ) -> List[Dict]:
        """
        基于内容相似性的推荐（DeepFM冷启动方式）
        
        参数:
            selected_categories: 用户选择的分类
            n_recommendations: 推荐数量
            
        返回:
            推荐图书列表
        """
        recommendations = []
        
        if not selected_categories:
            # 如果没有指定分类，返回各分类的高评分图书
            for category in self.category_books.keys():
                if len(recommendations) >= n_recommendations:
                    break
                    
                category_books = self.category_books[category]
                
                # 获取图书详细信息用于排序
                book_details = []
                for bid in category_books:
                    # 从items_df获取信息
                    # 注意：为了性能，这里最好预先构建一个 {bid: row} 的映射，但在_build_indices中没有做
                    # 我们暂时使用 ID 查找 encoders 中的热度，评分暂时默认为0（因为items_df中不一定有评分）
                    popularity = self.encoders.get('book_borrow_count', {}).get(bid, 0)
                    book_details.append({
                        'book_id': bid,
                        'popularity': popularity,
                        'rating': 0 # 暂无评分数据
                    })

                # 按评分和借阅次数排序
                sorted_books = sorted(
                    book_details,
                    key=lambda x: (x.get('rating', 0), x.get('popularity', 0)),
                    reverse=True
                )
                
                for book_data in sorted_books[:2]:  # 每个分类取2本
                    if len(recommendations) >= n_recommendations:
                        break
                    
                    # 获取完整信息
                    book_id = book_data['book_id']
                    book_info = self.items_df[self.items_df['book_id'] == book_id]
                    if len(book_info) > 0:
                        book_info = book_info.iloc[0]
                        recommendations.append({
                            'book_id': int(book_id),
                            'title': book_info['题名'],
                            'author': book_info['作者'],
                            'category': book_info['一级分类'],
                            'rating': 0,
                            'popularity': book_data['popularity'],
                            'reason': f'{category}类高评分图书'
                        })
        else:
            # 基于指定分类推荐相似内容
            for category in selected_categories:
                if len(recommendations) >= n_recommendations:
                    break
                    
                if category in self.category_books:
                    category_books = self.category_books[category]
                    
                    # 获取图书详细信息用于排序
                    book_details = []
                    for bid in category_books:
                        popularity = self.encoders.get('book_borrow_count', {}).get(bid, 0)
                        book_details.append({
                            'book_id': bid,
                            'popularity': popularity,
                            'rating': 0
                        })

                    # 按评分和借阅次数排序
                    sorted_books = sorted(
                        book_details,
                        key=lambda x: (x.get('rating', 0), x.get('popularity', 0)),
                        reverse=True
                    )
                    
                    for book_data in sorted_books[:3]:  # 每个分类取3本
                        if len(recommendations) >= n_recommendations:
                            break
                        
                        book_id = book_data['book_id']
                        book_info = self.items_df[self.items_df['book_id'] == book_id]
                        if len(book_info) > 0:
                            book_info = book_info.iloc[0]
                            recommendations.append({
                                'book_id': int(book_id),
                                'title': book_info['题名'],
                                'author': book_info['作者'],
                                'category': book_info['一级分类'],
                                'rating': 0,
                                'popularity': book_data['popularity'],
                                'reason': f'{category}类相似内容推荐'
                            })
        
        return recommendations[:n_recommendations]


def test_cold_start():
    """测试冷启动推荐"""
    print("=" * 80)
    print("🧪 测试冷启动推荐模块")
    print("=" * 80)
    
    # 初始化
    recommender = ColdStartRecommender()
    
    # 1. 生成多样化样本
    print("\n" + "=" * 80)
    print("测试1: 生成多样化图书样本")
    print("=" * 80)
    samples = recommender.generate_diversity_samples(n_per_category=3)
    print(f"\n样本示例（前5本）:")
    for i, book in enumerate(samples[:5], 1):
        print(f"{i}. 《{book['title']}》 - {book['author']} ({book['category1']})")
    
    # 2. 基于兴趣推荐
    print("\n" + "=" * 80)
    print("测试2: 基于用户兴趣推荐")
    print("=" * 80)
    
    # 模拟用户选择
    selected_categories = ["计算机科学", "文学"]
    selected_keywords = ["Python", "机器学习"]
    
    recommendations = recommender.recommend_by_interests(
        selected_categories=selected_categories,
        selected_keywords=selected_keywords,
        n_recommendations=10
    )
    
    print(f"\n推荐结果（前5本）:")
    for i, book in enumerate(recommendations[:5], 1):
        print(f"{i}. 《{book['title']}》")
        print(f"   作者: {book['author']}")
        print(f"   分类: {book['category1']} > {book['category2']}")
        print(f"   评分: {book['score']:.2f}")
        print(f"   理由: {book['reason']}")
        print()
    
    # 3. 全局热门
    print("\n" + "=" * 80)
    print("测试3: 全局热门图书")
    print("=" * 80)
    popular_books = recommender.get_popular_books(n=10)
    print(f"\n热门图书（前5本）:")
    for i, book in enumerate(popular_books[:5], 1):
        print(f"{i}. 《{book['title']}》 - 借阅{book['popularity']}次")
    
    # 4. 分类统计
    print("\n" + "=" * 80)
    print("测试4: 分类统计")
    print("=" * 80)
    stats = recommender.get_category_stats()
    sorted_stats = sorted(stats.values(), key=lambda x: x['total_borrows'], reverse=True)
    print(f"\n热门分类（前5个）:")
    for i, stat in enumerate(sorted_stats[:5], 1):
        print(f"{i}. {stat['name']}: {stat['book_count']}本图书，{stat['total_borrows']}次借阅")
    
    print("\n" + "=" * 80)
    print("✅ 测试完成！")
    print("=" * 80)


if __name__ == '__main__':
    test_cold_start()
