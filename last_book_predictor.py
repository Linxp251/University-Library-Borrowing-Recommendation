# -*- coding: utf-8 -*-
"""
最后一本书重复借阅预测器
设计原则：灵活判定，提高覆盖率

基于5大原因进行综合评分：
1. 阅读未完成 (40%)
2. 深度学习/研究需要 (25%)
3. 系列书籍阅读习惯 (15%)
4. 收藏倾向/极度喜爱 (10%)
5. 考试/竞赛突击 (10%)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
import re


class LastBookReBorrowPredictor:
    """最后一本书重复借阅预测器"""
    
    # 优化后的分级阈值设置（提高覆盖率）
    HIGH_CONFIDENCE_THRESHOLD = 70  # 高置信度：>=70分
    MEDIUM_CONFIDENCE_THRESHOLD = 50  # 中等置信度：>=50分  
    LOW_CONFIDENCE_THRESHOLD = 35    # 低置信度：>=35分（满足部分条件即可）
    
    # 学术/专业类别关键词
    ACADEMIC_KEYWORDS = [
        '教材', '教程', '理论', '导论', '概论', '原理', '基础', '实验', 
        '手册', '指南', '习题', '题解', '考试', '辅导', '研究', '分析',
        '学', '论', '法学', '经济', '管理', '工程', '技术', '科学', '数学',
        '物理', '化学', '生物', '医学', '计算机', '软件', '编程', '算法'
    ]
    
    # 考试季月份
    EXAM_MONTHS = [1, 6, 7, 12]  # 1月(期末), 6-7月(期末/考研), 12月(期末)
    
    def __init__(self, items_df, interactions_df, user_history):
        """
        初始化预测器
        
        参数:
        - items_df: 图书信息DataFrame
        - interactions_df: 借阅记录DataFrame
        - user_history: 用户历史借阅字典 {user_id: [book_ids]}
        """
        self.items_df = items_df.set_index('book_id') if 'book_id' in items_df.columns else items_df
        self.interactions_df = interactions_df
        self.user_history = user_history
        
        # 预处理：构建辅助数据结构
        self._preprocess()
    
    def _preprocess(self):
        """预处理数据"""
        print("最后一本书预测器 - 预处理数据...")
        
        # 确保时间戳格式正确
        if '借阅时间' in self.interactions_df.columns:
            self.interactions_df['借阅时间'] = pd.to_datetime(
                self.interactions_df['借阅时间'], errors='coerce'
            )
        
        if '还书时间' in self.interactions_df.columns:
            self.interactions_df['还书时间'] = pd.to_datetime(
                self.interactions_df['还书时间'], errors='coerce'
            )
        
        # 构建用户-图书交互详情
        self.user_book_details = defaultdict(list)
        for _, row in self.interactions_df.iterrows():
            user_id = row['user_id']
            book_id = row['book_id']
            self.user_book_details[(user_id, book_id)].append({
                'borrow_time': row.get('借阅时间'),
                'return_time': row.get('还书时间'),
                'renew_count': row.get('续借次数', 0)
            })
        
        # 计算图书页数（从题名推断或使用默认值）
        self.book_pages = {}
        for book_id in self.items_df.index:
            title = self.items_df.loc[book_id, '题名'] if '题名' in self.items_df.columns else ''
            # 简单启发式：假设学术书300页，小说200页
            self.book_pages[book_id] = self._estimate_pages(title)
        
        # 识别系列书籍
        self._identify_series()
        
        print(f"  处理了 {len(self.user_book_details)} 个用户-图书对")
        print(f"  识别了 {len(self.series_books)} 个系列")
    
    def _estimate_pages(self, title):
        """估算书籍页数"""
        # 检查是否是学术类书籍
        is_academic = any(keyword in str(title) for keyword in self.ACADEMIC_KEYWORDS)
        return 350 if is_academic else 200
    
    def _identify_series(self):
        """识别系列书籍"""
        self.series_books = defaultdict(list)
        
        for book_id in self.items_df.index:
            title = self.items_df.loc[book_id, '题名'] if '题名' in self.items_df.columns else ''
            
            # 系列模式匹配
            patterns = [
                r'第[一二三四五六七八九十\d]+[册卷集部篇]',
                r'[上中下][册卷集部篇]',
                r'\d+[册卷集部篇]',
                r'（[一二三四五\d]+）',
                r'\([一二三四五\d]+\)',
            ]
            
            for pattern in patterns:
                match = re.search(pattern, str(title))
                if match:
                    series_key = re.sub(pattern, '', title).strip()
                    self.series_books[series_key].append(book_id)
                    break
    
    def predict(self, user_id, top_n=3, min_confidence='low'):
        """
        预测用户是否会重复借阅最近的书
        
        参数:
        - user_id: 用户ID
        - top_n: 返回最多前N本最可能重复借阅的书
        - min_confidence: 最低置信度要求 ('high', 'medium', 'low')
        
        返回:
        - List[(book_id, score, reason)] 按分数降序排列，只返回>=阈值的
        """
        if user_id not in self.user_history or len(self.user_history[user_id]) == 0:
            return []
        
        # 根据置信度选择阈值
        if min_confidence == 'high':
            threshold = self.HIGH_CONFIDENCE_THRESHOLD
        elif min_confidence == 'medium':
            threshold = self.MEDIUM_CONFIDENCE_THRESHOLD
        else:  # 'low'
            threshold = self.LOW_CONFIDENCE_THRESHOLD
        
        # 获取用户最近借阅的书（按时间排序）
        recent_books = self._get_recent_books(user_id, limit=5)
        
        if not recent_books:
            return []
        
        # 对每本书评分
        results = []
        for book_id, last_borrow_time in recent_books:
            score, reasons = self._score_book(user_id, book_id, last_borrow_time)
            
            # 灵活阈值：根据置信度要求判定
            if score >= threshold:
                # 标注置信度等级
                if score >= self.HIGH_CONFIDENCE_THRESHOLD:
                    conf_level = 'HIGH'
                elif score >= self.MEDIUM_CONFIDENCE_THRESHOLD:
                    conf_level = 'MEDIUM'
                else:
                    conf_level = 'LOW'
                
                reason_str = f"[{conf_level}] " + '; '.join(reasons)
                results.append((book_id, score, reason_str))
        
        # 按分数降序排序
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:top_n]
    
    def _get_recent_books(self, user_id, limit=5):
        """获取用户最近借阅的书"""
        user_interactions = self.interactions_df[
            self.interactions_df['user_id'] == user_id
        ].copy()
        
        if user_interactions.empty:
            return []
        
        # 按借阅时间降序排序
        user_interactions = user_interactions.sort_values('借阅时间', ascending=False)
        
        # 获取最近的N本不同的书
        recent_books = []
        seen_books = set()
        
        for _, row in user_interactions.iterrows():
            book_id = row['book_id']
            if book_id not in seen_books:
                recent_books.append((book_id, row['借阅时间']))
                seen_books.add(book_id)
            
            if len(recent_books) >= limit:
                break
        
        return recent_books
    
    def _score_book(self, user_id, book_id, last_borrow_time):
        """
        为单本书评分（总分100分）
        
        返回: (总分, [原因列表])
        """
        score = 0
        reasons = []
        
        # 获取该用户对该书的所有借阅记录
        borrow_history = self.user_book_details.get((user_id, book_id), [])
        
        if not borrow_history:
            return 0, ['无借阅记录']
        
        # 计算时间相关特征
        now = pd.Timestamp.now()
        try:
            # 确保时间类型正确
            if pd.notna(last_borrow_time):
                last_borrow_time = pd.to_datetime(last_borrow_time)
                days_since_last = (now - last_borrow_time).days
            else:
                days_since_last = 999
        except (TypeError, ValueError):
            days_since_last = 999
        
        # 获取书籍信息
        if book_id not in self.items_df.index:
            return 0, ['书籍信息缺失']
        
        book_info = self.items_df.loc[book_id]
        title = book_info.get('题名', '')
        category1 = book_info.get('一级分类', '')
        category2 = book_info.get('二级分类', '')
        
        # ===== 原因1: 阅读未完成 (最常见 40%) =====
        reason1_score = self._score_reason1_unfinished(
            borrow_history, days_since_last, title, category1
        )
        score += reason1_score
        if reason1_score > 0:
            reasons.append(f'阅读未完成(+{reason1_score}分)')
        
        # ===== 原因2: 深度学习/研究需要 (25%) =====
        reason2_score = self._score_reason2_research(
            user_id, book_id, borrow_history, category1, category2, title
        )
        score += reason2_score
        if reason2_score > 0:
            reasons.append(f'深度学习/研究(+{reason2_score}分)')
        
        # ===== 原因3: 系列书籍阅读习惯 (15%) =====
        reason3_score = self._score_reason3_series(
            user_id, book_id, title
        )
        score += reason3_score
        if reason3_score > 0:
            reasons.append(f'系列书籍习惯(+{reason3_score}分)')
        
        # ===== 原因4: 收藏倾向/极度喜爱 (10%) =====
        reason4_score = self._score_reason4_favorite(
            borrow_history, days_since_last
        )
        score += reason4_score
        if reason4_score > 0:
            reasons.append(f'极度喜爱(+{reason4_score}分)')
        
        # ===== 原因5: 考试/竞赛突击 (10%) =====
        reason5_score = self._score_reason5_exam(
            borrow_history, last_borrow_time, title, category1
        )
        score += reason5_score
        if reason5_score > 0:
            reasons.append(f'考试/竞赛突击(+{reason5_score}分)')
        
        # ===== 惩罚因素：降低误判 =====
        penalty = self._calculate_penalty(days_since_last, borrow_history)
        score = max(0, score - penalty)
        if penalty > 0:
            reasons.append(f'惩罚(-{penalty}分)')
        
        return score, reasons
    
    def _score_reason1_unfinished(self, borrow_history, days_since_last, title, category1):
        """原因1: 阅读未完成 (最高40分)"""
        score = 0
        
        # 特征1: 最近一次借阅时长较短
        last_record = borrow_history[-1]
        if pd.notna(last_record.get('borrow_time')) and pd.notna(last_record.get('return_time')):
            try:
                # 确保时间类型正确
                borrow_time = pd.to_datetime(last_record['borrow_time'])
                return_time = pd.to_datetime(last_record['return_time'])
                borrow_duration = (return_time - borrow_time).days
                if borrow_duration < 14:  # 少于14天
                    score += 15
                elif borrow_duration < 21:  # 少于21天
                    score += 10
            except (TypeError, ValueError):
                # 如果时间转换失败，跳过这个特征
                pass
        
        # 特征2: 间隔时间短 (7-60天最可能)
        if 7 <= days_since_last <= 60:
            score += 15
        elif 3 <= days_since_last < 7:
            score += 10  # 太短可能不是未读完
        
        # 特征3: 学术类/教材类书籍
        is_academic = any(kw in str(title) for kw in self.ACADEMIC_KEYWORDS)
        if is_academic or category1 in ['自然科学', '工业技术', '数理科学和化学']:
            score += 10
        
        return score
    
    def _score_reason2_research(self, user_id, book_id, borrow_history, 
                                category1, category2, title):
        """原因2: 深度学习/研究需要 (最高25分)"""
        score = 0
        
        # 特征1: 重复借阅次数 >= 3
        if len(borrow_history) >= 3:
            score += 15
        elif len(borrow_history) == 2:
            score += 8
        
        # 特征2: 专业书籍
        is_academic = any(kw in str(title) for kw in self.ACADEMIC_KEYWORDS)
        if is_academic:
            score += 5
        
        # 特征3: 用户借阅了该领域的多本相关书籍
        if user_id in self.user_history:
            user_books = self.user_history[user_id]
            same_category_count = sum(
                1 for bid in user_books 
                if bid in self.items_df.index and 
                self.items_df.loc[bid, '二级分类'] == category2
            )
            if same_category_count >= 5:
                score += 5
        
        return score
    
    def _score_reason3_series(self, user_id, book_id, title):
        """原因3: 系列书籍阅读习惯 (最高15分)"""
        score = 0
        
        # 检查该书是否属于某个系列
        for series_key, books in self.series_books.items():
            if book_id in books:
                # 检查用户是否借阅了该系列的其他书
                if user_id in self.user_history:
                    user_books = set(self.user_history[user_id])
                    series_books_borrowed = len(user_books & set(books))
                    
                    if series_books_borrowed >= 2:
                        score += 15
                    elif series_books_borrowed == 1:
                        score += 8
                break
        
        return score
    
    def _score_reason4_favorite(self, borrow_history, days_since_last):
        """原因4: 收藏倾向/极度喜爱 (最高10分)"""
        score = 0
        
        # 特征1: 借阅次数 >= 3
        if len(borrow_history) >= 3:
            score += 5
        
        # 特征2: 间隔较长 (>90天) 说明是"回味"
        if days_since_last > 90:
            score += 5
        
        return score
    
    def _score_reason5_exam(self, borrow_history, last_borrow_time, title, category1):
        """原因5: 考试/竞赛突击 (最高10分)"""
        score = 0
        
        # 特征1: 最近借阅时间在考试季
        if pd.notna(last_borrow_time):
            try:
                # 确保是 Timestamp 类型
                if not isinstance(last_borrow_time, pd.Timestamp):
                    last_borrow_time = pd.to_datetime(last_borrow_time)
                last_month = last_borrow_time.month
                if last_month in self.EXAM_MONTHS:
                    score += 5
            except (TypeError, ValueError, AttributeError):
                # 如果时间处理失败，跳过这个特征
                pass
        
        # 特征2: 书籍类型是考试辅导、习题集
        exam_keywords = ['考试', '辅导', '习题', '题解', '真题', '模拟', '冲刺']
        if any(kw in str(title) for kw in exam_keywords):
            score += 5
        
        return score
    
    def _calculate_penalty(self, days_since_last, borrow_history):
        """计算惩罚分数（降低误判）"""
        penalty = 0
        
        # 惩罚1: 时间过久 (>180天)
        if days_since_last > 180:
            penalty += 20
        elif days_since_last > 120:
            penalty += 10
        
        # 惩罚2: 只借过1次且时间很近 (可能是刚还不会马上借)
        if len(borrow_history) == 1 and days_since_last < 7:
            penalty += 15
        
        return penalty
    
    def get_statistics(self):
        """获取统计信息"""
        total_users = len(self.user_history)
        total_books = len(self.items_df)
        total_interactions = len(self.interactions_df)
        
        # 计算重复借阅统计
        reborrow_count = sum(
            1 for details in self.user_book_details.values() 
            if len(details) >= 2
        )
        
        return {
            '总用户数': total_users,
            '总图书数': total_books,
            '总借阅记录数': total_interactions,
            '重复借阅对数': reborrow_count,
            '系列数': len(self.series_books)
        }

