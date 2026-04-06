#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
混合推荐模块
整合冷启动和热启动推荐，提供统一的推荐接口
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import pickle
import os

from cold_start_recommender import ColdStartRecommender
import torch
from model import DeepFM
import sys

# 导入数据库管理器
try:
    from database.db_manager import get_db_manager
    DB_AVAILABLE = True
except ImportError:
    DB_AVAILABLE = False
    print("⚠️ 数据库模块未安装，将使用CSV文件")


class HybridRecommender:
    """
    混合推荐器
    
    策略：
    1. 检测用户类型（新用户 vs 老用户）
    2. 新用户：使用冷启动推荐
    3. 老用户：使用核心推荐模块（DeepFM）
    4. 提供统一的API接口
    """
    
    def __init__(
        self, 
        data_dir='processed_data',
        model_path='final_deepfm_model.pth',
        min_history_threshold=1,
        use_database=True
    ):
        """
        初始化混合推荐器
        
        参数:
            data_dir: 数据目录
            model_path: 模型路径
            min_history_threshold: 判断为老用户的最小历史记录数
            use_database: 是否使用数据库（True）还是CSV文件（False）
        """
        self.data_dir = data_dir
        self.model_path = model_path
        self.min_history_threshold = min_history_threshold
        self.use_database = use_database and DB_AVAILABLE
        
        # 数据库管理器
        self.db_manager = None
        if self.use_database:
            try:
                self.db_manager = get_db_manager()
                print("✅ 使用MySQL数据库作为数据源")
            except Exception as e:
                print(f"⚠️ 数据库连接失败，回退到CSV文件: {e}")
                self.use_database = False
        
        if not self.use_database:
            print("✅ 使用CSV文件作为数据源")
        
        # 加载数据
        self.interactions_df = None
        self.user_history = {}
        self._load_interactions()
        
        # 初始化冷启动推荐器
        print("\n🔧 初始化冷启动推荐器...")
        self.cold_start_recommender = ColdStartRecommender(data_dir=data_dir)
        
        # 热启动推荐器（懒加载）
        self.hot_start_model = None
        self.hot_start_encoders = None
        self.hot_start_norm_params = None
        self.hot_start_items_df = None
    
    def _load_interactions(self):
        """加载交互数据（从数据库或CSV）"""
        print("🔄 加载交互数据...")
        
        if self.use_database and self.db_manager:
            # 从数据库加载 interactions 表（训练数据）
            try:
                self.interactions_df = self.db_manager.get_all_interactions()
                if 'borrow_time' in self.interactions_df.columns:
                    self.interactions_df['timestamp'] = pd.to_datetime(
                        self.interactions_df['borrow_time']
                    ).astype('int64') // 10**9
                print(f"   ✅ 从 interactions 表加载 {len(self.interactions_df)} 条记录")
            except Exception as e:
                print(f"   ⚠️ interactions 表加载失败: {e}")
                self._load_interactions_from_csv()
            
            # 同时加载用户实际借阅数据（MySQL borrow_records + JSON 文件）
            extra_records = []
            
            # 来源1: MySQL borrow_records 表
            try:
                with self.db_manager.get_connection() as conn:
                    borrow_df = pd.read_sql(
                        "SELECT user_id, CAST(book_id AS SIGNED) as book_id, borrow_date FROM borrow_records WHERE book_id IS NOT NULL",
                        conn
                    )
                for _, row in borrow_df.iterrows():
                    uid = int(row['user_id']) if pd.notna(row['user_id']) else 0
                    bid = int(row['book_id']) if pd.notna(row['book_id']) else 0
                    if uid > 0 and bid > 0:
                        extra_records.append({'user_id': uid, 'book_id': bid})
                print(f"   ✅ MySQL borrow_records: {len(extra_records)} 条")
            except Exception as e:
                print(f"   ⚠️ MySQL borrow_records 读取跳过: {e}")
            
            # 来源2: JSON 借阅文件（前端借阅服务写入）
            try:
                import json
                json_path = os.path.join(os.path.dirname(self.data_dir), 'rc-backend-api', 'data', 'borrow_records.json')
                if not os.path.exists(json_path):
                    # 尝试其他路径
                    json_path = os.path.abspath(os.path.join(self.data_dir, '..', '..', 'rc-backend-api', 'data', 'borrow_records.json'))
                
                if os.path.exists(json_path):
                    with open(json_path, 'r', encoding='utf-8') as jf:
                        json_data = json.load(jf)
                    
                    json_count = 0
                    for user_key, records in json_data.items():
                        # user_key 可能是 "99998" 或 "user-001"
                        uid = int(user_key) if user_key.isdigit() else 0
                        if uid > 0 and isinstance(records, list):
                            for rec in records:
                                bid_str = str(rec.get('bookId', rec.get('book_id', '')))
                                if bid_str.isdigit():
                                    extra_records.append({'user_id': uid, 'book_id': int(bid_str)})
                                    json_count += 1
                    print(f"   ✅ JSON borrow_records: {json_count} 条")
                else:
                    print(f"   ⚠️ JSON借阅文件未找到")
            except Exception as e:
                print(f"   ⚠️ JSON借阅文件读取跳过: {e}")
            
            # 合并到交互数据
            if extra_records:
                extra_df = pd.DataFrame(extra_records)
                extra_df['timestamp'] = int(pd.Timestamp.now().timestamp())
                extra_df = extra_df.drop_duplicates(subset=['user_id', 'book_id'], keep='last')
                
                self.interactions_df = pd.concat(
                    [self.interactions_df, extra_df[['user_id', 'book_id', 'timestamp']]],
                    ignore_index=True
                ).drop_duplicates(subset=['user_id', 'book_id'], keep='last')
                print(f"   ✅ 合并后总计 {len(self.interactions_df)} 条交互记录")
        else:
            self._load_interactions_from_csv()
        
        # 构建用户历史
        for user_id, group in self.interactions_df.groupby('user_id'):
            sort_col = 'timestamp' if 'timestamp' in self.interactions_df.columns else 'borrow_time'
            try:
                self.user_history[user_id] = group.sort_values(sort_col)['book_id'].tolist()
            except Exception:
                self.user_history[user_id] = group['book_id'].tolist()
        
        print(f"   ✅ 覆盖 {len(self.user_history)} 个用户")
    
    def _load_interactions_from_csv(self):
        """从CSV文件加载交互数据"""
        interactions_path = os.path.join(self.data_dir, 'interactions.csv')
        self.interactions_df = pd.read_csv(interactions_path, low_memory=False)
        print(f"   ✅ 从CSV加载 {len(self.interactions_df)} 条交互记录")
    
    def _load_hot_start_components(self):
        """懒加载热启动组件（真正的DeepFM模型）"""
        if self.hot_start_model is not None:
            return
        
        print("\n🔧 初始化热启动推荐器（加载DeepFM模型）...")
        
        try:
            # 1. 加载编码器
            with open(os.path.join(self.data_dir, 'encoders.pkl'), 'rb') as f:
                self.hot_start_encoders = pickle.load(f)
            print("   ✅ 加载编码器")
            
            # 2. 加载归一化参数
            with open(os.path.join(self.data_dir, 'norm_params.pkl'), 'rb') as f:
                self.hot_start_norm_params = pickle.load(f)
            print("   ✅ 加载归一化参数")
            
            # 3. 加载图书信息（从数据库或CSV）
            if self.use_database and self.db_manager:
                try:
                    self.hot_start_items_df = self.db_manager.get_all_books()
                    print(f"   ✅ 从数据库加载图书信息（{len(self.hot_start_items_df)}本）")
                except Exception as e:
                    print(f"   ⚠️ 数据库加载图书失败: {e}")
                    print("   ⚠️ 回退到CSV文件...")
                    self.hot_start_items_df = pd.read_csv(os.path.join(self.data_dir, 'items.csv'))
                    print(f"   ✅ 从CSV加载图书信息（{len(self.hot_start_items_df)}本）")
            else:
                self.hot_start_items_df = pd.read_csv(os.path.join(self.data_dir, 'items.csv'))
                print(f"   ✅ 从CSV加载图书信息（{len(self.hot_start_items_df)}本）")
            
            # 4. 加载DeepFM模型
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            checkpoint = torch.load(self.model_path, map_location=device, weights_only=False)
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            
            # 从 state_dict 推断模型超参数（最可靠）
            # hidden_dims: 从 linears.{i}.weight 的 shape 推断
            hidden_dims = []
            for i in range(10):
                key = f'linears.{i}.weight'
                if key in state_dict:
                    hidden_dims.append(state_dict[key].shape[0])
                else:
                    break
            if not hidden_dims:
                hidden_dims = checkpoint.get('hidden_dims', [256, 128, 64])
            print(f"   📐 推断 hidden_dims: {hidden_dims}")
            
            # embedding_size: 从 embeddings.0.weight 的 shape[1] 推断
            emb_size = checkpoint.get('embedding_size', 16)
            if 'embeddings.0.weight' in state_dict:
                emb_size = state_dict['embeddings.0.weight'].shape[1]
            print(f"   📐 推断 embedding_size: {emb_size}")
            
            # num_continuous_features: 从 continuous_linear.weight 推断
            num_cont_features = checkpoint.get('num_continuous_features', 14)
            if 'continuous_linear.weight' in state_dict:
                num_cont_features = state_dict['continuous_linear.weight'].shape[1]
            print(f"   📐 推断 num_continuous_features: {num_cont_features}")
            
            # dropout 数量必须匹配 hidden_dims 数量
            dropout = [0.3] * len(hidden_dims)
            
            # 创建DeepFM模型
            self.hot_start_model = DeepFM(
                feature_sizes=self.hot_start_encoders['feature_sizes'],
                embedding_size=emb_size,
                hidden_dims=hidden_dims,
                dropout=dropout,
                num_continuous_features=num_cont_features,
                use_attention=True,
                use_residual=True,
                use_cuda=torch.cuda.is_available(),
                verbose=False
            )
            
            self.hot_start_model.load_state_dict(state_dict)
            self.hot_start_model.eval()
            print(f"   ✅ 加载DeepFM模型成功（设备: {device}）")
            
            print("   ✅ 热启动推荐器初始化完成（核心模块已就绪）")
            
        except Exception as e:
            print(f"   ⚠️  热启动组件加载失败: {e}")
            print(f"   详细错误: {str(e)}")
            print("   将降级使用冷启动推荐")
            import traceback
            traceback.print_exc()
    
    def detect_user_type(self, user_id: int) -> str:
        """
        检测用户类型
        
        参数:
            user_id: 用户ID
        
        返回:
            'cold_start' 或 'hot_start'
        """
        history_count = 0
        
        # 优先用 _refresh + _get_real_history_count（已包含所有表）
        if self.use_database and self.db_manager:
            try:
                history_count = self._get_real_history_count(user_id)
                print(f"   [DB] 用户 {user_id} 实时借阅记录数: {history_count}")
            except Exception as e:
                print(f"   ⚠️ 数据库查询失败: {e}, 使用缓存")
                history_count = len(self.user_history.get(user_id, []))
        else:
            # 回退到缓存数据
            history_count = len(self.user_history.get(user_id, []))
        
        if history_count < self.min_history_threshold:
            return 'cold_start'
        else:
            return 'hot_start'
    
    def _refresh_user_history(self, user_id: int):
        """实时从数据库刷新指定用户的借阅历史（确保新借阅的书不再被推荐）"""
        if not self.use_database or not self.db_manager:
            return
        try:
            book_ids = []
            with self.db_manager.get_connection() as conn:
                cursor = conn.cursor()
                # 从 interactions 表（历史训练数据）
                cursor.execute("SELECT DISTINCT book_id FROM interactions WHERE user_id = %s", (user_id,))
                for row in cursor.fetchall():
                    bid = row[0] if not isinstance(row, dict) else row.get('book_id')
                    if bid: book_ids.append(int(bid))
                # 从 borrow_records 表（新系统借阅）
                cursor.execute("SELECT DISTINCT book_id FROM borrow_records WHERE user_id = %s", (user_id,))
                for row in cursor.fetchall():
                    bid = row[0] if not isinstance(row, dict) else row.get('book_id')
                    if bid: book_ids.append(int(bid))
                # 从 borrow_requests 表（已审批通过但可能未写入 borrow_records 的）
                try:
                    cursor.execute("SELECT DISTINCT book_id FROM borrow_requests WHERE user_id = %s AND status = 'approved'", (user_id,))
                    for row in cursor.fetchall():
                        bid = row[0] if not isinstance(row, dict) else row.get('book_id')
                        if bid: book_ids.append(int(bid))
                except Exception:
                    pass  # borrow_requests 表可能不存在
                cursor.close()
            
            # 去重并更新缓存
            book_ids = list(set(book_ids))
            old_count = len(self.user_history.get(user_id, []))
            if book_ids:
                self.user_history[user_id] = book_ids
            
            # 同时清除偏好缓存（借阅变化后偏好可能变了）
            if hasattr(self, '_user_pref_cache') and user_id in self._user_pref_cache:
                del self._user_pref_cache[user_id]
            
            if len(book_ids) != old_count:
                print(f"   🔄 刷新用户 {user_id} 借阅历史: {old_count} → {len(book_ids)} 本")
        except Exception as e:
            print(f"   ⚠️ 刷新用户借阅历史失败: {e}")

    def _get_real_history_count(self, user_id: int) -> int:
        """获取用户实时借阅记录数（查所有来源）"""
        if self.use_database and self.db_manager:
            try:
                with self.db_manager.get_connection() as conn:
                    cursor = conn.cursor()
                    total = 0
                    for sql in [
                        "SELECT COUNT(DISTINCT book_id) FROM interactions WHERE user_id = %s",
                        "SELECT COUNT(DISTINCT book_id) FROM borrow_records WHERE user_id = %s",
                        "SELECT COUNT(DISTINCT book_id) FROM borrow_requests WHERE user_id = %s AND status = 'approved'",
                    ]:
                        try:
                            cursor.execute(sql, (user_id,))
                            r = cursor.fetchone()
                            total += int(r[0]) if r and r[0] else 0
                        except Exception:
                            pass
                    cursor.close()
                    if total > 0:
                        return total
            except Exception:
                pass
        return len(self.user_history.get(user_id, []))
    
    def recommend(
        self, 
        user_id: int,
        n: int = 20,
        # 冷启动参数
        selected_books: Optional[List[int]] = None,
        selected_categories: Optional[List[str]] = None,
        selected_authors: Optional[List[str]] = None,
        selected_keywords: Optional[List[str]] = None,
        # 热启动参数
        use_model: str = 'deepfm',
        force_cold_start: bool = False
    ) -> Dict:
        """
        统一推荐接口
        
        参数:
            user_id: 用户ID
            n: 推荐数量
            selected_books: 用户选择的兴趣图书（冷启动）
            selected_categories: 用户选择的兴趣分类（冷启动）
            selected_authors: 用户选择的兴趣作者（冷启动）
            selected_keywords: 用户选择的关键词（冷启动）
            use_model: 使用的模型（热启动）
            force_cold_start: 强制使用冷启动
        
        返回:
            推荐结果字典
        """
        print(f"\n{'='*80}")
        print(f"🎯 混合推荐: user_id={user_id}")
        print(f"{'='*80}")
        
        # 0. 实时刷新该用户的借阅历史（确保新借阅的书不再被推荐）
        self._refresh_user_history(user_id)
        
        # 1. 检测用户类型（实时查询数据库）
        user_type = self.detect_user_type(user_id)
        history_count = self._get_real_history_count(user_id)
        
        print(f"用户类型: {user_type}")
        print(f"历史记录: {history_count} 条")
        
        # 2. 判断使用哪种推荐策略
        if force_cold_start or user_type == 'cold_start':
            print(f"🆕 使用冷启动推荐")
            
            # 检查是否提供了兴趣信息
            has_interests = any([selected_books, selected_categories, selected_authors, selected_keywords])
            
            # DEBUG: 打印输入参数
            print(f"   [DEBUG] Input has_interests={has_interests}")
            print(f"   [DEBUG] selected_books={selected_books}")
            print(f"   [DEBUG] selected_categories={selected_categories}")
            print(f"   [DEBUG] use_database={self.use_database}, db_manager={self.db_manager is not None}")
            
            # 如果没有提供兴趣，尝试从数据库读取用户保存的兴趣
            if not has_interests and self.use_database and self.db_manager:
                try:
                    print("   🔍 从数据库读取用户兴趣...")
                    interests_df = self.db_manager.get_user_interests(user_id)
                    
                    print(f"   [DEBUG] interests_df rows: {len(interests_df)}")
                    
                    if len(interests_df) > 0:
                        print(f"   ✅ 找到 {len(interests_df)} 条兴趣记录")
                        
                        # 解析兴趣
                        selected_categories = []
                        selected_authors = []
                        selected_keywords = []
                        
                        for _, row in interests_df.iterrows():
                            interest_type = row['interest_type']
                            interest_value = row['interest_value']
                            
                            if interest_type == 'category':
                                selected_categories.append(interest_value)
                            elif interest_type == 'author':
                                selected_authors.append(interest_value)
                            elif interest_type == 'keyword':
                                selected_keywords.append(interest_value)
                        
                        has_interests = any([selected_categories, selected_authors, selected_keywords])
                        
                        if has_interests:
                            print(f"   📌 兴趣分类: {selected_categories}")
                            print(f"   📌 兴趣作者: {selected_authors}")
                            print(f"   📌 兴趣关键词: {selected_keywords}")
                    else:
                        print("   ⚠️ 数据库中无此用户兴趣记录")
                except Exception as e:
                    print(f"   ⚠️ 读取用户兴趣失败: {e}")
            
            # 新用户推荐策略：混合多种推荐方式，每种严格限制数量
            interest_recs_final = []
            content_recs_final = []
            popular_recs_final = []
            seen_ids = set()
            
            def add_unique(source_list, recs, source, reason, limit):
                """去重添加，严格限制数量"""
                added = 0
                for rec in recs:
                    bid = rec.get('book_id')
                    if bid not in seen_ids and added < limit:
                        rec['source'] = source
                        rec['reason'] = reason
                        source_list.append(rec)
                        seen_ids.add(bid)
                        added += 1
                return added
            
            # 策略1: 兴趣推荐（40%）
            target_interest = max(3, int(n * 0.4))
            if has_interests:
                print(f"   策略1: 基于兴趣推荐 (目标 {target_interest} 本)")
                try:
                    recs = self.cold_start_recommender.recommend_by_interests(
                        selected_books=selected_books,
                        selected_categories=selected_categories,
                        selected_authors=selected_authors,
                        selected_keywords=selected_keywords,
                        n_recommendations=target_interest + 10
                    )
                    added = add_unique(interest_recs_final, recs, 'interest_based', '基于兴趣标签推荐', target_interest)
                    print(f"   ✅ 兴趣推荐 实际添加 {added} 本")
                except Exception as e:
                    print(f"   ⚠️ 兴趣推荐出错: {e}")
            
            # 策略2: 内容相似推荐（30%）— 从未选择的分类中推荐热门书
            target_content = max(3, int(n * 0.3))
            print(f"   策略2: 内容相似推荐 (目标 {target_content} 本)")
            try:
                if hasattr(self.cold_start_recommender, 'recommend_by_content_similarity'):
                    recs = self.cold_start_recommender.recommend_by_content_similarity(
                        selected_categories=selected_categories or [],
                        n_recommendations=target_content + 10
                    )
                else:
                    # 回退：从不同分类取热门书
                    recs = self.cold_start_recommender.get_popular_books(n=target_content + 10)
                added = add_unique(content_recs_final, recs, 'content_similar', '内容相似推荐', target_content)
                print(f"   ✅ 内容相似 实际添加 {added} 本")
            except Exception as e:
                print(f"   ⚠️ 内容相似推荐失败: {e}")
                # 回退到热门补充
                try:
                    recs = self.cold_start_recommender.get_popular_books(n=target_content + 10)
                    added = add_unique(content_recs_final, recs, 'content_similar', '热门图书推荐', target_content)
                    print(f"   ✅ 回退热门 实际添加 {added} 本")
                except Exception:
                    pass
            
            # 策略3: 热门推荐（30%）
            target_popular = max(3, int(n * 0.3))
            print(f"   策略3: 全局热门推荐 (目标 {target_popular} 本)")
            try:
                recs = self.cold_start_recommender.get_popular_books(n=target_popular + 10)
                added = add_unique(popular_recs_final, recs, 'popular', '热门图书推荐', target_popular)
                print(f"   ✅ 热门推荐 实际添加 {added} 本")
            except Exception as e:
                print(f"   ⚠️ 热门推荐出错: {e}")

            # 交错混合：兴趣-内容-热门-兴趣-内容-热门...
            import itertools
            recommendations = []
            try:
                for group in itertools.zip_longest(interest_recs_final, content_recs_final, popular_recs_final):
                    if group:
                        for rec in group:
                            if rec is not None and len(recommendations) < n:
                                recommendations.append(rec)
            except Exception as e:
                print(f"   ⚠️ 交错混合出错，回退到直接拼接: {e}")
                recommendations = (interest_recs_final + content_recs_final + popular_recs_final)[:n]
            
            result = {
                'user_id': user_id,
                'user_type': 'cold_start',
                'strategy': 'hybrid_cold_start',
                'history_count': history_count,
                'recommendations': recommendations,
                'total': len(recommendations)
            }
        
        else:
            print(f"🔥 使用热启动推荐（多策略融合）")
            
            # 懒加载 DeepFM 模型
            if self.hot_start_model is None:
                self._load_hot_start_components()
            
            recommendations = []
            seen_ids = set()
            
            def add_recs(recs, source, reason_prefix, limit):
                """去重并添加推荐"""
                added = 0
                for rec in recs:
                    bid = rec.get('book_id')
                    if bid not in seen_ids and added < limit:
                        rec['source'] = source
                        if reason_prefix:
                            rec['reason'] = f"{reason_prefix}（{rec.get('reason', '')}）" if rec.get('reason') else reason_prefix
                        recommendations.append(rec)
                        seen_ids.add(bid)
                        added += 1
                return added
            
            # 策略1: DeepFM 模型推荐（40%）
            deepfm_target = max(3, int(n * 0.4))
            if self.hot_start_model is not None:
                print(f"   策略1: DeepFM 模型推荐 (目标 {deepfm_target} 本)")
                # 多生成一些候选，供"换一批"使用
                deepfm_recs = self._deepfm_personalized_recommend(user_id, deepfm_target * 3)
                added = add_recs(deepfm_recs, 'deepfm_model', None, deepfm_target)
                print(f"   ✅ DeepFM 实际添加 {added} 本（候选池 {len(deepfm_recs)} 本）")
            else:
                print("   ⚠️ DeepFM模型未加载，跳过")
            
            # 策略2: 借阅历史偏好推荐（25%）
            history_target = max(2, int(n * 0.25))
            print(f"   策略2: 借阅历史兴趣推荐 (目标 {history_target} 本)")
            history_recs = self._simple_personalized_recommend(user_id, history_target * 3)
            added = add_recs(history_recs, 'interest_history', '基于借阅偏好推荐', history_target)
            print(f"   ✅ 借阅偏好 实际添加 {added} 本")
            
            # 策略3: 兴趣标签推荐（20%）- 从数据库读取用户兴趣
            interest_target = max(2, int(n * 0.2))
            print(f"   策略3: 兴趣标签推荐 (目标 {interest_target} 本)")
            try:
                if self.use_database and self.db_manager:
                    interests_df = self.db_manager.get_user_interests(user_id)
                    if len(interests_df) > 0:
                        cats = [r['interest_value'] for _, r in interests_df.iterrows() if r['interest_type'] == 'category']
                        if cats:
                            interest_recs = self.cold_start_recommender.recommend_by_interests(
                                selected_categories=cats, n_recommendations=interest_target + 5
                            )
                            # 过滤已读
                            user_books = set(self.user_history.get(user_id, []))
                            interest_recs = [r for r in interest_recs if r.get('book_id') not in user_books]
                            added = add_recs(interest_recs, 'interest_based', '基于兴趣标签推荐', interest_target)
                            print(f"   ✅ 兴趣标签 实际添加 {added} 本")
                        else:
                            print("   ⚠️ 无兴趣标签")
                    else:
                        print("   ⚠️ 无兴趣记录")
            except Exception as e:
                print(f"   ⚠️ 兴趣推荐失败: {e}")
            
            # 策略4: 热门图书推荐（15%）- 补足剩余
            popular_target = max(2, n - len(recommendations))
            print(f"   策略4: 热门图书推荐 (目标 {popular_target} 本)")
            popular_recs = self.cold_start_recommender.get_popular_books(n=popular_target + 5)
            user_books = set(self.user_history.get(user_id, []))
            popular_recs = [r for r in popular_recs if r.get('book_id') not in user_books]
            added = add_recs(popular_recs, 'popular', '热门图书推荐', popular_target)
            print(f"   ✅ 热门推荐 实际添加 {added} 本")
            
            recommendations = recommendations[:n]
            
            result = {
                'user_id': user_id,
                'user_type': 'hot_start',
                'strategy': 'deepfm_hybrid',
                'history_count': history_count,
                'recommendations': recommendations,
                'total': len(recommendations)
            }
        
        # 多样性后处理：确保推荐结果覆盖多个分类
        result['recommendations'] = self._diversify_recommendations(result['recommendations'], n)
        result['total'] = len(result['recommendations'])
        
        # 统计各分类分布
        cat_dist = {}
        for rec in result['recommendations']:
            cat = rec.get('category1', rec.get('category', '未知'))
            cat_dist[cat] = cat_dist.get(cat, 0) + 1
        print(f"✅ 推荐完成: {result['total']} 本图书，覆盖 {len(cat_dist)} 个分类")
        print(f"   分类分布: {dict(sorted(cat_dist.items(), key=lambda x: x[1], reverse=True))}")
        print(f"{'='*80}\n")
        
        return result
    
    def _diversify_recommendations(self, recommendations: List[Dict], n: int) -> List[Dict]:
        """
        多样性后处理：确保推荐结果不被单一分类垄断
        
        策略：轮询法 (Round-Robin) 按分类轮流选取
        - 先按分类分桶
        - 从每个桶中轮流取一本，直到凑满 n 本
        - 这样即使某个分类候选很多，也不会超过 ceil(n/分类数) 本
        """
        if len(recommendations) <= 3:
            return recommendations
        
        # 按分类分桶
        buckets = {}
        for rec in recommendations:
            cat = rec.get('category1', rec.get('category', '其他'))
            if not cat:
                cat = '其他'
            if cat not in buckets:
                buckets[cat] = []
            buckets[cat].append(rec)
        
        # 如果只有1个分类，无需多样化
        if len(buckets) <= 1:
            return recommendations[:n]
        
        # 轮询取书
        diversified = []
        seen_ids = set()
        bucket_iters = {cat: iter(books) for cat, books in buckets.items()}
        
        # 多轮轮询直到凑满
        while len(diversified) < n and bucket_iters:
            exhausted = []
            for cat, it in bucket_iters.items():
                if len(diversified) >= n:
                    break
                try:
                    rec = next(it)
                    bid = rec.get('book_id')
                    if bid not in seen_ids:
                        diversified.append(rec)
                        seen_ids.add(bid)
                except StopIteration:
                    exhausted.append(cat)
            # 移除用完的桶
            for cat in exhausted:
                del bucket_iters[cat]
        
        return diversified
    
    def _deepfm_personalized_recommend(self, user_id: int, n: int) -> List[Dict]:
        """
        使用DeepFM模型进行个人化推荐（核心推荐模块）
        
        参数:
            user_id: 用户ID
            n: 推荐数量
        
        返回:
            推荐图书列表
        """
        try:
            # 获取用户历史
            user_books = set(self.user_history.get(user_id, []))
            
            if len(user_books) == 0:
                print("   用户无历史记录，降级到冷启动")
                return self.cold_start_recommender.get_popular_books(n)
            
            # 生成候选图书（未读过的）
            all_book_ids = set(self.hot_start_items_df['book_id'].unique())
            candidate_books = list(all_book_ids - user_books)
            
            if len(candidate_books) == 0:
                print("   所有图书都已借阅，返回热门图书")
                return self.cold_start_recommender.get_popular_books(n)
            
            # 限制候选数量 — 根据用户偏好智能筛选候选集
            if len(candidate_books) > 1000:
                book_borrow_count = self.hot_start_encoders.get('book_borrow_count', {})
                
                # 对新用户：优先选同分类的候选，而非纯热门
                is_new_user = self.hot_start_encoders.get('user_encoder', {}).get(user_id, 1) == 1
                if is_new_user and len(user_books) > 0:
                    # 计算用户偏好分类
                    user_cats = set()
                    for bid in user_books:
                        binfo = self.hot_start_items_df[self.hot_start_items_df['book_id'] == bid]
                        if len(binfo) > 0:
                            c1 = binfo.iloc[0].get('一级分类') or binfo.iloc[0].get('category1', '')
                            if c1: user_cats.add(c1)
                    
                    if user_cats:
                        # 分两部分：同分类的 + 热门的
                        same_cat = []
                        other = []
                        for bid in candidate_books:
                            binfo = self.hot_start_items_df[self.hot_start_items_df['book_id'] == bid]
                            if len(binfo) > 0:
                                c1 = binfo.iloc[0].get('一级分类') or binfo.iloc[0].get('category1', '')
                                if c1 in user_cats:
                                    same_cat.append((bid, book_borrow_count.get(bid, 0)))
                                else:
                                    other.append((bid, book_borrow_count.get(bid, 0)))
                        
                        same_cat.sort(key=lambda x: x[1], reverse=True)
                        other.sort(key=lambda x: x[1], reverse=True)
                        
                        # 60% 同分类 + 40% 其他热门
                        cat_limit = min(600, len(same_cat))
                        other_limit = min(400, 1000 - cat_limit)
                        candidate_books = (
                            [bid for bid, _ in same_cat[:cat_limit]] +
                            [bid for bid, _ in other[:other_limit]]
                        )
                        print(f"   候选集: {cat_limit} 本同分类({user_cats}) + {other_limit} 本其他")
                    else:
                        candidate_books_with_pop = [(bid, book_borrow_count.get(bid, 0)) for bid in candidate_books]
                        candidate_books_with_pop.sort(key=lambda x: x[1], reverse=True)
                        candidate_books = [bid for bid, _ in candidate_books_with_pop[:1000]]
                else:
                    # 老用户或无历史：按热门选候选
                    candidate_books_with_pop = [(bid, book_borrow_count.get(bid, 0)) for bid in candidate_books]
                    candidate_books_with_pop.sort(key=lambda x: x[1], reverse=True)
                    candidate_books = [bid for bid, _ in candidate_books_with_pop[:1000]]
            
            print(f"   生成 {len(candidate_books)} 个候选图书")
            
            # 准备特征
            features_list = []
            book_ids_list = []
            
            for book_id in candidate_books:
                # 构建特征（简化版本）
                features = self._build_features_for_prediction(user_id, book_id)
                if features is not None:
                    features_list.append(features)
                    book_ids_list.append(book_id)
            
            if len(features_list) == 0:
                print("   特征构建失败，降级到协同过滤")
                return self._simple_personalized_recommend(user_id, n)
            
            # 转换为tensor
            X_cat = torch.tensor([f[0] for f in features_list], dtype=torch.long)
            # Xv: 类别特征值，通常全为1（用于FM的加权）
            X_val = torch.ones_like(X_cat, dtype=torch.float32)
            X_cont = torch.tensor([f[1] for f in features_list], dtype=torch.float32)
            
            # 使用DeepFM模型预测
            device = next(self.hot_start_model.parameters()).device
            X_cat = X_cat.to(device)
            X_val = X_val.to(device)
            X_cont = X_cont.to(device)
            
            with torch.no_grad():
                # DeepFM.forward(Xi, Xv, Xc) 需要3个参数
                predictions = self.hot_start_model(X_cat, X_val, X_cont)
                scores = torch.sigmoid(predictions).cpu().numpy().flatten()
            
            # === 个性化重排序 ===
            # 对不在训练集中的用户，DeepFM 的 user_id embedding 是相同的默认值，
            # 导致不同用户获得几乎相同的推荐。通过用户实际借阅偏好加权来区分。
            is_new_user = self.hot_start_encoders.get('user_encoder', {}).get(user_id, 1) == 1
            if is_new_user and len(user_books) > 0:
                # 计算用户的分类偏好
                if not hasattr(self, '_user_pref_cache'):
                    self._user_pref_cache = {}
                if user_id not in self._user_pref_cache:
                    cat1_counts = {}
                    cat2_counts = {}
                    author_set = set()
                    for bid in user_books:
                        binfo = self.hot_start_items_df[self.hot_start_items_df['book_id'] == bid]
                        if len(binfo) > 0:
                            binfo = binfo.iloc[0]
                            c1 = binfo.get('一级分类') or binfo.get('category1', '')
                            c2 = binfo.get('二级分类') or binfo.get('category2', '')
                            a = binfo.get('作者') or binfo.get('author', '')
                            if c1: cat1_counts[c1] = cat1_counts.get(c1, 0) + 1
                            if c2: cat2_counts[c2] = cat2_counts.get(c2, 0) + 1
                            if a: author_set.add(a)
                    total = max(len(user_books), 1)
                    self._user_pref_cache[user_id] = {
                        'cat1': {k: v/total for k, v in cat1_counts.items()},
                        'cat2': {k: v/total for k, v in cat2_counts.items()},
                        'authors': author_set,
                    }
                
                prefs = self._user_pref_cache[user_id]
                print(f"   🎯 新用户偏好加权: cat1={prefs['cat1']}, authors={len(prefs['authors'])}位")
                
                # 加权：匹配用户偏好分类的书 score 大幅提升
                for i, bid in enumerate(book_ids_list):
                    binfo = self.hot_start_items_df[self.hot_start_items_df['book_id'] == bid]
                    if len(binfo) == 0:
                        continue
                    binfo = binfo.iloc[0]
                    c1 = binfo.get('一级分类') or binfo.get('category1', '')
                    c2 = binfo.get('二级分类') or binfo.get('category2', '')
                    a = binfo.get('作者') or binfo.get('author', '')
                    
                    boost = 1.0
                    # 一级分类匹配：最高 +200% 加权（强制个性化）
                    if c1 in prefs['cat1']:
                        boost += 2.0 * prefs['cat1'][c1]
                    # 二级分类匹配：最高 +100%
                    if c2 in prefs['cat2']:
                        boost += 1.0 * prefs['cat2'][c2]
                    # 作者匹配：+80%
                    if a in prefs['authors']:
                        boost += 0.8
                    # 无匹配的惩罚（降低非偏好分类的排名）
                    if c1 and c1 not in prefs['cat1']:
                        boost *= 0.6
                    
                    scores[i] = scores[i] * boost
            
            # 排序并选择Top-N
            top_indices = np.argsort(scores)[::-1][:n]
            
            # 构建推荐结果
            recommendations = []
            for idx in top_indices:
                book_id = book_ids_list[idx]
                score = float(scores[idx])
                
                # 获取图书信息
                book_info = self.hot_start_items_df[self.hot_start_items_df['book_id'] == book_id].iloc[0]
                
                # 兼容中英文列名
                title = book_info.get('title') or book_info.get('题名') or 'Unknown'
                author = book_info.get('author') or book_info.get('作者') or 'Unknown'
                category1 = book_info.get('category1') or book_info.get('一级分类') or 'Unknown'
                category2 = book_info.get('category2') or book_info.get('二级分类') or ''
                publisher = book_info.get('publisher') or book_info.get('出版社') or ''
                
                recommendations.append({
                    'book_id': str(book_id),
                    'title': title,
                    'author': author,
                    'publisher': publisher,
                    'category1': category1,
                    'category2': category2,
                    'score': score,
                    'reason': f"基于DeepFM模型预测（置信度: {min(score, 0.999):.1%}）",
                    'source': 'deepfm_model',
                    'popularity': self.hot_start_encoders.get('book_borrow_count', {}).get(book_id, 0)
                })
            
            print(f"   ✅ DeepFM预测完成，返回 {len(recommendations)} 本推荐")
            return recommendations
            
        except Exception as e:
            print(f"   ❌ DeepFM预测失败: {e}")
            import traceback
            traceback.print_exc()
            print("   降级到协同过滤")
            return self._simple_personalized_recommend(user_id, n)
    
    def _build_features_for_prediction(self, user_id: int, book_id: int):
        """
        为预测构建特征（简化版本）
        
        参数:
            user_id: 用户ID
            book_id: 图书ID
        
        返回:
            (categorical_features, continuous_features) 或 None
        """
        try:
            # 获取图书信息
            book_info = self.hot_start_items_df[self.hot_start_items_df['book_id'] == book_id]
            if len(book_info) == 0:
                return None
            book_info = book_info.iloc[0]
            
            # ========== 10 个分类特征（必须与训练时一致）==========
            # 顺序: user_id, book_id, gender, dept, grade, type, category1, category2, publisher, author
            feature_sizes = self.hot_start_encoders['feature_sizes']
            
            def safe_encode(encoder_name, value, field_idx):
                """安全编码：确保索引在 [0, feature_size-1] 范围内"""
                encoded = self.hot_start_encoders.get(encoder_name, {}).get(value, 1)
                max_idx = feature_sizes[field_idx] - 1 if field_idx < len(feature_sizes) else 100
                return min(max(encoded, 0), max_idx)
            
            categorical_features = [
                safe_encode('user_encoder', user_id, 0),          # user_id_enc
                safe_encode('book_encoder', book_id, 1),          # book_id_enc
                safe_encode('gender_encoder', 'M', 2),            # gender_enc (默认M)
                safe_encode('dept_encoder', 'Unknown', 3),        # dept_enc
                safe_encode('grade_encoder', 'Unknown', 4),       # grade_enc
                safe_encode('type_encoder', 'Unknown', 5),        # type_enc
                safe_encode('category1_encoder', book_info.get('一级分类', 'Unknown'), 6),
                safe_encode('category2_encoder', book_info.get('二级分类', 'Unknown'), 7),
                safe_encode('publisher_encoder', book_info.get('出版社', 'Unknown'), 8),
                safe_encode('author_encoder', book_info.get('作者', 'Unknown'), 9),
            ]
            
            # ========== 24 个连续特征（必须与训练时一致）==========
            user_books_list = self.user_history.get(user_id, [])
            enc = self.hot_start_encoders
            book_pop = enc.get('book_borrow_count', {}).get(book_id, 0)
            book_renews = enc.get('book_renew_count', {}).get(book_id, 0)
            book_users = enc.get('book_unique_users', {}).get(book_id, 0)
            cat1 = book_info.get('一级分类', '')
            cat2 = book_info.get('二级分类', '')
            author = book_info.get('作者', '')
            publisher = book_info.get('出版社', '')
            
            # 优先从编码器读取，若为0则从 user_history 实时计算
            # 这样新用户（不在训练集中的）也能获得真实的偏好特征
            user_borrows = enc.get('user_borrow_count', {}).get(user_id, 0)
            user_renews = enc.get('user_renew_count', {}).get(user_id, 0)
            user_cat1_pref = enc.get('user_category1_pref', {}).get((user_id, cat1), 0)
            user_cat2_pref = enc.get('user_category2_pref', {}).get((user_id, cat2), 0)
            
            if user_borrows == 0 and len(user_books_list) > 0:
                # 新用户：从 user_history + items_df 实时计算特征
                user_borrows = len(user_books_list)
                
                # 计算用户对各分类的偏好（借阅过的书中该分类占比）
                if not hasattr(self, '_user_pref_cache'):
                    self._user_pref_cache = {}
                
                cache_key = user_id
                if cache_key not in self._user_pref_cache:
                    cat1_counts = {}
                    cat2_counts = {}
                    author_set = set()
                    publisher_set = set()
                    for bid in user_books_list:
                        binfo = self.hot_start_items_df[self.hot_start_items_df['book_id'] == bid]
                        if len(binfo) > 0:
                            binfo = binfo.iloc[0]
                            c1 = binfo.get('一级分类') or binfo.get('category1', '')
                            c2 = binfo.get('二级分类') or binfo.get('category2', '')
                            a = binfo.get('作者') or binfo.get('author', '')
                            p = binfo.get('出版社') or binfo.get('publisher', '')
                            if c1: cat1_counts[c1] = cat1_counts.get(c1, 0) + 1
                            if c2: cat2_counts[c2] = cat2_counts.get(c2, 0) + 1
                            if a: author_set.add(a)
                            if p: publisher_set.add(p)
                    self._user_pref_cache[cache_key] = {
                        'cat1': cat1_counts, 'cat2': cat2_counts,
                        'authors': author_set, 'publishers': publisher_set,
                    }
                
                prefs = self._user_pref_cache[cache_key]
                total = max(len(user_books_list), 1)
                user_cat1_pref = prefs['cat1'].get(cat1, 0) / total
                user_cat2_pref = prefs['cat2'].get(cat2, 0) / total
                user_author_match = 1.0 if author in prefs['authors'] else 0.0
                user_publisher_match = 1.0 if publisher in prefs['publishers'] else 0.0
                user_diversity = len(prefs['cat1']) / max(total, 1)
            else:
                user_author_match = 1.0 if author in [b for b in user_books_list] else 0.0
                user_publisher_match = 0.0
                user_diversity = float(enc.get('user_diversity', {}).get(user_id, 0))
            
            continuous_features = [
                0.0,                                                    # renew_count (本次)
                float(user_borrows),                                     # user_total_borrows
                float(user_renews),                                      # user_total_renews
                float(book_pop),                                         # book_popularity
                float(enc.get('user_book_renew', {}).get((user_id, book_id), 0)),  # user_book_renews
                float(user_cat1_pref),                                   # user_cat1_pref
                float(user_cat2_pref),                                   # user_cat2_pref
                float(user_author_match),                                # user_author_match
                float(user_publisher_match),                             # user_publisher_match
                float(enc.get('user_borrow_freq', {}).get(user_id, len(user_books_list) / 30.0)),  # user_borrow_freq
                float(user_diversity),                                   # user_diversity
                float(enc.get('user_interval_std', {}).get(user_id, 0)), # user_interval_std
                float(enc.get('book_popularity_trend', {}).get(book_id, 0)),  # book_trend
                float(enc.get('book_avg_renew_rate', {}).get(book_id, 0)),    # book_renew_rate
                float(enc.get('user_dept_cat_pref', {}).get(('Unknown', cat1), 0)),   # dept_cat_pref
                float(enc.get('user_dept_cat2_pref', {}).get(('Unknown', cat2), 0)),  # dept_cat2_pref
                float(enc.get('user_grade_cat_pref', {}).get(('Unknown', cat1), 0)),  # grade_cat_pref
                float(len(user_books_list)),                             # recent_30d_borrows (简化)
                float(min(len(user_books_list), 3)),                     # recent_7d_borrows (简化)
                30.0,                                                    # days_since_last_borrow
                0.0,                                                    # borrow_acceleration
                0.0,                                                    # user_dept_similarity
                float(book_pop / max(book_users, 1)) if book_users else 0.0,  # book_dept_popularity
                0.0,                                                    # book_cf_score
            ]
            
            # 归一化（norm_params 格式: {feature_name: {'mean': float, 'std': float}}）
            if self.hot_start_norm_params:
                feature_names = list(self.hot_start_norm_params.keys())
                normalized = []
                for i, val in enumerate(continuous_features):
                    if i < len(feature_names):
                        params = self.hot_start_norm_params[feature_names[i]]
                        mean = params.get('mean', 0)
                        std = params.get('std', 1)
                        normalized.append((val - mean) / max(std, 1e-8))
                    else:
                        normalized.append(val)
                continuous_features = normalized
            
            return (categorical_features, continuous_features)
            
        except Exception as e:
            print(f"   特征构建失败: {e}")
            return None
    
    def _simple_personalized_recommend(self, user_id: int, n: int) -> List[Dict]:
        """
        基于借阅历史的个性化推荐
        从用户借过的书中提取偏好分类，推荐同分类的其他书
        """
        # 获取用户历史
        user_books = set(self.user_history.get(user_id, []))
        
        if len(user_books) == 0:
            return self.cold_start_recommender.get_popular_books(n)
        
        # 获取用户偏好分类 -- 从图书数据中查找借过的书的分类
        user_categories = []
        
        # 方法1：从 interactions_df 直接获取（如果有分类列）
        user_interactions = self.interactions_df[self.interactions_df['user_id'] == user_id]
        for col in ['一级分类', 'category1']:
            if col in user_interactions.columns:
                cats = user_interactions[col].dropna().value_counts().head(3).index.tolist()
                user_categories.extend(cats)
                break
        
        # 方法2：如果没有分类列，从图书数据中查找
        if not user_categories:
            items_df = getattr(self, 'hot_start_items_df', None)
            if items_df is None:
                # 用冷启动推荐器的数据
                items_df = getattr(self.cold_start_recommender, 'items_df', None)
            
            if items_df is not None:
                cat_col = '一级分类' if '一级分类' in items_df.columns else 'category1' if 'category1' in items_df.columns else None
                if cat_col:
                    borrowed_books_df = items_df[items_df['book_id'].isin(user_books)]
                    if len(borrowed_books_df) > 0:
                        user_categories = borrowed_books_df[cat_col].dropna().value_counts().head(3).index.tolist()
        
        print(f"   用户偏好分类: {user_categories}")
        
        # 基于分类推荐
        if len(user_categories) > 0:
            recommendations = self.cold_start_recommender.recommend_by_interests(
                selected_categories=user_categories,
                n_recommendations=n * 2  # 多生成一些，用于过滤
            )
            
            # 过滤掉已读的书
            filtered_recommendations = [
                rec for rec in recommendations 
                if rec['book_id'] not in user_books
            ][:n]
            
            # 更新理由和来源
            for rec in filtered_recommendations:
                rec['reason'] = f"基于您的阅读偏好（{', '.join(user_categories[:2])}）"
                rec['source'] = 'personalized_cf'
            
            return filtered_recommendations
        else:
            # 降级到热门推荐
            return self.cold_start_recommender.get_popular_books(n)
    
    def get_diversity_samples(self, n_per_category: int = 5) -> List[Dict]:
        """
        获取多样化图书样本（用于兴趣收集页面）
        
        参数:
            n_per_category: 每个分类的图书数量
        
        返回:
            多样化图书列表
        """
        return self.cold_start_recommender.generate_diversity_samples(
            n_per_category=n_per_category
        )
    
    def get_category_stats(self) -> Dict:
        """
        获取分类统计信息
        
        返回:
            分类统计字典
        """
        return self.cold_start_recommender.get_category_stats()
    
    def get_user_profile(self, user_id: int) -> Dict:
        """
        获取用户画像
        
        参数:
            user_id: 用户ID
        
        返回:
            用户画像字典
        """
        user_type = self.detect_user_type(user_id)
        history_count = len(self.user_history.get(user_id, []))
        
        profile = {
            'user_id': user_id,
            'user_type': user_type,
            'history_count': history_count,
            'borrowed_books': self.user_history.get(user_id, [])[:10]  # 最近10本
        }
        
        # 如果是老用户，添加偏好信息
        if user_type == 'hot_start':
            user_interactions = self.interactions_df[self.interactions_df['user_id'] == user_id]
            
            if '一级分类' in user_interactions.columns:
                profile['favorite_categories'] = user_interactions['一级分类'].value_counts().head(5).to_dict()
            
            if '作者' in user_interactions.columns:
                profile['favorite_authors'] = user_interactions['作者'].value_counts().head(5).to_dict()
        
        return profile


def test_hybrid_recommender():
    """测试混合推荐器"""
    print("=" * 80)
    print("🧪 测试混合推荐模块")
    print("=" * 80)
    
    # 初始化
    recommender = HybridRecommender()
    
    # 1. 测试新用户（冷启动 - 无兴趣输入）
    print("\n" + "=" * 80)
    print("测试1: 新用户 - 无兴趣输入（全局热门）")
    print("=" * 80)
    new_user_id = 999999  # 假设这是个新用户
    result = recommender.recommend(user_id=new_user_id, n=5)
    print(f"\n推荐结果:")
    for i, book in enumerate(result['recommendations'][:3], 1):
        print(f"{i}. 《{book['title']}》 - {book['author']}")
        print(f"   理由: {book['reason']}")
    
    # 2. 测试新用户（冷启动 - 有兴趣输入）
    print("\n" + "=" * 80)
    print("测试2: 新用户 - 基于兴趣推荐")
    print("=" * 80)
    result = recommender.recommend(
        user_id=new_user_id,
        n=5,
        selected_categories=["计算机科学", "哲学"],
        selected_keywords=["Python"]
    )
    print(f"\n推荐结果:")
    for i, book in enumerate(result['recommendations'][:3], 1):
        print(f"{i}. 《{book['title']}》")
        print(f"   理由: {book['reason']}")
    
    # 3. 测试老用户（热启动）
    print("\n" + "=" * 80)
    print("测试3: 老用户 - 个人化推荐")
    print("=" * 80)
    # 从历史数据中选择一个活跃用户
    active_users = [uid for uid, history in recommender.user_history.items() if len(history) >= 5]
    if len(active_users) > 0:
        old_user_id = active_users[0]
        result = recommender.recommend(user_id=old_user_id, n=5)
        print(f"\n推荐结果:")
        for i, book in enumerate(result['recommendations'][:3], 1):
            print(f"{i}. 《{book['title']}》")
            print(f"   理由: {book['reason']}")
    
    # 4. 测试用户画像
    print("\n" + "=" * 80)
    print("测试4: 用户画像")
    print("=" * 80)
    if len(active_users) > 0:
        profile = recommender.get_user_profile(old_user_id)
        print(f"\n用户ID: {profile['user_id']}")
        print(f"用户类型: {profile['user_type']}")
        print(f"历史记录: {profile['history_count']} 条")
        if 'favorite_categories' in profile:
            print(f"喜欢的分类: {list(profile['favorite_categories'].keys())[:3]}")
    
    # 5. 测试多样化样本
    print("\n" + "=" * 80)
    print("测试5: 多样化图书样本（用于兴趣收集）")
    print("=" * 80)
    samples = recommender.get_diversity_samples(n_per_category=2)
    print(f"\n样本数量: {len(samples)}")
    print(f"样本示例（前3本）:")
    for i, book in enumerate(samples[:3], 1):
        print(f"{i}. 《{book['title']}》 - {book['category1']}")
    
    print("\n" + "=" * 80)
    print("✅ 测试完成！")
    print("=" * 80)


if __name__ == '__main__':
    test_hybrid_recommender()
