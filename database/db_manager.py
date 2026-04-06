"""
数据库管理器
提供数据库访问的统一接口
"""
import pymysql
import pandas as pd
from contextlib import contextmanager
from typing import List, Optional, Dict, Any
from .db_config import DB_CONFIG


class DatabaseManager:
    """数据库管理器"""
    
    def __init__(self, config: Dict = None):
        """
        初始化数据库管理器
        
        Args:
            config: 数据库配置字典，如果为None则使用默认配置
        """
        self.config = config or DB_CONFIG
        self._test_connection()
    
    def _test_connection(self):
        """测试数据库连接"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                cursor.close()
            print(f"[OK] Database connected: {self.config['database']}")
        except Exception as e:
            print(f"[ERROR] Database connection failed: {e}")
            print(f"   Config: host={self.config['host']}, database={self.config['database']}")
            raise
    
    @contextmanager
    def get_connection(self):
        """
        获取数据库连接（上下文管理器）
        
        Yields:
            pymysql.Connection: 数据库连接对象
        """
        conn = pymysql.connect(**self.config)
        try:
            yield conn
        finally:
            conn.close()
    
    # ==================== 图书相关操作 ====================
    
    def get_all_books(self) -> pd.DataFrame:
        """
        获取所有图书数据
        
        Returns:
            pd.DataFrame: 图书数据框
        """
        with self.get_connection() as conn:
            sql = """
                SELECT book_id, title, author, publisher, 
                       category1, category2
                FROM books
                ORDER BY book_id
            """
            return pd.read_sql(sql, conn)
    
    def get_books_by_ids(self, book_ids: List[int]) -> pd.DataFrame:
        """
        根据图书ID列表获取图书信息
        
        Args:
            book_ids: 图书ID列表
            
        Returns:
            pd.DataFrame: 图书数据框
        """
        if not book_ids:
            return pd.DataFrame()
        
        with self.get_connection() as conn:
            placeholders = ','.join(['%s'] * len(book_ids))
            sql = f"""
                SELECT book_id, title, author, publisher, 
                       category1, category2
                FROM books 
                WHERE book_id IN ({placeholders})
            """
            return pd.read_sql(sql, conn, params=book_ids)
    
    def get_books_by_category(self, category: str, category_level: int = 1) -> pd.DataFrame:
        """
        根据分类获取图书
        
        Args:
            category: 分类名称
            category_level: 分类级别（1或2）
            
        Returns:
            pd.DataFrame: 图书数据框
        """
        with self.get_connection() as conn:
            column = 'category1' if category_level == 1 else 'category2'
            sql = f"""
                SELECT book_id, title, author, publisher, 
                       category1, category2
                FROM books 
                WHERE {column} = %s
            """
            return pd.read_sql(sql, conn, params=[category])
    
    def search_books(self, keyword: str, limit: int = 100) -> pd.DataFrame:
        """
        搜索图书（书名、作者）
        
        Args:
            keyword: 搜索关键词
            limit: 返回结果数量限制
            
        Returns:
            pd.DataFrame: 图书数据框
        """
        with self.get_connection() as conn:
            sql = """
                SELECT book_id, title, author, publisher, 
                       category1, category2
                FROM books 
                WHERE title LIKE %s OR author LIKE %s
                LIMIT %s
            """
            pattern = f'%{keyword}%'
            return pd.read_sql(sql, conn, params=[pattern, pattern, limit])
    
    def get_incomplete_books(self, limit=1000):
        """获取信息不全的图书列表"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            sql = """
                SELECT * FROM books
                WHERE author IS NULL OR publisher IS NULL
                LIMIT %s
            """
            cursor.execute(sql, [limit])
            books = cursor.fetchall()
            return books
    
    # ==================== 用户相关操作 ====================
    
    def get_all_users(self) -> pd.DataFrame:
        """
        获取所有用户数据
        
        Returns:
            pd.DataFrame: 用户数据框
        """
        with self.get_connection() as conn:
            sql = """
                SELECT user_id, gender, department, grade, user_type
                FROM users
                ORDER BY user_id
            """
            return pd.read_sql(sql, conn)

    def get_user_by_id(self, user_id: int) -> Optional[Dict]:
        """
        根据用户ID获取用户信息
        
        Args:
            user_id: 用户ID
            
        Returns:
            Dict: 用户信息字典，如果不存在返回None
        """
        with self.get_connection() as conn:
            cursor = conn.cursor(pymysql.cursors.DictCursor)
            sql = "SELECT * FROM users WHERE user_id = %s"
            cursor.execute(sql, [user_id])
            result = cursor.fetchone()
            cursor.close()
            return result
    
    # ==================== 借阅记录相关操作 ====================
    
    def get_all_interactions(self) -> pd.DataFrame:
        """
        获取所有借阅记录
        
        Returns:
            pd.DataFrame: 借阅记录数据框
        """
        with self.get_connection() as conn:
            sql = """
                SELECT inter_id, user_id, book_id, 
                       borrow_time, return_time, renew_time, renew_count
                FROM interactions
                ORDER BY borrow_time DESC
            """
            return pd.read_sql(sql, conn, parse_dates=['borrow_time', 'return_time', 'renew_time'])
    
    def get_user_interactions(self, user_id: int) -> pd.DataFrame:
        """
        获取指定用户的借阅记录
        
        Args:
            user_id: 用户ID
            
        Returns:
            pd.DataFrame: 借阅记录数据框
        """
        with self.get_connection() as conn:
            sql = """
                SELECT i.inter_id, i.user_id, i.book_id,
                       i.borrow_time, i.return_time, i.renew_time, i.renew_count,
                       b.title, b.author, b.category1, b.category2
                FROM interactions i
                JOIN books b ON i.book_id = b.book_id
                WHERE i.user_id = %s
                ORDER BY i.borrow_time DESC
            """
            return pd.read_sql(sql, conn, params=[user_id])
    
    def get_book_interactions(self, book_id: int) -> pd.DataFrame:
        """
        获取指定图书的借阅记录
        
        Args:
            book_id: 图书ID
            
        Returns:
            pd.DataFrame: 借阅记录数据框
        """
        with self.get_connection() as conn:
            sql = """
                SELECT i.*, u.gender, u.department, u.grade, u.user_type
                FROM interactions i
                JOIN users u ON i.user_id = u.user_id
                WHERE i.book_id = %s
                ORDER BY i.borrow_time DESC
            """
            return pd.read_sql(sql, conn, params=[book_id])
    
    def add_interaction(self, user_id: int, book_id: int, 
                       borrow_time: str, return_time: str = None) -> int:
        """
        添加借阅记录
        
        Args:
            user_id: 用户ID
            book_id: 图书ID
            borrow_time: 借阅时间
            return_time: 还书时间（可选）
            
        Returns:
            int: 新插入记录的ID
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            sql = """
                INSERT INTO interactions (user_id, book_id, borrow_time, return_time)
                VALUES (%s, %s, %s, %s)
            """
            cursor.execute(sql, (user_id, book_id, borrow_time, return_time))
            conn.commit()
            last_id = cursor.lastrowid
            cursor.close()
            return last_id
    
    # ==================== 用户兴趣相关操作 ====================
    
    def get_user_interests(self, user_id: int) -> pd.DataFrame:
        """
        获取用户的兴趣列表
        
        Args:
            user_id: 用户ID
            
        Returns:
            pd.DataFrame: 兴趣数据框
        """
        with self.get_connection() as conn:
            sql = """
                SELECT interest_type, interest_value, score
                FROM user_interests
                WHERE user_id = %s
                ORDER BY score DESC
            """
            return pd.read_sql(sql, conn, params=[user_id])
    
    def save_user_interests(self, user_id: int, interests: List[Dict[str, Any]]):
        """
        保存用户兴趣（替换模式：先删除旧兴趣，再插入新兴趣）
        
        Args:
            user_id: 用户ID
            interests: 兴趣列表，每个元素为 {'type': 'book/category/author/keyword', 'value': '...', 'score': 1.0}
        """
        if not interests:
            return
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # 先删除该用户的所有旧兴趣
            cursor.execute("DELETE FROM user_interests WHERE user_id = %s", [user_id])
            
            # 再插入新兴趣
            sql = """
                INSERT INTO user_interests 
                (user_id, interest_type, interest_value, score)
                VALUES (%s, %s, %s, %s)
            """
            values = [
                (user_id, interest['type'], interest['value'], interest.get('score', 1.0))
                for interest in interests
            ]
            cursor.executemany(sql, values)
            conn.commit()
            cursor.close()
            print(f"✅ 替换保存用户 {user_id} 的 {len(interests)} 条兴趣记录（旧兴趣已清除）")
    
    # ==================== 统计相关操作 ====================
    
    def get_popular_books(self, limit: int = 100) -> pd.DataFrame:
        """
        获取热门图书
        
        Args:
            limit: 返回数量
            
        Returns:
            pd.DataFrame: 热门图书数据框
        """
        with self.get_connection() as conn:
            sql = f"""
                SELECT * FROM v_popular_books
                LIMIT {limit}
            """
            return pd.read_sql(sql, conn)
    
    def get_category_stats(self) -> pd.DataFrame:
        """
        获取分类统计
        
        Returns:
            pd.DataFrame: 分类统计数据框
        """
        with self.get_connection() as conn:
            sql = "SELECT * FROM v_category_stats"
            return pd.read_sql(sql, conn)
    
    def get_user_borrow_stats(self, limit: int = 100) -> pd.DataFrame:
        """
        获取用户借阅统计
        
        Args:
            limit: 返回数量
            
        Returns:
            pd.DataFrame: 用户借阅统计数据框
        """
        with self.get_connection() as conn:
            sql = f"""
                SELECT * FROM v_user_borrow_stats
                LIMIT {limit}
            """
            return pd.read_sql(sql, conn)
    
    # ==================== 工具方法 ====================
    
    def execute_query(self, sql: str, params: tuple = None) -> pd.DataFrame:
        """
        执行自定义SQL查询
        
        Args:
            sql: SQL查询语句
            params: 查询参数
            
        Returns:
            pd.DataFrame: 查询结果
        """
        with self.get_connection() as conn:
            return pd.read_sql(sql, conn, params=params)
    
    def get_database_stats(self) -> Dict[str, Any]:
        """
        获取数据库统计信息
        
        Returns:
            Dict: 统计信息字典
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            stats = {}
            
            # 图书总数
            cursor.execute("SELECT COUNT(*) FROM books")
            stats['total_books'] = cursor.fetchone()[0]
            
            # 用户总数
            cursor.execute("SELECT COUNT(*) FROM users")
            stats['total_users'] = cursor.fetchone()[0]
            
            # 借阅记录总数
            cursor.execute("SELECT COUNT(*) FROM interactions")
            stats['total_interactions'] = cursor.fetchone()[0]
            
            # 用户兴趣记录总数
            cursor.execute("SELECT COUNT(*) FROM user_interests")
            stats['total_interests'] = cursor.fetchone()[0]
            
            cursor.close()
            
            return stats


# 创建全局数据库管理器实例
_db_manager = None

def get_db_manager() -> DatabaseManager:
    """
    获取全局数据库管理器实例（单例模式）
    
    Returns:
        DatabaseManager: 数据库管理器实例
    """
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager
