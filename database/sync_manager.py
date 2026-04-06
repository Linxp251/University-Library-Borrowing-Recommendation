"""
数据同步管理器
负责在MySQL数据库和CSV文件之间保持数据一致性
"""
import os
import pandas as pd
import time
from typing import List, Dict, Any, Optional
from .db_manager import get_db_manager, DatabaseManager

class SyncManager:
    def __init__(self, data_dir='processed_data'):
        self.data_dir = data_dir
        self.db_manager = get_db_manager()
        self.files = {
            'interactions': os.path.join(data_dir, 'interactions.csv'),
            'users': os.path.join(data_dir, 'users.csv'),
            'items': os.path.join(data_dir, 'items.csv'),
            'user_interests': os.path.join(data_dir, 'user_interests.csv')
        }
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            
    def add_interaction(self, user_id: int, book_id: int, 
                       borrow_time: str = None, return_time: str = None) -> bool:
        success = True
        if not borrow_time:
            borrow_time = time.strftime('%Y-%m-%d %H:%M:%S')
        try:
            inter_id = self.db_manager.add_interaction(
                user_id, book_id, borrow_time, return_time
            )
            print(f"✅ [DB] 借阅记录已添加 (ID: {inter_id})")
        except Exception as e:
            print(f"❌ [DB] 借阅记录添加失败: {e}")
            success = False
            inter_id = -1
        try:
            csv_data = {
                'user_id': user_id,
                'book_id': book_id,
                'borrow_time': borrow_time,
                'return_time': return_time,
                'inter_id': inter_id
            }
            if 'timestamp' not in csv_data:
                try:
                    csv_data['timestamp'] = int(time.mktime(time.strptime(borrow_time, '%Y-%m-%d %H:%M:%S')))
                except:
                    csv_data['timestamp'] = int(time.time())
            self._append_to_csv('interactions', csv_data)
            print(f"✅ [CSV] 借阅记录已同步")
        except Exception as e:
            print(f"❌ [CSV] 借阅记录同步失败: {e}")
        return success

    def save_user_interests(self, user_id: int, interests: List[Dict[str, Any]]) -> bool:
        if not interests:
            return True
        success = True
        try:
            self.db_manager.save_user_interests(user_id, interests)
            print(f"✅ [DB] 用户 {user_id} 的 {len(interests)} 条兴趣已保存")
        except Exception as e:
            print(f"❌ [DB] 兴趣保存失败: {e}")
            success = False
        try:
            for interest in interests:
                self._append_to_csv('user_interests', {
                    'user_id': user_id,
                    'interest_type': interest['type'],
                    'interest_value': interest['value'],
                    'score': interest.get('score', 1.0),
                    'timestamp': int(time.time())
                })
            print(f"✅ [CSV] 兴趣数据已同步")
        except Exception as e:
            print(f"❌ [CSV] 兴趣同步失败: {e}")
        return success

    def sync_db_to_csv(self):
        print("🔄 开始全量同步：DB -> CSV")
        try:
            print("   同步图书数据...")
            books = self.db_manager.get_all_books()
            books.to_csv(self.files['items'], index=False)
            print("   同步用户数据...")
            users = self.db_manager.get_all_users()
            users.to_csv(self.files['users'], index=False)
            print("   同步借阅记录...")
            interactions = self.db_manager.get_all_interactions()
            interactions.to_csv(self.files['interactions'], index=False)
            print("✅ 全量同步完成！CSV文件已更新为最新数据库状态。")
            return True
        except Exception as e:
            print(f"❌ 全量同步失败: {e}")
            return False

    def _append_to_csv(self, file_key: str, data: Dict[str, Any]):
        """追加一行数据到CSV"""
        file_path = self.files.get(file_key)
        if not file_path:
            return
            
        # 映射字典：内部字段 -> CSV列名
        # 如果CSV列名是中文，需要映射。如果CSV不存在，使用默认英文
        column_mapping = {
            'interactions': {
                'borrow_time': '借阅时间',
                'return_time': '还书时间',
                'renew_time': '续借时间',
                'renew_count': '续借次数',
                'title': '题名',
                'author': '作者'
            }
        }
        
        # 1. 读取现有CSV的Header（如果存在）
        existing_columns = []
        if os.path.exists(file_path):
            try:
                # 尝试读取第一行获取列名
                df_header = pd.read_csv(file_path, nrows=0)
                existing_columns = df_header.columns.tolist()
            except:
                pass
        
        # 2. 准备写入的数据
        write_data = data.copy()
        
        # 如果有列映射，且目标CSV存在对应中文列，则进行重命名
        mapping = column_mapping.get(file_key, {})
        if existing_columns:
            # 只保留在CSV中存在的列，或者必须的列
            final_data = {}
            
            # 反向映射：CSV列 -> 内部数据
            for csv_col in existing_columns:
                # 1. 直接匹配
                if csv_col in write_data:
                    final_data[csv_col] = write_data[csv_col]
                # 2. 通过映射匹配
                else:
                    # 查找是否有内部字段映射到这个CSV列
                    internal_key = None
                    for k, v in mapping.items():
                        if v == csv_col:
                            internal_key = k
                            break
                    
                    if internal_key and internal_key in write_data:
                        final_data[csv_col] = write_data[internal_key]
                    else:
                        # 缺失字段填空
                        final_data[csv_col] = None
            
            # 使用调整后的数据创建DataFrame，确保顺序一致
            df = pd.DataFrame([final_data])
            # 确保列顺序与文件一致
            df = df[existing_columns]
            
        else:
            # 文件不存在，直接写入，可以应用映射以生成中文列名（如果需要）
            # 这里为了简单，新文件使用英文列名，或者应用映射
            # 简单起见，直接写入
            df = pd.DataFrame([write_data])

        header = not os.path.exists(file_path)
        try:
            df.to_csv(file_path, mode='a', header=header, index=False)
        except Exception as e:
            print(f"CSV Write Error: {e}")
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            df.to_csv(file_path, mode='a', header=header, index=False)

_sync_manager = None
def get_sync_manager(data_dir='processed_data') -> SyncManager:
    global _sync_manager
    if _sync_manager is None:
        _sync_manager = SyncManager(data_dir)
    return _sync_manager
