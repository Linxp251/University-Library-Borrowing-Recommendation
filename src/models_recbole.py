import os
from typing import Dict, Iterable, List, Set
import pandas as pd

from .data_utils import ensure_dir

# SciPy dok_matrix _update 兼容补丁（RecBole旧逻辑在新SciPy中缺失）
try:
    import scipy.sparse as _sps
    if not hasattr(_sps.dok_matrix, '_update'):
        def _dok_update(self, other):  # type: ignore
            try:
                other = other.tocoo()
            except Exception:
                return
            for i, j, v in zip(other.row, other.col, other.data):
                self[i, j] = self[i, j] + v
        _sps.dok_matrix._update = _dok_update  # type: ignore
except Exception:
    pass

try:
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.data.interaction import Interaction
    from recbole.model.general_recommender import BPR, LightGCN
    from recbole.model.sequential_recommender import SASRec
    from recbole.trainer import Trainer
    import torch
except Exception:  # pragma: no cover
    Config = None
    create_dataset = None
    data_preparation = None
    Interaction = None
    BPR = None
    LightGCN = None
    SASRec = None
    Trainer = None
    torch = None


class RecBoleRecommender:
    def __init__(
        self,
        model_name: str = 'BPR',
        work_dir: str = './recbole_data',
        epochs: int = 20,
        embed_dim: int = 64,
        use_gpu: bool = False,
        lgn_layers: int = 3,
        reg_weight: float = 1e-5,
        learning_rate: float = 1e-3,
        max_seq_len: int = 50,
        loss_type: str = 'CE',
        seed: int = 42,
    ):
        self.model_name = model_name
        self.work_dir = work_dir
        self.epochs = epochs
        self.embed_dim = embed_dim
        self.use_gpu = use_gpu and (torch is not None and torch.cuda.is_available())
        self.lgn_layers = lgn_layers
        self.reg_weight = reg_weight
        self.learning_rate = learning_rate
        self.max_seq_len = max_seq_len
        self.loss_type = loss_type
        self.seed = seed
        self.config = None
        self.model = None
        self.dataset = None
        self.uid_map = None
        self.iid_map = None
        self.available = Config is not None
        self.has_timestamp = False

    def _write_atomic(self, train_df: pd.DataFrame, items_df: pd.DataFrame = None, users_df: pd.DataFrame = None) -> str:
        dataset_name = 'lib_inter'
        dataset_dir = os.path.join(self.work_dir, dataset_name)
        ensure_dir(dataset_dir)
        inter_path = os.path.join(dataset_dir, f'{dataset_name}.inter')
        # 写入timestamp（若有借阅时间）供序列模型使用
        self.has_timestamp = False
        if '借阅时间' in train_df.columns:
            try:
                ts = pd.to_datetime(train_df['借阅时间'], errors='coerce')
                train_df = train_df.copy()
                train_df['_ts_'] = (ts.view('int64') // 10**9).fillna(0).astype(int)
                self.has_timestamp = True
            except Exception:
                self.has_timestamp = False
        with open(inter_path, 'w', encoding='utf-8') as f:
            if self.has_timestamp:
                f.write('user_id:token\titem_id:token\tlabel:float\ttimestamp:float\n')
                for _, row in train_df.iterrows():
                    ts_val = float(row['_ts_']) if '_ts_' in row else 0.0
                    f.write(f"{int(row['user_id'])}\t{int(row['book_id'])}\t1.0\t{ts_val}\n")
            else:
                f.write('user_id:token\titem_id:token\tlabel:float\n')
                for _, row in train_df.iterrows():
                    f.write(f"{int(row['user_id'])}\t{int(row['book_id'])}\t1.0\n")
        # 若模型为DeepFM，写入 user 与 item 特征文件（尽量使用可用的人口学与物品元数据）
        name_upper = (self.model_name or '').upper()
        if name_upper == 'DEEPFM':
            # user side
            try:
                import pandas as _pd
                def _tok(x):
                    try:
                        s = str(x)
                        # 将非 ASCII 字符替换为下划线，避免GBK解码问题
                        return ''.join(ch if ord(ch) < 128 else '_' for ch in s)
                    except Exception:
                        return 'UNK'
                ucols = ['user_id']
                ufeat_cols = []
                # 优先 users_df，其次从 train_df 推断
                udf = None
                if users_df is not None and not users_df.empty and 'user_id' in users_df.columns:
                    udf = users_df.copy()
                    if 'user_id' not in udf.columns and '借阅人' in udf.columns:
                        udf = udf.rename(columns={'借阅人': 'user_id'})
                    # 只保留必要列
                    keep = ['user_id']
                    if '性别' in udf.columns:
                        udf['gender'] = udf['性别'].astype(str)
                        keep.append('gender'); ufeat_cols.append('gender')
                    if 'DEPT' in udf.columns:
                        udf['dept'] = udf['DEPT'].astype(str)
                        keep.append('dept'); ufeat_cols.append('dept')
                    udf = udf[keep].drop_duplicates(subset=['user_id'])
                else:
                    # 从train_df聚合
                    cols = ['user_id']
                    if '性别' in train_df.columns:
                        cols.append('性别')
                    if 'DEPT' in train_df.columns:
                        cols.append('DEPT')
                    udf = train_df[cols].dropna(subset=['user_id']).copy()
                    udf = udf.groupby('user_id').agg(lambda s: s.dropna().astype(str).iloc[0] if s.dropna().size>0 else '').reset_index()
                    if '性别' in udf.columns:
                        udf['gender'] = udf['性别'].astype(str); ufeat_cols.append('gender')
                    if 'DEPT' in udf.columns:
                        udf['dept'] = udf['DEPT'].astype(str); ufeat_cols.append('dept')
                    udf = udf[['user_id'] + ufeat_cols] if ufeat_cols else udf[['user_id']]
                user_path = os.path.join(dataset_dir, f'{dataset_name}.user')
                with open(user_path, 'w', encoding='utf-8') as fu:
                    header = ['user_id:token'] + [f'{c}:token' for c in ufeat_cols]
                    fu.write('\t'.join(header) + '\n')
                    for _, r in udf.iterrows():
                        row = [str(int(r['user_id']))]
                        for c in ufeat_cols:
                            row.append(_tok(r.get(c, 'UNK')))
                        fu.write('\t'.join(row) + '\n')
                # item side
                idef = None
                if items_df is not None and not items_df.empty and 'book_id' in items_df.columns:
                    idef = items_df[['book_id']].copy()
                    if '作者' in items_df.columns:
                        idef['author'] = items_df['作者'].astype(str)
                    if '一级分类' in items_df.columns:
                        idef['cat1'] = items_df['一级分类'].astype(str)
                    if '二级分类' in items_df.columns:
                        idef['cat2'] = items_df['二级分类'].astype(str)
                    if '出版社' in items_df.columns:
                        idef['publisher'] = items_df['出版社'].astype(str)
                else:
                    idef = train_df[['book_id']].drop_duplicates().copy()
                if idef is not None:
                    if 'author' not in idef.columns: idef['author'] = 'UNK'
                    if 'cat1' not in idef.columns: idef['cat1'] = 'UNK'
                    if 'cat2' not in idef.columns: idef['cat2'] = 'UNK'
                    if 'publisher' not in idef.columns: idef['publisher'] = 'UNK'
                    item_path = os.path.join(dataset_dir, f'{dataset_name}.item')
                    with open(item_path, 'w', encoding='utf-8') as fi:
                        fi.write('item_id:token\tauthor:token\tcat1:token\tcat2:token\tpublisher:token\n')
                        for _, r in idef.iterrows():
                            fi.write(f"{int(r['book_id'])}\t{_tok(r.get('author','UNK'))}\t{_tok(r.get('cat1','UNK'))}\t{_tok(r.get('cat2','UNK'))}\t{_tok(r.get('publisher','UNK'))}\n")
            except Exception:
                pass
        return dataset_name

    def _build_model(self, config, train_dataset):
        name = (self.model_name or 'BPR').upper()
        if name == 'LIGHTGCN' and LightGCN is not None:
            return LightGCN(config, train_dataset)
        if name == 'SASREC' and SASRec is not None:
            return SASRec(config, train_dataset)
        if name == 'DEEPFM':
            try:
                # DeepFM 属于上下文感知模型（RecBole >= 1.0）
                from recbole.model.context_aware_recommender.deepfm import DeepFM
                return DeepFM(config, train_dataset)
            except Exception:
                # 未找到 DeepFM（可能是 RecBole 版本不包含该模型）
                pass
        return BPR(config, train_dataset)

    def fit(self, train_df: pd.DataFrame, items_df: pd.DataFrame = None, users_df: pd.DataFrame = None) -> None:
        if not self.available:
            return
        dataset_name = self._write_atomic(train_df, items_df=items_df, users_df=users_df)
        load_cols = ['user_id', 'item_id', 'label']
        if self.has_timestamp:
            load_cols.append('timestamp')
        # 基础配置
        cfg_dict = {
            'model': self.model_name,
            'data_path': self.work_dir,
            'dataset': dataset_name,
            'epochs': self.epochs,
            'train_batch_size': 2048,
            'embedding_size': self.embed_dim,
            'save_dataset': False,
            'load_col': {'inter': load_cols},
            'device': 'cuda' if self.use_gpu else 'cpu',
            'learning_rate': self.learning_rate,
            'reg_weight': self.reg_weight,
            'stopping_step': 50,
            'USER_ID_FIELD': 'user_id',
            'ITEM_ID_FIELD': 'item_id',
        }
        if self.has_timestamp:
            cfg_dict['TIME_FIELD'] = 'timestamp'
        name_upper = (self.model_name or '').upper()
        if name_upper == 'LIGHTGCN':
            cfg_dict['n_layers'] = self.lgn_layers
            cfg_dict['train_neg_sample_args'] = {'distribution': 'uniform', 'sample_num': 1}
        elif name_upper == 'SASREC':
            cfg_dict['MAX_ITEM_LIST_LENGTH'] = self.max_seq_len
            lt = (self.loss_type or 'CE').upper()
            cfg_dict['loss_type'] = lt
            cfg_dict['train_neg_sample_args'] = None if lt == 'CE' else {'distribution': 'uniform', 'sample_num': 1}
            # 关键超参：与embed_dim对齐
            cfg_dict['hidden_size'] = self.embed_dim
            cfg_dict['dropout_prob'] = 0.2
            cfg_dict['num_layers'] = 2
            cfg_dict['num_heads'] = 2
            cfg_dict['initializer_range'] = 0.02
            cfg_dict['reproducibility'] = True
            cfg_dict['neg_sampling'] = None
        elif name_upper == 'DEEPFM':
            # DeepFM 使用互信息 + 用户/物品侧特征
            # 负采样用于隐式反馈
            cfg_dict['train_neg_sample_args'] = {'distribution': 'uniform', 'sample_num': 1}
            # 告知加载 user/item 侧字段
            cfg_dict['load_col'] = {
                'inter': load_cols,
                'user': ['user_id', 'gender', 'dept'],
                'item': ['item_id', 'author', 'cat1', 'cat2', 'publisher']
            }
        else:
            cfg_dict['train_neg_sample_args'] = {'distribution': 'uniform', 'sample_num': 1}
        cfg_dict['seed'] = int(self.seed)
        config = Config(model=self.model_name, dataset=dataset_name, config_dict=cfg_dict)
        dataset = create_dataset(config)
        train_data, valid_data, test_data = data_preparation(config, dataset)
        model = self._build_model(config, train_data.dataset).to(config['device'])
        trainer = Trainer(config, model)
        trainer.fit(train_data, valid_data)
        self.config = config
        self.dataset = dataset
        self.uid_map = getattr(dataset, 'field2token_id', {}).get('user_id') if hasattr(dataset, 'field2token_id') else getattr(dataset, 'token2id', {}).get('user_id')
        self.iid_map = getattr(dataset, 'field2token_id', {}).get('item_id') if hasattr(dataset, 'field2token_id') else getattr(dataset, 'token2id', {}).get('item_id')
        self.model = trainer.best_model if hasattr(trainer, 'best_model') else model

    def _to_internal_uid(self, raw_uid: int) -> int:
        if self.uid_map is None:
            return int(raw_uid)
        key = str(int(raw_uid))
        return int(self.uid_map.get(key, self.uid_map.get(raw_uid, raw_uid)))

    def _tokens_to_internal_iids(self, raw_iids: List[int]) -> List[int]:
        if self.dataset is None:
            return [int(x) for x in raw_iids]
        try:
            tokens = [str(int(x)) for x in raw_iids]
            ids = self.dataset.token2id('item_id', tokens)
            if hasattr(ids, 'tolist'):
                ids = ids.tolist()
            return [int(i) for i in ids]
        except Exception:
            # 回退到静态映射
            if self.iid_map is not None:
                out = []
                for x in raw_iids:
                    key = str(int(x))
                    out.append(int(self.iid_map.get(key, self.iid_map.get(x, x))))
                return out
            return [int(x) for x in raw_iids]

    def _internal_ids_to_raw_items(self, internal_ids: List[int]) -> List[int]:
        if self.dataset is None:
            return [int(x) for x in internal_ids]
        try:
            import torch
            device = self.config['device'] if self.config is not None else 'cpu'
            tid = torch.tensor(internal_ids, device=device)
            tokens = self.dataset.id2token('item_id', tid)
            return [int(t) for t in tokens]
        except Exception:
            return [int(x) for x in internal_ids]

    def score(self, user_id: int, candidate_items: Iterable[int]) -> Dict[int, float]:
        if not self.available or self.model is None or self.dataset is None:
            return {}
        try:
            import torch
            self.model.eval()
            device = self.config['device']
            cand_list = list(candidate_items)
            if not cand_list:
                return {}
            internal_uid = self._to_internal_uid(user_id)
            internal_iids = self._tokens_to_internal_iids(cand_list)
            # 构造Interaction并用predict打分（避免自行索引full_sort矩阵）
            uid_tensor = torch.tensor([internal_uid] * len(internal_iids), dtype=torch.long, device=device)
            iid_tensor = torch.tensor(internal_iids, dtype=torch.long, device=device)
            inter = self.dataset.construct_interaction({'user_id': uid_tensor, 'item_id': iid_tensor})
            with torch.no_grad():
                score = self.model.predict(inter).view(-1)
            scores: Dict[int, float] = {}
            for idx, raw_iid in enumerate(cand_list):
                scores[int(raw_iid)] = float(score[idx].item())
            return scores
        except Exception:
            return {}

    def recommend_topk(self, user_id: int, topk: int = 200, exclude_items: Set[int] = None) -> List[int]:
        if not self.available or self.model is None or self.dataset is None:
            return []
        try:
            import torch
            self.model.eval()
            device = self.config['device']
            internal_uid = self._to_internal_uid(user_id)
            inter_user = self.dataset.construct_interaction({'user_id': torch.tensor([internal_uid], device=device)})
            with torch.no_grad():
                full_scores = self.model.full_sort_predict(inter_user).view(-1)
            if exclude_items:
                internal_ex = set(self._tokens_to_internal_iids(list(exclude_items)))
                if internal_ex:
                    mask = torch.ones_like(full_scores, dtype=torch.bool)
                    idx_ex = torch.tensor(sorted(list(internal_ex)), device=device)
                    mask[idx_ex] = False
                    full_scores = torch.where(mask, full_scores, torch.full_like(full_scores, float('-inf')))
            topk = min(topk, full_scores.shape[0])
            top_vals, top_idx = torch.topk(full_scores, k=topk)
            internal_ids = top_idx.tolist()
            return self._internal_ids_to_raw_items(internal_ids)
        except Exception:
            return []


class RecBoleBPRRecommender(RecBoleRecommender):
    def __init__(self, work_dir: str = './recbole_data', epochs: int = 20, embed_dim: int = 64, use_gpu: bool = False):
        super().__init__(model_name='BPR', work_dir=work_dir, epochs=epochs, embed_dim=embed_dim, use_gpu=use_gpu)


class RecBoleLightGCNRecommender(RecBoleRecommender):
    def __init__(self, work_dir: str = './recbole_data', epochs: int = 20, embed_dim: int = 64, use_gpu: bool = False, lgn_layers: int = 3, reg_weight: float = 1e-5, learning_rate: float = 1e-3):
        super().__init__(model_name='LightGCN', work_dir=work_dir, epochs=epochs, embed_dim=embed_dim, use_gpu=use_gpu, lgn_layers=lgn_layers, reg_weight=reg_weight, learning_rate=learning_rate)
