import os
import pandas as pd
from typing import Dict, List, Set, Tuple, Optional
import math
import re

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
SPLIT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'splits')


def load_splits(train_path: str = None, val_path: str = None, test_path: str = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_path = train_path or os.path.join(SPLIT_DIR, 'inter_train.csv')
    val_path = val_path or os.path.join(SPLIT_DIR, 'inter_val.csv')
    test_path = test_path or os.path.join(SPLIT_DIR, 'inter_test.csv')
    # 读取所有列，尽量保留时间列用于排序
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)
    # 统一关键列
    for df in (train, val, test):
        if 'user_id' not in df.columns or 'book_id' not in df.columns:
            raise ValueError('splits csv must contain user_id and book_id')
    return train, val, test


def load_user_split_counts(path: str = None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, 'user_split_counts.csv')
    return pd.read_csv(path)


def load_items(path: str = None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, 'item.csv')
    return pd.read_csv(path)


def load_users(path: str = None) -> pd.DataFrame:
    """
    读取用户画像文件并统一user_id列名：
    - 优先尝试读取 data/user.csv，若不存在由调用方处理
    - 原始列可能为“借阅人”，转换为“user_id”
    """
    path = path or os.path.join(DATA_DIR, 'user.csv')
    df = pd.read_csv(path)
    if 'user_id' not in df.columns:
        if '借阅人' in df.columns:
            df = df.rename(columns={'借阅人': 'user_id'})
        else:
            raise ValueError('user.csv必须包含列 user_id 或 借阅人')
    return df


def get_user_sets(df: pd.DataFrame) -> Dict[int, Set[int]]:
    user2items: Dict[int, Set[int]] = {}
    for uid, g in df.groupby('user_id'):
        user2items[int(uid)] = set(map(int, g['book_id'].tolist()))
    return user2items


def get_all_users(counts_df: pd.DataFrame) -> List[int]:
    return counts_df['user_id'].astype(int).tolist()


def build_candidate_items(items_df: pd.DataFrame) -> List[int]:
    return items_df['book_id'].astype(int).unique().tolist()


def segment_users(counts_df: pd.DataFrame) -> Dict[int, str]:
    # 分群策略：低(<=3)，中(4-20)，高(21-100)，极高(>100)
    segments: Dict[int, str] = {}
    for _, row in counts_df.iterrows():
        uid = int(row['user_id'])
        total = int(row['total']) if 'total' in row else int(row.get('train', 0) + row.get('val', 0) + row.get('test', 0))
        if total <= 3:
            grp = 'low'
        elif total <= 20:
            grp = 'mid'
        elif total <= 100:
            grp = 'high'
        else:
            grp = 'vhigh'
        segments[uid] = grp
    return segments


def popularity_from_train(train_df: pd.DataFrame) -> Dict[int, float]:
    pop = train_df.groupby('book_id').size().astype(float)
    pop = pop / pop.max()
    return {int(k): float(v) for k, v in pop.to_dict().items()}


def exclude_seen_candidates(candidate_items: List[int], seen_items: Set[int]) -> List[int]:
    if not seen_items:
        return candidate_items
    seen = set(seen_items)
    return [iid for iid in candidate_items if iid not in seen]


def build_user_history(train_df: pd.DataFrame) -> Dict[int, List[int]]:
    """构建用户历史：返回每个用户的借阅序列（按时间排序）"""
    user_hist = {}
    
    # 尝试按时间排序
    time_col = None
    for col in ['借阅时间', 'borrow_time', 'timestamp']:
        if col in train_df.columns:
            time_col = col
            break
    
    if time_col:
        try:
            df_sorted = train_df.copy()
            df_sorted[time_col] = pd.to_datetime(df_sorted[time_col], errors='coerce')
            df_sorted = df_sorted.sort_values(['user_id', time_col])
        except:
            df_sorted = train_df
    else:
        df_sorted = train_df
    
    for uid, group in df_sorted.groupby('user_id'):
        user_hist[int(uid)] = group['book_id'].astype(int).tolist()
    
    return user_hist


def compute_popularity(train_df: pd.DataFrame) -> Dict[int, float]:
    """计算书籍流行度（借阅次数）"""
    pop_counts = train_df['book_id'].value_counts().to_dict()
    return {int(k): float(v) for k, v in pop_counts.items()}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_time_column(df: pd.DataFrame, col: str = '借阅时间') -> Optional[str]:
    if col in df.columns:
        try:
            # 先修复形如 YYYY-MM-DDHH:MM:SS 的缺空格格式
            try:
                s = df[col].astype(str)
                s = s.str.replace(r'^(\d{4}-\d{2}-\d{2})(\d{2}:\d{2}:\d{2})$', r'\1 \2', regex=True)
                df[col] = s
            except Exception:
                pass
            df[col] = pd.to_datetime(df[col], errors='coerce')
            return col
        except Exception:
            return None
    return None


def get_user_histories_sorted(train_df: pd.DataFrame, time_col: Optional[str] = None) -> Dict[int, List[int]]:
    # 返回用户按借阅时间升序的book_id列表
    col = time_col or parse_time_column(train_df)
    if col and train_df[col].notnull().any():
        df = train_df[['user_id', 'book_id', col]].dropna().copy()
        df = df.sort_values([ 'user_id', col ])
    else:
        df = train_df[['user_id', 'book_id']].copy()
    histories: Dict[int, List[int]] = {}
    for uid, g in df.groupby('user_id'):
        histories[int(uid)] = list(map(int, g['book_id'].tolist()))
    return histories


def build_category_index(items_df: pd.DataFrame, train_pop: Dict[int, float]) -> Tuple[Dict[int, str], Dict[str, List[int]]]:
    # 以一级分类为准
    if '一级分类' not in items_df.columns:
        return {}, {}
    book2cat: Dict[int, str] = {}
    for _, row in items_df.iterrows():
        bid = int(row['book_id'])
        cat = str(row['一级分类']) if not pd.isna(row['一级分类']) else 'UNK'
        book2cat[bid] = cat
    # 分类内按训练流行度排序
    cat2items: Dict[str, List[int]] = {}
    tmp: Dict[str, List[Tuple[int, float]]] = {}
    for bid, cat in book2cat.items():
        score = float(train_pop.get(bid, 0.0))
        tmp.setdefault(cat, []).append((bid, score))
    for cat, arr in tmp.items():
        arr.sort(key=lambda x: x[1], reverse=True)
        cat2items[cat] = [bid for bid, _ in arr]
    return book2cat, cat2items


def build_category_index_level2(items_df: pd.DataFrame, train_pop: Dict[int, float]) -> Tuple[Dict[int, str], Dict[str, List[int]]]:
    """以二级分类为准的索引，若字段缺失则返回空。"""
    if '二级分类' not in items_df.columns:
        return {}, {}
    book2cat: Dict[int, str] = {}
    for _, row in items_df.iterrows():
        bid = int(row['book_id'])
        cat = str(row['二级分类']) if not pd.isna(row['二级分类']) else 'UNK'
        book2cat[bid] = cat
    cat2items: Dict[str, List[int]] = {}
    tmp: Dict[str, List[Tuple[int, float]]] = {}
    for bid, cat in book2cat.items():
        score = float(train_pop.get(bid, 0.0))
        tmp.setdefault(cat, []).append((bid, score))
    for cat, arr in tmp.items():
        arr.sort(key=lambda x: x[1], reverse=True)
        cat2items[cat] = [bid for bid, _ in arr]
    return book2cat, cat2items


def get_user_top_categories(user_hist: Dict[int, List[int]], cat_index: Dict[str, List[int]], topk: int = 10) -> Dict[int, List[str]]:
    """为每个用户提取TOP分类"""
    user_top_cats = {}
    
    # 构建book→cat映射
    book2cat = {}
    for cat, books in cat_index.items():
        for bid in books:
            book2cat[int(bid)] = cat
    
    for uid, hist in user_hist.items():
        freq = {}
        for bid in hist:
            cat = book2cat.get(int(bid))
            if cat:
                freq[cat] = freq.get(cat, 0) + 1
        top_cats = [c for c, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:topk]]
        user_top_cats[int(uid)] = top_cats
    
    return user_top_cats


def get_user_top_authors(user_hist: Dict[int, List[int]], text_index: Dict, topk: int = 5) -> Dict[int, List[str]]:
    """为每个用户提取TOP作者"""
    user_top_authors = {}
    
    for uid, hist in user_hist.items():
        freq = {}
        for bid in hist:
            author = text_index.get('book_author', {}).get(int(bid), 'UNK')
            if author and author != 'UNK' and author != 'nan':
                freq[author] = freq.get(author, 0) + 1
        top_authors = [a for a, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:topk]]
        user_top_authors[int(uid)] = top_authors
    
    return user_top_authors


def get_user_top_publishers(user_hist: Dict[int, List[int]], text_index: Dict, topk: int = 5) -> Dict[int, List[str]]:
    """为每个用户提取TOP出版社"""
    user_top_publishers = {}
    
    for uid, hist in user_hist.items():
        freq = {}
        for bid in hist:
            pub = text_index.get('book_publisher', {}).get(int(bid), 'UNK')
            if pub and pub != 'UNK' and pub != 'nan':
                freq[pub] = freq.get(pub, 0) + 1
        top_pubs = [p for p, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:topk]]
        user_top_publishers[int(uid)] = top_pubs
    
    return user_top_publishers


def popularity_from_train_time_decay(train_df: pd.DataFrame, half_life_days: float = 180.0, time_col: str = '借阅时间') -> Dict[int, float]:
    # 按时间衰减的流行度：w = 0.5^(age_days/half_life)
    col = parse_time_column(train_df, time_col)
    if not col or not train_df[col].notnull().any():
        return {}
    ref_time = train_df[col].max()
    weights = []
    for _, row in train_df.iterrows():
        t = row[col]
        if pd.isna(t):
            w = 1.0
        else:
            age_days = max(0.0, (ref_time - t).days)
            w = math.pow(0.5, age_days / max(1e-6, half_life_days))
        weights.append(w)
    dfw = pd.DataFrame({'book_id': train_df['book_id'].astype(int).values, 'w': weights})
    agg = dfw.groupby('book_id')['w'].sum()
    maxw = float(agg.max()) if len(agg) > 0 else 1.0
    if maxw <= 0:
        return {}
    agg = agg / maxw
    return {int(k): float(v) for k, v in agg.to_dict().items()}


def build_item_transitions(train_df: pd.DataFrame, time_col: Optional[str] = None) -> Dict[int, Dict[int, float]]:
    col = time_col or parse_time_column(train_df)
    if col and train_df[col].notnull().any():
        df = train_df[['user_id', 'book_id', col]].dropna().copy()
        df = df.sort_values(['user_id', col])
    else:
        df = train_df[['user_id', 'book_id']].copy()
    trans: Dict[int, Dict[int, float]] = {}
    for uid, g in df.groupby('user_id'):
        seq = list(map(int, g['book_id'].tolist()))
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            if a == b:
                continue
            if a not in trans:
                trans[a] = {}
            trans[a][b] = trans[a].get(b, 0.0) + 1.0
    # 行归一化
    for a, mp in trans.items():
        s = sum(mp.values())
        if s > 0:
            for b in list(mp.keys()):
                mp[b] = mp[b] / s
    return trans


def transition_score_from_recent(user_hist: List[int], candidate_items: List[int], trans: Dict[int, Dict[int, float]], last_n: int = 5, decay: float = 0.8) -> Dict[int, float]:
    if not user_hist or not candidate_items:
        return {}
    recent = user_hist[-last_n:] if last_n > 0 else user_hist
    cand_set = set(candidate_items)
    scores: Dict[int, float] = {}
    L = len(recent)
    for idx, a in enumerate(recent):
        w = decay ** (L - 1 - idx)
        nexts = trans.get(int(a), {})
        for b, p in nexts.items():
            if b in cand_set:
                scores[b] = scores.get(b, 0.0) + w * p
    return scores


_series_num_pattern = re.compile(r'(?:第\s*(\d+)\s*[卷册部篇])|([（(]\s*(\d+)\s*[)）])|(\b(\d+)\b)$')


def extract_series_info(title: str) -> Tuple[Optional[str], Optional[int]]:
    if not isinstance(title, str) or not title:
        return None, None
    m = _series_num_pattern.search(title)
    vol = None
    if m:
        for g in [1, 3, 5]:
            if m.group(g):
                try:
                    vol = int(m.group(g))
                    break
                except Exception:
                    vol = None
    if vol is None:
        return None, None
    # 构造系列key：去除匹配到的卷号附近字符
    base = title
    try:
        span = m.span()
        base = (title[:span[0]] + title[span[1]:]).strip()
    except Exception:
        pass
    # 进一步标准化：去括号与多余空白
    base = re.sub(r'[（()）]|\s{2,}', ' ', base).strip()
    if not base:
        return None, None
    return base, vol


def build_series_index(items_df: pd.DataFrame) -> Tuple[Dict[int, Tuple[str, int]], Dict[str, Dict[int, int]]]:
    book2series: Dict[int, Tuple[str, int]] = {}
    series2vol2book: Dict[str, Dict[int, int]] = {}
    if '题名' not in items_df.columns:
        return book2series, series2vol2book
    for _, row in items_df[['book_id', '题名']].iterrows():
        bid = int(row['book_id'])
        title = row['题名']
        base, vol = extract_series_info(title)
        if base is None or vol is None:
            continue
        book2series[bid] = (base, vol)
        series2vol2book.setdefault(base, {})[int(vol)] = bid
    return book2series, series2vol2book


def next_in_series_candidates(user_hist: List[int], seen: Set[int], book2series: Dict[int, Tuple[str, int]], series2vol2book: Dict[str, Dict[int, int]], last_n: int = 5) -> List[int]:
    if not user_hist:
        return []
    recent = user_hist[-last_n:] if last_n > 0 else user_hist
    cands: List[int] = []
    for bid in recent:
        info = book2series.get(int(bid))
        if not info:
            continue
        base, vol = info
        nxt = series2vol2book.get(base, {}).get(int(vol) + 1)
        if nxt is not None and (nxt not in seen):
            cands.append(int(nxt))
    # 去重保序
    return list(dict.fromkeys(cands))


def build_author_index(items_df: pd.DataFrame, train_pop: Dict[int, float]) -> Tuple[Dict[int, str], Dict[str, List[int]]]:
    book2author: Dict[int, str] = {}
    author2items: Dict[str, List[int]] = {}
    col = '作者' if '作者' in items_df.columns else None
    if col is None:
        return book2author, author2items
    tmp: Dict[str, List[Tuple[int, float]]] = {}
    for _, row in items_df[['book_id', col]].iterrows():
        bid = int(row['book_id'])
        author = str(row[col]).strip() if pd.notna(row[col]) else 'UNK'
        book2author[bid] = author
        tmp.setdefault(author, []).append((bid, float(train_pop.get(bid, 0.0))))
    for a, arr in tmp.items():
        arr.sort(key=lambda x: x[1], reverse=True)
        author2items[a] = [bid for bid, _ in arr]
    return book2author, author2items


def build_publisher_index(items_df: pd.DataFrame, train_pop: Dict[int, float]) -> Tuple[Dict[int, str], Dict[str, List[int]]]:
    """以出版社为粒度的索引，若缺失字段则返回空。"""
    book2publisher: Dict[int, str] = {}
    publisher2items: Dict[str, List[int]] = {}
    col = '出版社' if '出版社' in items_df.columns else None
    if col is None:
        return book2publisher, publisher2items
    tmp: Dict[str, List[Tuple[int, float]]] = {}
    for _, row in items_df[['book_id', col]].iterrows():
        bid = int(row['book_id'])
        pub = str(row[col]).strip() if pd.notna(row[col]) else 'UNK'
        book2publisher[bid] = pub
        tmp.setdefault(pub, []).append((bid, float(train_pop.get(bid, 0.0))))
    for p, arr in tmp.items():
        arr.sort(key=lambda x: x[1], reverse=True)
        publisher2items[p] = [bid for bid, _ in arr]
    return book2publisher, publisher2items


# 已在文件开头重新定义，此处删除旧版本

def author_top_candidates(user_hist: List[int], seen: Set[int], book2author: Dict[int, str], author2items: Dict[str, List[int]], top_per_author: int = 30, last_n: int = 5) -> List[int]:
    if not user_hist:
        return []
    recent = user_hist[-last_n:] if last_n > 0 else user_hist
    authors = []
    for bid in recent:
        a = book2author.get(int(bid))
        if a:
            authors.append(a)
    if not authors:
        return []
    cands: List[int] = []
    for a in authors:
        for bid in author2items.get(a, [])[:top_per_author]:
            if bid not in seen:
                cands.append(int(bid))
    return list(dict.fromkeys(cands))


def compute_item_renewal_popularity(train_df: pd.DataFrame) -> Dict[int, float]:
    """基于训练集的续借强度（按书聚合）并归一化到[0,1]。若无字段“续借次数”返回空。"""
    if '续借次数' not in train_df.columns:
        return {}
    df = train_df[['book_id', '续借次数']].copy()
    try:
        df['续借次数'] = pd.to_numeric(df['续借次数'], errors='coerce').fillna(0.0)
    except Exception:
        df['续借次数'] = 0.0
    agg = df.groupby('book_id')['续借次数'].sum()
    maxv = float(agg.max()) if len(agg) > 0 else 0.0
    if maxv <= 0:
        return {}
    agg = agg / maxv
    return {int(k): float(v) for k, v in agg.to_dict().items()}


def compute_user_renewal_intensity(train_df: pd.DataFrame) -> Dict[int, float]:
    """用户层面的续借强度（均值）归一化到[0,1]。"""
    if '续借次数' not in train_df.columns:
        return {}
    df = train_df[['user_id', '续借次数']].copy()
    try:
        df['续借次数'] = pd.to_numeric(df['续借次数'], errors='coerce').fillna(0.0)
    except Exception:
        df['续借次数'] = 0.0
    agg = df.groupby('user_id')['续借次数'].mean()
    maxv = float(agg.max()) if len(agg) > 0 else 0.0
    if maxv <= 0:
        return {}
    agg = agg / maxv
    return {int(k): float(v) for k, v in agg.to_dict().items()}


def build_demographic_preferences(train_df: pd.DataFrame) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """
    统计人口学特征(性别/DEPT)在 一级/二级 分类上的偏好分布。
    返回：
    - gender_cat1_pref: 性别 -> {一级分类: 归一化权重}
    - dept_cat1_pref:   DEPT -> {一级分类: 归一化权重}
    - gender_cat2_pref: 性别 -> {二级分类: 归一化权重}
    - dept_cat2_pref:   DEPT -> {二级分类: 归一化权重}
    若缺失字段则对应字典为空。
    """
    def _norm_dist(s: pd.Series) -> Dict[str, float]:
        if s.empty:
            return {}
        total = float(s.sum())
        if total <= 0:
            return {}
        return {str(k): float(v) / total for k, v in s.to_dict().items()}

    gender_cat1_pref: Dict[str, Dict[str, float]] = {}
    dept_cat1_pref: Dict[str, Dict[str, float]] = {}
    gender_cat2_pref: Dict[str, Dict[str, float]] = {}
    dept_cat2_pref: Dict[str, Dict[str, float]] = {}

    if all(c in train_df.columns for c in ['性别', '一级分类']):
        for gender, gdf in train_df.groupby('性别'):
            cnt = gdf['一级分类'].fillna('UNK').astype(str).value_counts()
            gender_cat1_pref[str(gender)] = _norm_dist(cnt)
    if all(c in train_df.columns for c in ['DEPT', '一级分类']):
        for dept, gdf in train_df.groupby('DEPT'):
            cnt = gdf['一级分类'].fillna('UNK').astype(str).value_counts()
            dept_cat1_pref[str(dept)] = _norm_dist(cnt)
    if all(c in train_df.columns for c in ['性别', '二级分类']):
        for gender, gdf in train_df.groupby('性别'):
            cnt = gdf['二级分类'].fillna('UNK').astype(str).value_counts()
            gender_cat2_pref[str(gender)] = _norm_dist(cnt)
    if all(c in train_df.columns for c in ['DEPT', '二级分类']):
        for dept, gdf in train_df.groupby('DEPT'):
            cnt = gdf['二级分类'].fillna('UNK').astype(str).value_counts()
            dept_cat2_pref[str(dept)] = _norm_dist(cnt)

    return gender_cat1_pref, dept_cat1_pref, gender_cat2_pref, dept_cat2_pref


def build_uid_demographics(train_df: pd.DataFrame, users_df: Optional[pd.DataFrame] = None) -> Tuple[Dict[int, str], Dict[int, str]]:
    """
    保持向后兼容：仅返回 uid->性别 与 uid->DEPT。
    """
    uid2gender: Dict[int, str] = {}
    uid2dept: Dict[int, str] = {}
    if users_df is not None and not users_df.empty:
        df = users_df.copy()
        if 'user_id' not in df.columns and '借阅人' in df.columns:
            df = df.rename(columns={'借阅人': 'user_id'})
        if 'user_id' in df.columns:
            for _, row in df.iterrows():
                uid = int(row['user_id'])
                if '性别' in row and not pd.isna(row['性别']):
                    uid2gender[uid] = str(row['性别'])
                if 'DEPT' in row and not pd.isna(row['DEPT']):
                    uid2dept[uid] = str(row['DEPT'])
    # 回退从训练集推断
    if (not uid2gender or not uid2dept) and all(c in train_df.columns for c in ['user_id', '性别', 'DEPT']):
        tmp = train_df[['user_id', '性别', 'DEPT']].dropna().drop_duplicates(subset=['user_id'])
        for _, row in tmp.iterrows():
            uid = int(row['user_id'])
            if uid not in uid2gender and not pd.isna(row['性别']):
                uid2gender[uid] = str(row['性别'])
            if uid not in uid2dept and not pd.isna(row['DEPT']):
                uid2dept[uid] = str(row['DEPT'])
    return uid2gender, uid2dept


def build_demographic_preferences_ext(train_df: pd.DataFrame) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """
    扩展版本：性别/DEPT/年级/类型 对 一级/二级 分类的偏好分布。
    返回8个字典：gender_cat1, dept_cat1, grade_cat1, type_cat1, gender_cat2, dept_cat2, grade_cat2, type_cat2
    若缺失字段则对应字典为空。
    """
    def _norm_dist(s: pd.Series) -> Dict[str, float]:
        if s.empty:
            return {}
        total = float(s.sum())
        if total <= 0:
            return {}
        return {str(k): float(v) / total for k, v in s.to_dict().items()}

    def _build(one: str, cat: str) -> Dict[str, Dict[str, float]]:
        mp: Dict[str, Dict[str, float]] = {}
        if all(c in train_df.columns for c in [one, cat]):
            for v, gdf in train_df.groupby(one):
                cnt = gdf[cat].fillna('UNK').astype(str).value_counts()
                mp[str(v)] = _norm_dist(cnt)
        return mp

    gender_cat1 = _build('性别', '一级分类')
    dept_cat1 = _build('DEPT', '一级分类')
    grade_cat1 = _build('年级', '一级分类')
    type_cat1 = _build('类型', '一级分类')
    gender_cat2 = _build('性别', '二级分类')
    dept_cat2 = _build('DEPT', '二级分类')
    grade_cat2 = _build('年级', '二级分类')
    type_cat2 = _build('类型', '二级分类')
    return gender_cat1, dept_cat1, grade_cat1, type_cat1, gender_cat2, dept_cat2, grade_cat2, type_cat2


def build_uid_demographics_ext(train_df: pd.DataFrame, users_df: Optional[pd.DataFrame] = None) -> Tuple[Dict[int, str], Dict[int, str], Dict[int, str], Dict[int, str]]:
    """
    扩展版本：返回 uid->性别, uid->DEPT, uid->年级, uid->类型 映射。
    优先使用 users_df，其次从 train_df 推断。
    """
    uid2gender: Dict[int, str] = {}
    uid2dept: Dict[int, str] = {}
    uid2grade: Dict[int, str] = {}
    uid2type: Dict[int, str] = {}
    if users_df is not None and not users_df.empty:
        df = users_df.copy()
        if 'user_id' not in df.columns and '借阅人' in df.columns:
            df = df.rename(columns={'借阅人': 'user_id'})
        if 'user_id' in df.columns:
            for _, row in df.iterrows():
                uid = int(row['user_id'])
                if '性别' in row and not pd.isna(row['性别']):
                    uid2gender[uid] = str(row['性别'])
                if 'DEPT' in row and not pd.isna(row['DEPT']):
                    uid2dept[uid] = str(row['DEPT'])
                if '年级' in row and not pd.isna(row['年级']):
                    uid2grade[uid] = str(row['年级'])
                if '类型' in row and not pd.isna(row['类型']):
                    uid2type[uid] = str(row['类型'])
    # 回退从训练集推断
    cols = ['user_id', '性别', 'DEPT', '年级', '类型']
    if all(c in train_df.columns for c in cols):
        tmp = train_df[cols].dropna().drop_duplicates(subset=['user_id'])
        for _, row in tmp.iterrows():
            uid = int(row['user_id'])
            if uid not in uid2gender and not pd.isna(row['性别']):
                uid2gender[uid] = str(row['性别'])
            if uid not in uid2dept and not pd.isna(row['DEPT']):
                uid2dept[uid] = str(row['DEPT'])
            if uid not in uid2grade and not pd.isna(row['年级']):
                uid2grade[uid] = str(row['年级'])
            if uid not in uid2type and not pd.isna(row['类型']):
                uid2type[uid] = str(row['类型'])
    return uid2gender, uid2dept, uid2grade, uid2type
