from typing import Dict, Iterable, List, Set
from collections import defaultdict
import math
import pandas as pd


class ItemCF:
    def __init__(self, max_neighbors: int = 200, shrink: float = 10.0):
        self.max_neighbors = max_neighbors
        self.shrink = shrink
        self.item_users: Dict[int, Set[int]] = {}
        self.user_items: Dict[int, Set[int]] = {}
        self.sim_by_item: Dict[int, Dict[int, float]] = {}

    def fit(self, train_df: pd.DataFrame) -> None:
        # Build user->items and item->users
        self.user_items = {}
        for uid, g in train_df.groupby('user_id'):
            self.user_items[int(uid)] = set(map(int, g['book_id'].tolist()))
        item_users: Dict[int, Set[int]] = defaultdict(set)
        for uid, items in self.user_items.items():
            for iid in items:
                item_users[int(iid)].add(int(uid))
        self.item_users = dict(item_users)
        # Co-occurrence
        co_count: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        freq: Dict[int, int] = {iid: len(u_set) for iid, u_set in self.item_users.items()}
        for uid, items in self.user_items.items():
            items_list = list(items)
            n = len(items_list)
            for i in range(n):
                a = items_list[i]
                for j in range(i + 1, n):
                    b = items_list[j]
                    if a == b:
                        continue
                    co_count[a][b] += 1.0
                    co_count[b][a] += 1.0
        # Similarity with shrink and cosine normalization
        sim_by_item: Dict[int, Dict[int, float]] = {}
        for a, neigh in co_count.items():
            sims: List[tuple] = []
            fa = freq.get(a, 1)
            for b, co in neigh.items():
                fb = freq.get(b, 1)
                denom = math.sqrt(fa * fb)
                s = co / denom if denom > 0 else 0.0
                # shrinkage
                s = (co / (co + self.shrink)) * s
                if s > 0:
                    sims.append((b, s))
            sims.sort(key=lambda x: x[1], reverse=True)
            if self.max_neighbors > 0:
                sims = sims[: self.max_neighbors]
            sim_by_item[a] = {b: w for b, w in sims}
        self.sim_by_item = sim_by_item

    def score(self, user_id: int, candidate_items: Iterable[int]) -> Dict[int, float]:
        cand_set = set(candidate_items)
        user_hist = self.user_items.get(user_id, set())
        scores: Dict[int, float] = defaultdict(float)
        for j in user_hist:
            neigh = self.sim_by_item.get(j, {})
            for i, w in neigh.items():
                if i in cand_set and i not in user_hist:
                    scores[i] += w
        return dict(scores)

    @staticmethod
    def normalize(scores: Dict[int, float]) -> Dict[int, float]:
        if not scores:
            return {}
        vals = list(scores.values())
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-12:
            return {k: 0.0 for k in scores}
        return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class UserCF:
    def __init__(self, max_neighbors: int = 200, shrink: float = 10.0):
        self.max_neighbors = max_neighbors
        self.shrink = shrink
        self.user_items: Dict[int, Set[int]] = {}
        self.item_users: Dict[int, Set[int]] = {}
        self.neigh_by_user: Dict[int, Dict[int, float]] = {}

    def fit(self, train_df: pd.DataFrame) -> None:
        # Build user->items and item->users
        self.user_items = {}
        for uid, g in train_df.groupby('user_id'):
            self.user_items[int(uid)] = set(map(int, g['book_id'].tolist()))
        item_users: Dict[int, Set[int]] = defaultdict(set)
        for uid, items in self.user_items.items():
            for iid in items:
                item_users[int(iid)].add(int(uid))
        self.item_users = dict(item_users)
        # Co-occurrence between users
        co_count: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        deg: Dict[int, int] = {u: len(items) for u, items in self.user_items.items()}
        for iid, users in self.item_users.items():
            users_list = list(users)
            m = len(users_list)
            for i in range(m):
                u = users_list[i]
                for j in range(i + 1, m):
                    v = users_list[j]
                    if u == v:
                        continue
                    co_count[u][v] += 1.0
                    co_count[v][u] += 1.0
        # Similarity with shrink and cosine normalization in user-space
        neigh_by_user: Dict[int, Dict[int, float]] = {}
        for u, neigh in co_count.items():
            sims: List[tuple] = []
            du = deg.get(u, 1)
            for v, co in neigh.items():
                dv = deg.get(v, 1)
                denom = math.sqrt(du * dv)
                s = co / denom if denom > 0 else 0.0
                s = (co / (co + self.shrink)) * s
                if s > 0:
                    sims.append((v, s))
            sims.sort(key=lambda x: x[1], reverse=True)
            if self.max_neighbors > 0:
                sims = sims[: self.max_neighbors]
            neigh_by_user[u] = {v: w for v, w in sims}
        self.neigh_by_user = neigh_by_user

    def score(self, user_id: int, candidate_items: Iterable[int]) -> Dict[int, float]:
        cand_set = set(candidate_items)
        user_hist = self.user_items.get(user_id, set())
        neighbors = self.neigh_by_user.get(user_id, {})
        scores: Dict[int, float] = defaultdict(float)
        for v, w in neighbors.items():
            items_v = self.user_items.get(v, set())
            # 推荐邻居的物品（排除已看且限定在候选集）
            for i in items_v:
                if i in cand_set and i not in user_hist:
                    scores[i] += w
        return dict(scores)

    @staticmethod
    def normalize(scores: Dict[int, float]) -> Dict[int, float]:
        if not scores:
            return {}
        vals = list(scores.values())
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-12:
            return {k: 0.0 for k in scores}
        return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


# 别名，方便导入
ItemCFRecommender = ItemCF
UserCFRecommender = UserCF
