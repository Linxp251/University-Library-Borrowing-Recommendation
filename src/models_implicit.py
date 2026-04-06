from typing import Dict, Iterable, List, Tuple
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import os

# 限制MKL线程，避免性能与线程池问题
os.environ.setdefault('MKL_NUM_THREADS', '1')

try:
    import implicit
except Exception:  # pragma: no cover
    implicit = None


class ImplicitALSRecommender:
    def __init__(self, factors: int = 64, regularization: float = 1e-4, iterations: int = 20, alpha: float = 16.0, random_state: int = 42):
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        self.random_state = random_state
        self.model = None
        self.user_id_to_index: Dict[int, int] = {}
        self.item_id_to_index: Dict[int, int] = {}
        self.index_to_item_id: List[int] = []
        self.available = implicit is not None

    def _build_mappings(self, train_df: pd.DataFrame) -> Tuple[Dict[int, int], Dict[int, int]]:
        user_ids = sorted(train_df['user_id'].astype(int).unique().tolist())
        item_ids = sorted(train_df['book_id'].astype(int).unique().tolist())
        self.user_id_to_index = {uid: idx for idx, uid in enumerate(user_ids)}
        self.item_id_to_index = {iid: idx for idx, iid in enumerate(item_ids)}
        self.index_to_item_id = item_ids
        return self.user_id_to_index, self.item_id_to_index

    def fit(self, train_df: pd.DataFrame) -> None:
        if not self.available:
            return
        self._build_mappings(train_df)
        rows = train_df['book_id'].astype(int).map(self.item_id_to_index).values
        cols = train_df['user_id'].astype(int).map(self.user_id_to_index).values
        data = np.ones(len(train_df), dtype=np.float32) * self.alpha
        item_user = csr_matrix((data, (rows, cols)), shape=(len(self.item_id_to_index), len(self.user_id_to_index)))
        model = implicit.als.AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
        )
        model.fit(item_user)
        self.model = model

    def score(self, user_id: int, candidate_items: Iterable[int]) -> Dict[int, float]:
        if not self.available or self.model is None:
            return {}
        uidx = self.user_id_to_index.get(user_id)
        if uidx is None:
            return {}
        n_users = getattr(self.model, 'user_factors', np.empty((0,))).shape[0]
        if uidx < 0 or uidx >= n_users:
            return {}
        user_vec = self.model.user_factors[uidx]
        scores: Dict[int, float] = {}
        n_items = getattr(self.model, 'item_factors', np.empty((0,))).shape[0]
        for iid in candidate_items:
            idx = self.item_id_to_index.get(int(iid))
            if idx is None or idx < 0 or idx >= n_items:
                continue
            s = float(np.dot(user_vec, self.model.item_factors[idx]))
            scores[int(iid)] = s
        return scores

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
ALSRecommender = ImplicitALSRecommender
