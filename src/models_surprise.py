from typing import Dict, Iterable, List
import numpy as np
import pandas as pd

try:
    from surprise import Dataset, Reader, SVD
except Exception:  # pragma: no cover
    Dataset = None
    Reader = None
    SVD = None


class SurpriseSVDRecommender:
    def __init__(self, n_factors: int = 64, n_epochs: int = 30, lr_all: float = 0.005, reg_all: float = 0.02, random_state: int = 42):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.random_state = random_state
        self.algo = None
        self.available = SVD is not None

    def fit(self, train_df: pd.DataFrame) -> None:
        if not self.available:
            return
        tmp = train_df[['user_id', 'book_id']].copy()
        tmp['rating'] = 1.0
        reader = Reader(rating_scale=(0, 1))
        data = Dataset.load_from_df(tmp[['user_id', 'book_id', 'rating']], reader)
        trainset = data.build_full_trainset()
        algo = SVD(n_factors=self.n_factors, n_epochs=self.n_epochs, lr_all=self.lr_all, reg_all=self.reg_all, random_state=self.random_state)
        algo.fit(trainset)
        self.algo = algo

    def score(self, user_id: int, candidate_items: Iterable[int]) -> Dict[int, float]:
        if not self.available or self.algo is None:
            return {}
        preds = {}
        for iid in candidate_items:
            est = self.algo.predict(uid=user_id, iid=iid, r_ui=None).est
            preds[int(iid)] = float(est)
        return preds

    @staticmethod
    def normalize_scores(scores: Dict[int, float]) -> Dict[int, float]:
        if not scores:
            return {}
        arr = np.array(list(scores.values()), dtype=float)
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-12:
            return {k: 0.0 for k in scores}
        return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


# 别名，方便导入
SVDRecommender = SurpriseSVDRecommender
