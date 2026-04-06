from typing import Dict, Set, Tuple


def compute_prf1(predictions: Dict[int, int], ground_truth: Dict[int, Set[int]]) -> Tuple[float, float, float]:
    # predictions: user_id -> single book_id
    # ground_truth: user_id -> set(book_id)
    tp = 0
    total_pred = 0
    total_pos = 0
    for uid, truth_items in ground_truth.items():
        total_pos += len(truth_items)
    for uid, book in predictions.items():
        total_pred += 1
        if uid in ground_truth and book in ground_truth[uid]:
            tp += 1
    precision = tp / total_pred if total_pred > 0 else 0.0
    recall = tp / total_pos if total_pos > 0 else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def count_total_truth(ground_truth: Dict[int, Set[int]]) -> int:
    return sum(len(s) for s in ground_truth.values())
