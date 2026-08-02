"""
Layered Icon Stack Reconstruction - Official Metric & Local Evaluator
Implements PresentF1, OrderedPairF1, AdjacentLinkF1, ExtremeAccuracy, ExactStack, row_score, and final_score.
"""
from typing import List, Sequence, Union, Dict, Any
import numpy as np


def parse_stack(stack: Union[str, Sequence[str]]) -> List[str]:
    """Parses a target or predicted stack string/list into a list of alias strings."""
    if isinstance(stack, str):
        # Space-separated or JSON string
        stack = stack.strip()
        if stack.startswith("[") and stack.endswith("]"):
            import json
            return [str(x) for x in json.loads(stack)]
        return [x for x in stack.split() if x]
    return [str(x) for x in stack]


def compute_present_f1(pred: List[str], target: List[str]) -> float:
    """Computes F1 between predicted candidate set and true candidate set."""
    if not pred or not target:
        return 0.0
    pred_set = set(pred)
    target_set = set(target)
    intersection = len(pred_set & target_set)
    precision = intersection / len(pred_set)
    recall = intersection / len(target_set)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def compute_ordered_pair_f1(pred: List[str], target: List[str]) -> float:
    """
    Computes F1 over all ordered alias pairs.
    For sequence A B C, ordered pairs are (A, B), (A, C), (B, C).
    """
    if len(pred) < 2 or len(target) < 2:
        return 0.0
    
    pred_pairs = set()
    for i in range(len(pred)):
        for j in range(i + 1, len(pred)):
            pred_pairs.add((pred[i], pred[j]))
            
    target_pairs = set()
    for i in range(len(target)):
        for j in range(i + 1, len(target)):
            target_pairs.add((target[i], target[j]))
            
    intersection = len(pred_pairs & target_pairs)
    precision = intersection / len(pred_pairs) if pred_pairs else 0.0
    recall = intersection / len(target_pairs) if target_pairs else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def compute_adjacent_link_f1(pred: List[str], target: List[str]) -> float:
    """
    Computes F1 over adjacent ordered pairs.
    For sequence A B C, adjacent pairs are (A, B) and (B, C).
    """
    if len(pred) < 2 or len(target) < 2:
        return 0.0
        
    pred_links = set((pred[i], pred[i + 1]) for i in range(len(pred) - 1))
    target_links = set((target[i], target[i + 1]) for i in range(len(target) - 1))
    
    intersection = len(pred_links & target_links)
    precision = intersection / len(pred_links) if pred_links else 0.0
    recall = intersection / len(target_links) if target_links else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def compute_extreme_accuracy(pred: List[str], target: List[str]) -> float:
    """
    ExtremeAccuracy gives half credit for identifying the two back-most aliases
    and half credit for identifying the two front-most aliases.
    """
    if len(pred) < 2 or len(target) < 2:
        return 0.0
    
    # Back-most 2 (indices 0, 1)
    target_back2 = set(target[:2])
    pred_back2 = set(pred[:2])
    back_score = len(pred_back2 & target_back2) / 2.0
    
    # Front-most 2 (indices -2, -1)
    target_front2 = set(target[-2:])
    pred_front2 = set(pred[-2:])
    front_score = len(pred_front2 & target_front2) / 2.0
    
    return 0.5 * back_score + 0.5 * front_score


def compute_exact_stack(pred: List[str], target: List[str]) -> float:
    """1 if the full sequence exactly matches the target stack, else 0."""
    return 1.0 if pred == target else 0.0


def compute_row_score(pred_stack: Union[str, Sequence[str]], target_stack: Union[str, Sequence[str]]) -> Dict[str, float]:
    """
    Computes all component metrics and the combined row_score for a single row.
    """
    pred = parse_stack(pred_stack)
    target = parse_stack(target_stack)
    
    # Validate rules: duplicate aliases, unknown aliases, > 12 aliases, empty -> 0 score
    if len(pred) == 0 or len(pred) > 12 or len(set(pred)) != len(pred):
        return {
            "PresentF1": 0.0,
            "OrderedPairF1": 0.0,
            "AdjacentLinkF1": 0.0,
            "ExtremeAccuracy": 0.0,
            "ExactStack": 0.0,
            "row_score": 0.0,
        }
        
    p_f1 = compute_present_f1(pred, target)
    op_f1 = compute_ordered_pair_f1(pred, target)
    al_f1 = compute_adjacent_link_f1(pred, target)
    ext_acc = compute_extreme_accuracy(pred, target)
    exact = compute_exact_stack(pred, target)
    
    row_score = (
        0.34 * p_f1
        + 0.26 * op_f1
        + 0.20 * al_f1
        + 0.10 * ext_acc
        + 0.10 * exact
    )
    
    return {
        "PresentF1": p_f1,
        "OrderedPairF1": op_f1,
        "AdjacentLinkF1": al_f1,
        "ExtremeAccuracy": ext_acc,
        "ExactStack": exact,
        "row_score": row_score,
    }


def evaluate_dataset(
    predictions: Sequence[Union[str, Sequence[str]]],
    targets: Sequence[Union[str, Sequence[str]]],
    family_labels: Sequence[str] = None,
) -> Dict[str, float]:
    """
    Evaluates dataset-level metrics including mean row_score, bottom 20% mean, and worst family mean.
    """
    row_metrics = [compute_row_score(p, t) for p, t in zip(predictions, targets)]
    row_scores = np.array([m["row_score"] for m in row_metrics])
    
    mean_row_score = float(np.mean(row_scores))
    
    # Bottom 20% tail
    k = max(1, int(np.ceil(0.20 * len(row_scores))))
    bottom_20_mean = float(np.mean(np.partition(row_scores, k - 1)[:k]))
    
    # Family breakdown if available
    family_stats = {}
    worst_family_mean = mean_row_score
    if family_labels is not None and len(family_labels) == len(predictions):
        unique_fams = set(family_labels)
        fam_means = []
        for fam in unique_fams:
            idx = [i for i, f in enumerate(family_labels) if f == fam]
            fam_mean = float(np.mean(row_scores[idx]))
            family_stats[fam] = fam_mean
            fam_means.append(fam_mean)
        worst_family_mean = min(fam_means) if fam_means else mean_row_score

    final_score = (
        0.72 * mean_row_score
        + 0.18 * worst_family_mean
        + 0.10 * bottom_20_mean
    )
    
    summary = {
        "final_score": final_score,
        "mean_row_score": mean_row_score,
        "worst_family_mean": worst_family_mean,
        "bottom_20_mean": bottom_20_mean,
        "mean_PresentF1": float(np.mean([m["PresentF1"] for m in row_metrics])),
        "mean_OrderedPairF1": float(np.mean([m["OrderedPairF1"] for m in row_metrics])),
        "mean_AdjacentLinkF1": float(np.mean([m["AdjacentLinkF1"] for m in row_metrics])),
        "mean_ExtremeAccuracy": float(np.mean([m["ExtremeAccuracy"] for m in row_metrics])),
        "mean_ExactStack": float(np.mean([m["ExactStack"] for m in row_metrics])),
    }
    if family_stats:
        summary["family_means"] = family_stats
    return summary


if __name__ == "__main__":
    # Quick sanity check
    target = "I14 I03 I21 I08 I17 I02"
    pred_exact = "I14 I03 I21 I08 I17 I02"
    pred_rev = "I02 I17 I08 I21 I03 I14"
    pred_partial = "I14 I03 I21 I08 I99 I98"
    
    print("Exact Match:", compute_row_score(pred_exact, target))
    print("Reversed Order:", compute_row_score(pred_rev, target))
    print("Partial Match (4/6):", compute_row_score(pred_partial, target))
