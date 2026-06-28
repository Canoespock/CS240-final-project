"""
Evaluation metrics for community detection algorithms.
Includes modularity, NMI, ARI, and other standard metrics.
"""

import numpy as np
from scipy.special import comb
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from typing import Dict, List, Tuple, Optional
import networkx as nx


def compute_modularity(adj_matrix: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Newman-Girvan modularity.
    
    Q = (1/2m) * sum_{ij} [A_{ij} - (d_i * d_j)/(2m)] * delta(c_i, c_j)
    
    Args:
        adj_matrix: Adjacency matrix
        labels: Community labels
        
    Returns:
        Modularity score (higher is better, typically in [-0.5, 1])
    """
    n = adj_matrix.shape[0]
    degrees = adj_matrix.sum(axis=1)
    m = degrees.sum() / 2
    
    if m == 0:
        return 0.0
    
    Q = 0.0
    for i in range(n):
        for j in range(n):
            if labels[i] == labels[j]:
                Q += adj_matrix[i, j] - (degrees[i] * degrees[j]) / (2 * m)
    
    return Q / (2 * m)


def compute_nmi(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Compute Normalized Mutual Information (NMI).
    
    Measures the agreement between two partitions, normalized by the average entropy.
    Range: [0, 1] where 1 is perfect agreement.
    
    Args:
        labels_true: Ground truth labels
        labels_pred: Predicted labels
        
    Returns:
        NMI score
    """
    return normalized_mutual_info_score(labels_true, labels_pred)


def compute_ari(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Compute Adjusted Rand Index (ARI).
    
    Measures the similarity between two clusterings, adjusted for chance.
    Range: [-1, 1] where 1 is perfect agreement, 0 is random.
    
    Args:
        labels_true: Ground truth labels
        labels_pred: Predicted labels
        
    Returns:
        ARI score
    """
    return adjusted_rand_score(labels_true, labels_pred)


def compute_purity(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Compute clustering purity.
    
    For each cluster, assign the most frequent ground truth label,
    then compute accuracy.
    
    Args:
        labels_true: Ground truth labels
        labels_pred: Predicted labels
        
    Returns:
        Purity score in [0, 1]
    """
    contingency = _compute_contingency(labels_true, labels_pred)
    return np.sum(np.amax(contingency, axis=0)) / np.sum(contingency)


def compute_f1_score(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Compute pairwise F1 score for community detection.
    
    Based on pairs of nodes being in the same/different communities.
    
    Args:
        labels_true: Ground truth labels
        labels_pred: Predicted labels
        
    Returns:
        F1 score
    """
    n = len(labels_true)
    
    # Count pairs
    tp = 0  # Same in both
    fp = 0  # Same in pred, different in true
    fn = 0  # Different in pred, same in true
    
    for i in range(n):
        for j in range(i + 1, n):
            same_true = (labels_true[i] == labels_true[j])
            same_pred = (labels_pred[i] == labels_pred[j])
            
            if same_true and same_pred:
                tp += 1
            elif not same_true and same_pred:
                fp += 1
            elif same_true and not same_pred:
                fn += 1
    
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def _compute_contingency(labels_true: np.ndarray, labels_pred: np.ndarray) -> np.ndarray:
    """
    Compute contingency matrix between two labelings.
    """
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    
    contingency = np.zeros((len(classes), len(clusters)), dtype=int)
    
    for i, c in enumerate(classes):
        for j, k in enumerate(clusters):
            contingency[i, j] = np.sum((labels_true == c) & (labels_pred == k))
    
    return contingency


def compute_conductance(G_adj: np.ndarray, labels: np.ndarray, community_id: int) -> float:
    """
    Compute conductance for a specific community.
    
    Conductance measures the "outwardness" of a community:
    phi(S) = cut(S, V\S) / min(vol(S), vol(V\S))
    
    Lower conductance indicates better community structure.
    
    Args:
        G_adj: Adjacency matrix
        labels: Community labels
        community_id: ID of community to evaluate
        
    Returns:
        Conductance value
    """
    n = G_adj.shape[0]
    mask = (labels == community_id)
    community_nodes = np.where(mask)[0]
    other_nodes = np.where(~mask)[0]
    
    if len(community_nodes) == 0 or len(community_nodes) == n:
        return 0.0
    
    # Compute cut size (edges from community to outside)
    cut_size = np.sum(G_adj[np.ix_(community_nodes, other_nodes)])
    
    # Compute volume (sum of degrees within community)
    degrees = G_adj.sum(axis=1)
    volume_S = np.sum(degrees[community_nodes])
    volume_V = np.sum(degrees)
    volume_not_S = volume_V - volume_S
    
    # Conductance
    if volume_S == 0 or volume_not_S == 0:
        return 0.0
    
    conductance = cut_size / min(volume_S, volume_not_S)
    return conductance


def compute_average_conductance(G_adj: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute average conductance across all communities.
    """
    unique_labels = np.unique(labels)
    conductances = []
    
    for label in unique_labels:
        phi = compute_conductance(G_adj, labels, label)
        conductances.append(phi)
    
    return np.mean(conductances)


def compute_coverage(G_adj: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute coverage - fraction of edges within communities.
    
    Higher coverage indicates better community structure.
    """
    n_edges = np.sum(G_adj) / 2
    
    if n_edges == 0:
        return 0.0
    
    within_edges = 0
    for label in np.unique(labels):
        mask = (labels == label)
        community_nodes = np.where(mask)[0]
        within_edges += np.sum(G_adj[np.ix_(community_nodes, community_nodes)]) / 2
    
    return within_edges / n_edges


def compute_all_metrics(adj_matrix: np.ndarray, labels_pred: np.ndarray, 
                        labels_true: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute all available metrics.
    
    Args:
        adj_matrix: Adjacency matrix
        labels_pred: Predicted community labels
        labels_true: Ground truth labels (optional)
        
    Returns:
        Dictionary of metric names to values
    """
    metrics = {
        'modularity': compute_modularity(adj_matrix, labels_pred),
        'conductance': compute_average_conductance(adj_matrix, labels_pred),
        'coverage': compute_coverage(adj_matrix, labels_pred),
        'n_communities': len(np.unique(labels_pred))
    }
    
    if labels_true is not None:
        metrics['nmi'] = compute_nmi(labels_true, labels_pred)
        metrics['ari'] = compute_ari(labels_true, labels_pred)
        metrics['purity'] = compute_purity(labels_true, labels_pred)
        metrics['f1'] = compute_f1_score(labels_true, labels_pred)
    
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Metrics"):
    """
    Pretty print metrics.
    """
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")
    
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key:20s}: {value:10.4f}")
        else:
            print(f"  {key:20s}: {value}")


if __name__ == "__main__":
    # Test metrics
    from datasets import load_karate_club, generate_planted_partition
    
    print("Testing Evaluation Metrics")
    print("=" * 60)
    
    # Karate Club
    G, ground_truth = load_karate_club()
    adj = nx.to_numpy_array(G)
    
    # Test with ground truth as prediction
    metrics = compute_all_metrics(adj, ground_truth, ground_truth)
    print_metrics(metrics, "Ground Truth on Karate Club")
    
    # Test with random partition
    random_labels = np.random.randint(0, 2, size=len(ground_truth))
    metrics = compute_all_metrics(adj, random_labels, ground_truth)
    print_metrics(metrics, "Random Partition on Karate Club")
    
    # Test on synthetic data
    G_synth, gt_synth = generate_planted_partition(100, 2, 0.3, 0.05, seed=42)
    adj_synth = nx.to_numpy_array(G_synth)
    
    metrics = compute_all_metrics(adj_synth, gt_synth, gt_synth)
    print_metrics(metrics, "Planted Partition (Ground Truth)")