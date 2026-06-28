"""
Extended baseline algorithms for comparison.
Includes WalkTrap-like and Infomap-inspired methods.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from sklearn.cluster import AgglomerativeClustering
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


class WalkTrap:
    """
    WalkTrap algorithm - community detection using random walks.
    
    Based on the idea that random walks tend to stay within communities.
    Uses hierarchical clustering based on walk distances.
    
    Reference: Pons & Latapy (2005)
    """
    
    def __init__(self, n_clusters: int = 2, walk_length: int = 3):
        """
        Initialize WalkTrap.
        
        Args:
            n_clusters: Number of communities
            walk_length: Length of random walks
        """
        self.n_clusters = n_clusters
        self.walk_length = walk_length
        self.labels_ = None
        
    def _compute_transition_matrix(self, G: nx.Graph) -> np.ndarray:
        """
        Compute transition probability matrix for random walks.
        """
        n = G.number_of_nodes()
        adj = nx.to_numpy_array(G)
        
        # Normalize by degree
        degrees = adj.sum(axis=1)
        degrees[degrees == 0] = 1  # Avoid division by zero
        
        P = adj / degrees[:, np.newaxis]
        return P
    
    def _compute_walk_distances(self, P: np.ndarray) -> np.ndarray:
        """
        Compute distances based on random walk probabilities.
        """
        n = P.shape[0]
        
        # Compute P^t for t = 1 to walk_length
        Pt = np.eye(n)
        distances = np.zeros((n, n))
        
        for t in range(1, self.walk_length + 1):
            Pt = Pt @ P
            
            # Add squared Euclidean distance at each step
            for i in range(n):
                for j in range(i + 1, n):
                    distances[i, j] += np.sum((Pt[i] - Pt[j]) ** 2)
                    distances[j, i] = distances[i, j]
        
        # Convert to similarity (inverse of distance)
        distances = np.sqrt(distances)
        max_dist = distances.max()
        if max_dist > 0:
            similarities = 1 - distances / max_dist
        else:
            similarities = np.eye(n)
            
        return similarities
    
    def fit(self, G: nx.Graph) -> 'WalkTrap':
        """
        Run WalkTrap algorithm.
        """
        n = G.number_of_nodes()
        
        # Compute transition matrix
        P = self._compute_transition_matrix(G)
        
        # Compute walk-based distances
        similarities = self._compute_walk_distances(P)
        
        # Convert to distance matrix for clustering
        distances = 1 - similarities
        
        # Hierarchical clustering
        clustering = AgglomerativeClustering(
            n_clusters=self.n_clusters,
            metric='precomputed',
            linkage='average'
        )
        
        self.labels_ = clustering.fit_predict(distances)
        
        return self
    
    def fit_predict(self, G: nx.Graph) -> np.ndarray:
        """Fit and return labels."""
        self.fit(G)
        return self.labels_


class FastModularity:
    """
    Fast modularity optimization using greedy agglomerative approach.
    Similar to Clauset-Newman-Moore but optimized.
    """
    
    def __init__(self, resolution: float = 1.0):
        self.resolution = resolution
        self.labels_ = None
        self.modularity_history_ = []
        
    def fit(self, G: nx.Graph) -> 'FastModularity':
        """
        Run fast modularity optimization.
        """
        n = G.number_of_nodes()
        
        # Initialize: each node in its own community
        communities = {i: {i} for i in range(n)}
        node_to_comm = {i: i for i in range(n)}
        
        # Compute degrees and m
        degrees = dict(G.degree())
        m = sum(degrees.values()) / 2
        
        if m == 0:
            self.labels_ = np.zeros(n, dtype=int)
            return self
        
        # Initialize modularity
        Q = 0.0
        self.modularity_history_.append(Q)
        
        # Compute initial delta Q for all pairs
        # delta_Q_ij = 1/(2m) - k_i*k_j/(2m)^2 for connected nodes
        delta_Q = {}
        for u, v in G.edges():
            comm_u, comm_v = node_to_comm[u], node_to_comm[v]
            if comm_u != comm_v:
                delta_Q[(min(comm_u, comm_v), max(comm_u, comm_v))] = \
                    1.0 / (2 * m) - self.resolution * degrees[u] * degrees[v] / ((2 * m) ** 2)
        
        # Track community degrees
        comm_degrees = {i: degrees[i] for i in range(n)}
        
        # Merge communities greedily
        while len(communities) > 1:
            if not delta_Q:
                break
            
            # Find best merge
            best_pair = max(delta_Q, key=delta_Q.get)
            best_delta_Q = delta_Q[best_pair]
            
            if best_delta_Q <= 0:
                break
            
            comm_i, comm_j = best_pair
            
            # Merge smaller into larger
            if len(communities[comm_j]) > len(communities[comm_i]):
                comm_i, comm_j = comm_j, comm_i
            
            # Perform merge
            for node in communities[comm_j]:
                node_to_comm[node] = comm_i
            communities[comm_i].update(communities[comm_j])
            del communities[comm_j]
            
            # Update modularity
            Q += best_delta_Q
            self.modularity_history_.append(Q)
            
            # Update delta_Q (simplified - only update for affected communities)
            # Remove old entries
            keys_to_remove = [k for k in delta_Q if comm_j in k]
            for k in keys_to_remove:
                del delta_Q[k]
        
        # Create labels
        self.labels_ = np.array([node_to_comm[i] for i in range(n)])
        
        # Relabel to contiguous integers
        unique_labels = np.unique(self.labels_)
        label_map = {old: new for new, old in enumerate(unique_labels)}
        self.labels_ = np.array([label_map[l] for l in self.labels_])
        
        return self
    
    def fit_predict(self, G: nx.Graph) -> np.ndarray:
        """Fit and return labels."""
        self.fit(G)
        return self.labels_


class SpectralClusteringNJW:
    """
    Normalized spectral clustering (Ng, Jordan, Weiss 2002).
    Different from our modularity-based approach.
    """
    
    def __init__(self, n_clusters: int = 2):
        self.n_clusters = n_clusters
        self.labels_ = None
        
    def fit(self, G: nx.Graph) -> 'SpectralClusteringNJW':
        """
        Run normalized spectral clustering.
        """
        from sklearn.cluster import KMeans
        
        # Get adjacency matrix
        adj = nx.to_numpy_array(G)
        n = adj.shape[0]
        
        # Compute degree matrix
        degrees = adj.sum(axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees + 1e-10))
        
        # Normalized Laplacian
        L_sym = np.eye(n) - D_inv_sqrt @ adj @ D_inv_sqrt
        
        # Compute smallest k eigenvectors (excluding the first)
        from scipy.linalg import eigh
        eigenvalues, eigenvectors = eigh(L_sym, subset_by_index=[1, self.n_clusters])
        
        # Normalize rows to unit length
        row_norms = np.linalg.norm(eigenvectors, axis=1, keepdims=True)
        eigenvectors = eigenvectors / (row_norms + 1e-10)
        
        # K-means clustering
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.labels_ = kmeans.fit_predict(eigenvectors)
        
        return self
    
    def fit_predict(self, G: nx.Graph) -> np.ndarray:
        """Fit and return labels."""
        self.fit(G)
        return self.labels_


def run_large_scale_experiment(algorithm, G: nx.Graph, ground_truth=None):
    """
    Run experiment with memory and time monitoring.
    """
    import time
    import tracemalloc
    
    # Start memory tracking
    tracemalloc.start()
    start_time = time.time()
    
    # Run algorithm
    labels = algorithm.fit_predict(G)
    
    runtime = time.time() - start_time
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    # Compute metrics
    from metrics import compute_all_metrics
    adj = nx.to_numpy_array(G)
    metrics = compute_all_metrics(adj, labels, ground_truth)
    metrics['runtime'] = runtime
    metrics['memory_mb'] = peak / 1024 / 1024
    
    return metrics


if __name__ == "__main__":
    from datasets import load_karate_club, generate_planted_partition
    from metrics import compute_nmi
    
    print("Testing Extended Baseline Algorithms")
    print("=" * 60)
    
    G, ground_truth = load_karate_club()
    
    # WalkTrap
    print("\n1. WalkTrap Algorithm")
    wt = WalkTrap(n_clusters=2, walk_length=3)
    labels_wt = wt.fit_predict(G)
    nmi_wt = compute_nmi(ground_truth, labels_wt)
    print(f"   Communities: {len(np.unique(labels_wt))}")
    print(f"   NMI: {nmi_wt:.4f}")
    
    # Fast Modularity
    print("\n2. Fast Modularity (CNM-style)")
    fm = FastModularity()
    labels_fm = fm.fit_predict(G)
    nmi_fm = compute_nmi(ground_truth, labels_fm)
    print(f"   Communities: {len(np.unique(labels_fm))}")
    print(f"   Final modularity in history: {fm.modularity_history_[-1]:.4f}")
    print(f"   NMI: {nmi_fm:.4f}")
    
    # Spectral NJW
    print("\n3. Normalized Spectral Clustering (NJW)")
    njw = SpectralClusteringNJW(n_clusters=2)
    labels_njw = njw.fit_predict(G)
    nmi_njw = compute_nmi(ground_truth, labels_njw)
    print(f"   Communities: {len(np.unique(labels_njw))}")
    print(f"   NMI: {nmi_njw:.4f}")