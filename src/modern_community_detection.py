"""
Modern community detection methods aligned with current research trends.
Includes GNN-based, adaptive, and overlapping community detection.
"""

import numpy as np
import networkx as nx
from typing import List, Tuple, Optional, Dict
from collections import defaultdict
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import silhouette_score
import warnings


class AdaptiveSpectralCommunityDetection:
    """
    Adaptive spectral clustering that automatically determines the number of communities
    using eigenvalue gap analysis and silhouette score.
    
    Reference: Von Luxburg (2007) - A tutorial on spectral clustering
    """
    
    def __init__(self, max_clusters: int = 10, method: str = 'eigen_gap'):
        """
        Args:
            max_clusters: Maximum number of communities to consider
            method: 'eigen_gap' or 'silhouette' for selecting k
        """
        self.max_clusters = max_clusters
        self.method = method
        self.labels_ = None
        self.n_clusters_ = None
        self.eigenvalues_ = None
        
    def fit(self, adj_matrix: np.ndarray):
        """
        Fit adaptive spectral clustering.
        """
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import eigsh
        
        n = adj_matrix.shape[0]
        
        # Compute normalized Laplacian
        degrees = adj_matrix.sum(axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees + 1e-10))
        L_sym = np.eye(n) - D_inv_sqrt @ adj_matrix @ D_inv_sqrt
        
        # Compute eigenvalues
        k_evals = min(self.max_clusters + 1, n - 1)
        try:
            eigenvalues, eigenvectors = eigsh(
                csr_matrix(L_sym), k=k_evals, which='SM'
            )
        except:
            # Fall back to dense
            eigenvalues, eigenvectors = np.linalg.eigh(L_sym)
            eigenvalues = eigenvalues[:k_evals]
            eigenvectors = eigenvectors[:, :k_evals]
        
        self.eigenvalues_ = eigenvalues
        
        # Select optimal k
        if self.method == 'eigen_gap':
            # Eigenvalue gap heuristic
            gaps = np.diff(eigenvalues)
            k_optimal = np.argmax(gaps[:self.max_clusters]) + 1
        else:
            # Silhouette score maximization
            k_optimal = self._select_k_by_silhouette(eigenvectors[:, 1:], adj_matrix)
        
        self.n_clusters_ = k_optimal
        
        # Perform clustering with optimal k
        X = eigenvectors[:, 1:k_optimal+1]
        row_norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / (row_norms + 1e-10)
        
        kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
        self.labels_ = kmeans.fit_predict(X)
        
        return self
    
    def _select_k_by_silhouette(self, eigenvectors, adj_matrix):
        """Select k using silhouette score."""
        best_k = 2
        best_score = -1
        
        for k in range(2, min(self.max_clusters + 1, eigenvectors.shape[1] + 1)):
            X = eigenvectors[:, :k]
            row_norms = np.linalg.norm(X, axis=1, keepdims=True)
            X = X / (row_norms + 1e-10)
            
            labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
            
            if len(np.unique(labels)) > 1:
                score = silhouette_score(X, labels)
                if score > best_score:
                    best_score = score
                    best_k = k
        
        return best_k
    
    def fit_predict(self, adj_matrix: np.ndarray) -> np.ndarray:
        self.fit(adj_matrix)
        return self.labels_


class OverlappingCommunityDetection:
    """
    Detect overlapping communities where nodes can belong to multiple communities.
    Uses Non-negative Matrix Factorization (NMF).
    
    Reference: Psorakis et al. (2011) - Overlapping community detection using Bayesian NMF
    """
    
    def __init__(self, n_communities: int = 2, threshold: float = 0.1):
        """
        Args:
            n_communities: Number of communities
            threshold: Membership threshold for assigning nodes to communities
        """
        self.n_communities = n_communities
        self.threshold = threshold
        self.memberships_ = None  # Soft memberships [n_nodes x n_communities]
        self.labels_ = None  # Hard assignment (primary community)
        
    def fit(self, adj_matrix: np.ndarray, max_iter: int = 100):
        """
        Fit overlapping community detection using NMF.
        """
        n = adj_matrix.shape[0]
        
        # Initialize
        H = np.random.rand(n, self.n_communities)
        W = np.random.rand(n, self.n_communities)
        
        # Multiplicative updates for NMF: A ≈ W @ H.T
        for _ in range(max_iter):
            # Update H
            WH = W @ H.T
            WH[WH == 0] = 1e-10
            H *= (W.T @ adj_matrix).T / (W.T @ WH).T
            
            # Update W
            WH = W @ H.T
            WH[WH == 0] = 1e-10
            W *= (adj_matrix @ H) / (WH @ H)
            
            # Normalize
            W = W / (W.sum(axis=0, keepdims=True) + 1e-10)
        
        # Normalize memberships
        memberships = W / (W.sum(axis=1, keepdims=True) + 1e-10)
        self.memberships_ = memberships
        
        # Hard assignment to primary community
        self.labels_ = np.argmax(memberships, axis=1)
        
        return self
    
    def get_community_memberships(self) -> np.ndarray:
        """Get soft community memberships."""
        return self.memberships_
    
    def get_overlapping_communities(self) -> Dict[int, List[int]]:
        """
        Get communities with overlapping membership.
        Returns: {community_id: [nodes]}
        """
        communities = defaultdict(list)
        for node in range(len(self.labels_)):
            for comm in range(self.n_communities):
                if self.memberships_[node, comm] > self.threshold:
                    communities[comm].append(node)
        return dict(communities)
    
    def fit_predict(self, adj_matrix: np.ndarray) -> np.ndarray:
        self.fit(adj_matrix)
        return self.labels_


class GraphSAGECommunityDetection:
    """
    GraphSAGE-inspired unsupervised community detection.
    Uses neighborhood aggregation and embedding clustering.
    
    Reference: Hamilton et al. (2017) - Inductive representation learning on large graphs
    """
    
    def __init__(self, n_communities: int = 2, embedding_dim: int = 16, 
                 n_layers: int = 2, aggregator: str = 'mean'):
        """
        Args:
            n_communities: Number of communities
            embedding_dim: Dimension of node embeddings
            n_layers: Number of aggregation layers
            aggregator: 'mean', 'sum', or 'max'
        """
        self.n_communities = n_communities
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.aggregator = aggregator
        self.embeddings_ = None
        self.labels_ = None
        
    def fit(self, G: nx.Graph):
        """
        Fit GraphSAGE-style community detection.
        """
        n = G.number_of_nodes()
        
        # Initialize features (degree + random)
        degrees = np.array([G.degree(i) for i in range(n)])
        features = np.column_stack([
            degrees / (degrees.max() + 1e-10),
            np.random.randn(n, self.embedding_dim - 1) * 0.1
        ])
        
        # Multi-layer neighborhood aggregation
        for layer in range(self.n_layers):
            new_features = np.zeros((n, self.embedding_dim))
            
            for node in range(n):
                # Get neighbors
                neighbors = list(G.neighbors(node))
                
                if len(neighbors) == 0:
                    new_features[node] = features[node]
                else:
                    # Aggregate neighbor features
                    neighbor_feats = features[neighbors]
                    
                    if self.aggregator == 'mean':
                        agg = neighbor_feats.mean(axis=0)
                    elif self.aggregator == 'sum':
                        agg = neighbor_feats.sum(axis=0)
                    else:  # max
                        agg = neighbor_feats.max(axis=0)
                    
                    # Concatenate self and aggregated neighbor features
                    combined = np.concatenate([features[node], agg])
                    
                    # Project to embedding_dim
                    new_features[node] = self._project(combined, layer)
            
            features = new_features
        
        self.embeddings_ = features
        
        # Cluster embeddings
        kmeans = KMeans(n_clusters=self.n_communities, random_state=42, n_init=10)
        self.labels_ = kmeans.fit_predict(features)
        
        return self
    
    def _project(self, x: np.ndarray, layer: int) -> np.ndarray:
        """Simple projection with random weights."""
        np.random.seed(42 + layer)
        W = np.random.randn(len(x), self.embedding_dim) * np.sqrt(2.0 / len(x))
        return np.maximum(0, x @ W)  # ReLU activation
    
    def fit_predict(self, G: nx.Graph) -> np.ndarray:
        self.fit(G)
        return self.labels_


class DeepWalkCommunityDetection:
    """
    DeepWalk-inspired community detection using random walk embeddings.
    
    Reference: Perozzi et al. (2014) - DeepWalk: Online learning of social representations
    """
    
    def __init__(self, n_communities: int = 2, walk_length: int = 10, 
                 n_walks: int = 10, embedding_dim: int = 16,
                 window_size: int = 5):
        """
        Args:
            n_communities: Number of communities
            walk_length: Length of each random walk
            n_walks: Number of walks per node
            embedding_dim: Dimension of node embeddings
            window_size: Context window for Skip-gram
        """
        self.n_communities = n_communities
        self.walk_length = walk_length
        self.n_walks = n_walks
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.embeddings_ = None
        self.labels_ = None
        
    def fit(self, G: nx.Graph):
        """
        Fit DeepWalk-style community detection.
        """
        n = G.number_of_nodes()
        
        # Generate random walks
        walks = self._generate_walks(G)
        
        # Create co-occurrence matrix
        cooccur = self._build_cooccurrence(walks, n)
        
        # Factorize using SVD (simplified version of Skip-gram)
        U, S, Vt = np.linalg.svd(cooccur, full_matrices=False)
        self.embeddings_ = U[:, :self.embedding_dim] * np.sqrt(S[:self.embedding_dim])
        
        # Cluster embeddings
        kmeans = KMeans(n_clusters=self.n_communities, random_state=42, n_init=10)
        self.labels_ = kmeans.fit_predict(self.embeddings_)
        
        return self
    
    def _generate_walks(self, G: nx.Graph) -> List[List[int]]:
        """Generate random walks from each node."""
        walks = []
        for node in G.nodes():
            for _ in range(self.n_walks):
                walk = [node]
                current = node
                for _ in range(self.walk_length - 1):
                    neighbors = list(G.neighbors(current))
                    if len(neighbors) == 0:
                        break
                    current = np.random.choice(neighbors)
                    walk.append(current)
                walks.append(walk)
        return walks
    
    def _build_cooccurrence(self, walks: List[List[int]], n: int) -> np.ndarray:
        """Build co-occurrence matrix from walks."""
        cooccur = np.zeros((n, n))
        for walk in walks:
            for i, node in enumerate(walk):
                # Window context
                start = max(0, i - self.window_size)
                end = min(len(walk), i + self.window_size + 1)
                for j in range(start, end):
                    if i != j:
                        cooccur[node, walk[j]] += 1
        return cooccur
    
    def fit_predict(self, G: nx.Graph) -> np.ndarray:
        self.fit(G)
        return self.labels_


class StochasticBlockModelInference:
    """
    Stochastic Block Model (SBM) inference using Expectation-Maximization.
    Finds communities by modeling the generative process.
    
    Reference: Holland et al. (1983) - Stochastic blockmodels
    """
    
    def __init__(self, n_communities: int = 2, max_iter: int = 50):
        """
        Args:
            n_communities: Number of communities
            max_iter: Maximum EM iterations
        """
        self.n_communities = n_communities
        self.max_iter = max_iter
        self.labels_ = None
        self.theta_ = None  # Community connection probabilities
        
    def fit(self, adj_matrix: np.ndarray):
        """
        Fit SBM using EM algorithm.
        """
        n = adj_matrix.shape[0]
        
        # Initialize community assignments randomly
        gamma = np.random.rand(n, self.n_communities)
        gamma = gamma / gamma.sum(axis=1, keepdims=True)
        
        for iteration in range(self.max_iter):
            # M-step: Estimate parameters
            n_k = gamma.sum(axis=0)
            pi = n_k / n  # Community priors
            
            # Connection probabilities between communities
            theta = np.zeros((self.n_communities, self.n_communities))
            for k in range(self.n_communities):
                for l in range(self.n_communities):
                    numerator = (gamma[:, k:k+1] @ gamma[:, l:l+1].T * adj_matrix).sum()
                    denominator = (gamma[:, k:k+1] @ gamma[:, l:l+1].T).sum()
                    theta[k, l] = numerator / (denominator + 1e-10)
            
            # E-step: Update assignments
            gamma_new = np.zeros((n, self.n_communities))
            for i in range(n):
                for k in range(self.n_communities):
                    log_prob = np.log(pi[k] + 1e-10)
                    for j in range(n):
                        if i != j:
                            for l in range(self.n_communities):
                                if adj_matrix[i, j] == 1:
                                    log_prob += gamma[j, l] * np.log(theta[k, l] + 1e-10)
                                else:
                                    log_prob += gamma[j, l] * np.log(1 - theta[k, l] + 1e-10)
                    gamma_new[i, k] = np.exp(log_prob)
            
            gamma_new = gamma_new / (gamma_new.sum(axis=1, keepdims=True) + 1e-10)
            
            # Check convergence
            if np.abs(gamma_new - gamma).max() < 1e-4:
                break
            
            gamma = gamma_new
        
        self.labels_ = np.argmax(gamma, axis=1)
        self.theta_ = theta
        
        return self
    
    def fit_predict(self, adj_matrix: np.ndarray) -> np.ndarray:
        self.fit(adj_matrix)
        return self.labels_


def compare_modern_methods(G: nx.Graph, ground_truth: Optional[np.ndarray] = None):
    """
    Compare modern community detection methods.
    """
    from metrics import compute_nmi, compute_modularity
    
    methods = {
        'Adaptive Spectral': AdaptiveSpectralCommunityDetection(max_clusters=6),
        'Overlapping NMF': OverlappingCommunityDetection(n_communities=2),
        'GraphSAGE': GraphSAGECommunityDetection(n_communities=2),
        'DeepWalk': DeepWalkCommunityDetection(n_communities=2),
    }
    
    adj = nx.to_numpy_array(G)
    results = []
    
    print("Comparing Modern Community Detection Methods")
    print("=" * 60)
    
    for name, method in methods.items():
        print(f"\n{name}:")
        try:
            if isinstance(method, (GraphSAGECommunityDetection, DeepWalkCommunityDetection)):
                labels = method.fit_predict(G)
            else:
                labels = method.fit_predict(adj)
            
            mod = compute_modularity(adj, labels)
            
            result = {
                'method': name,
                'modularity': mod,
                'n_communities': len(np.unique(labels))
            }
            
            if ground_truth is not None:
                nmi = compute_nmi(ground_truth, labels)
                result['nmi'] = nmi
                print(f"  Modularity: {mod:.4f}, NMI: {nmi:.4f}, Communities: {len(np.unique(labels))}")
            else:
                print(f"  Modularity: {mod:.4f}, Communities: {len(np.unique(labels))}")
            
            # Special info for overlapping
            if isinstance(method, OverlappingCommunityDetection):
                overlaps = method.get_overlapping_communities()
                n_overlapping = sum(1 for node in range(len(labels)) 
                                  if (method.memberships_[node] > method.threshold).sum() > 1)
                print(f"  Overlapping nodes: {n_overlapping}")
            
            results.append(result)
            
        except Exception as e:
            print(f"  ERROR: {e}")
    
    return results


if __name__ == "__main__":
    from datasets import load_karate_club
    
    print("Testing Modern Community Detection Methods")
    print("=" * 60)
    
    G, ground_truth = load_karate_club()
    results = compare_modern_methods(G, ground_truth)