"""
Weighted and Signed Network Community Detection.
Extends spectral methods to weighted graphs and signed networks.
Critical for photonic network applications where coupling coefficients κ_ij serve as edge weights.
"""

import numpy as np
import networkx as nx
from typing import Optional, Tuple, Dict
from sklearn.cluster import KMeans


class WeightedSpectralCommunityDetector:
    """
    Spectral community detection for weighted graphs.
    
    In photonic networks, edge weights represent coupling strengths κ_ij
    between microresonators.
    
    Reference: Newman (2004) - Analysis of weighted networks
    """
    
    def __init__(self, n_clusters: int = 2, use_sparse: bool = True):
        self.n_clusters = n_clusters
        self.use_sparse = use_sparse
        self.labels_ = None
        self.modularity_ = None
        
    def _compute_weighted_modularity_matrix(self, adj_matrix: np.ndarray) -> np.ndarray:
        """
        Compute modularity matrix for weighted graphs.
        
        For weighted graph with adjacency matrix A (weights = coupling strengths):
        B_ij = A_ij - (s_i * s_j) / (2m)
        
        where s_i = sum of weights for node i (weighted degree)
        """
        # Weighted degrees (strengths)
        strengths = adj_matrix.sum(axis=1)
        m = strengths.sum() / 2  # Total weight
        
        if m == 0:
            return np.zeros_like(adj_matrix)
        
        # Null model for weighted graphs
        null_model = np.outer(strengths, strengths) / (2 * m)
        
        # Weighted modularity matrix
        B = adj_matrix - null_model
        
        return B
    
    def fit(self, adj_matrix: np.ndarray) -> 'WeightedSpectralCommunityDetector':
        """
        Fit weighted spectral community detection.
        
        Args:
            adj_matrix: Weighted adjacency matrix (can be any non-negative weights)
        """
        n_nodes = adj_matrix.shape[0]
        
        # Compute weighted modularity matrix
        B = self._compute_weighted_modularity_matrix(adj_matrix)
        
        # Eigendecomposition
        k = min(self.n_clusters, n_nodes - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(B)
        
        # Take largest k eigenvectors
        idx = np.argsort(eigenvalues)[::-1][:k]
        eigenvectors_selected = eigenvectors[:, idx]
        
        # K-means on eigenvector embeddings
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.labels_ = kmeans.fit_predict(eigenvectors_selected)
        
        # Compute weighted modularity
        self.modularity_ = self._compute_weighted_modularity(adj_matrix, self.labels_)
        
        return self
    
    def _compute_weighted_modularity(self, adj_matrix: np.ndarray, labels: np.ndarray) -> float:
        """
        Compute weighted modularity score.
        """
        n = adj_matrix.shape[0]
        strengths = adj_matrix.sum(axis=1)
        m = strengths.sum() / 2
        
        if m == 0:
            return 0.0
        
        Q = 0.0
        for i in range(n):
            for j in range(n):
                if labels[i] == labels[j]:
                    Q += adj_matrix[i, j] - (strengths[i] * strengths[j]) / (2 * m)
        
        Q /= (2 * m)
        return Q
    
    def fit_predict(self, adj_matrix: np.ndarray) -> np.ndarray:
        self.fit(adj_matrix)
        return self.labels_


class SignedSpectralCommunityDetector:
    """
    Spectral community detection for signed networks (positive/negative edges).
    
    In photonic networks, positive edges = gain/coupling, negative edges = loss/damping.
    Or in coupled mode theory: attractive vs repulsive coupling.
    
    Reference: Gomez et al. (2009) - Community detection in signed networks
    """
    
    def __init__(self, n_clusters: int = 2, lambda_param: float = 0.5):
        """
        Args:
            n_clusters: Number of communities
            lambda_param: Balance between positive and negative contributions (0-1)
        """
        self.n_clusters = n_clusters
        self.lambda_param = lambda_param
        self.labels_ = None
        self.modularity_ = None
        
    def fit(self, adj_matrix: np.ndarray) -> 'SignedSpectralCommunityDetector':
        """
        Fit signed spectral community detection.
        
        Args:
            adj_matrix: Signed adjacency matrix (positive and negative weights)
        """
        n_nodes = adj_matrix.shape[0]
        
        # Separate positive and negative edges
        A_pos = np.maximum(adj_matrix, 0)
        A_neg = np.maximum(-adj_matrix, 0)
        
        # Compute signed modularity matrix
        B = self._compute_signed_modularity_matrix(A_pos, A_neg)
        
        # Eigendecomposition
        k = min(self.n_clusters, n_nodes - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(B)
        
        # Take largest k eigenvectors
        idx = np.argsort(eigenvalues)[::-1][:k]
        eigenvectors_selected = eigenvectors[:, idx]
        
        # K-means on eigenvector embeddings
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.labels_ = kmeans.fit_predict(eigenvectors_selected)
        
        # Compute signed modularity
        self.modularity_ = self._compute_signed_modularity(adj_matrix, self.labels_)
        
        return self
    
    def _compute_signed_modularity_matrix(self, A_pos: np.ndarray, A_neg: np.ndarray) -> np.ndarray:
        """
        Compute signed modularity matrix.
        
        Following Gomez et al. (2009):
        Q = Q_pos - Q_neg
        
        where Q_pos is modularity of positive edges,
        Q_neg is modularity of negative edges.
        """
        # Positive part
        s_pos = A_pos.sum(axis=1)
        m_pos = s_pos.sum() / 2
        
        # Negative part  
        s_neg = A_neg.sum(axis=1)
        m_neg = s_neg.sum() / 2
        
        if m_pos == 0 and m_neg == 0:
            return np.zeros_like(A_pos)
        
        # Signed modularity matrix
        B_pos = np.zeros_like(A_pos) if m_pos == 0 else A_pos - np.outer(s_pos, s_pos) / (2 * m_pos)
        B_neg = np.zeros_like(A_neg) if m_neg == 0 else A_neg - np.outer(s_neg, s_neg) / (2 * m_neg)
        
        # Combined: reward positive edges within communities, penalize negative edges within communities
        B = B_pos - self.lambda_param * B_neg
        
        return B
    
    def _compute_signed_modularity(self, adj_matrix: np.ndarray, labels: np.ndarray) -> float:
        """
        Compute signed modularity score.
        """
        A_pos = np.maximum(adj_matrix, 0)
        A_neg = np.maximum(-adj_matrix, 0)
        
        s_pos = A_pos.sum(axis=1)
        m_pos = s_pos.sum() / 2
        
        s_neg = A_neg.sum(axis=1)
        m_neg = s_neg.sum() / 2
        
        Q_pos = 0.0
        Q_neg = 0.0
        
        n = adj_matrix.shape[0]
        for i in range(n):
            for j in range(n):
                if labels[i] == labels[j]:
                    Q_pos += A_pos[i, j] - (s_pos[i] * s_pos[j]) / (2 * m_pos) if m_pos > 0 else 0
                    Q_neg += A_neg[i, j] - (s_neg[i] * s_neg[j]) / (2 * m_neg) if m_neg > 0 else 0
        
        Q_pos = Q_pos / (2 * m_pos) if m_pos > 0 else 0
        Q_neg = Q_neg / (2 * m_neg) if m_neg > 0 else 0
        
        return Q_pos - Q_neg
    
    def fit_predict(self, adj_matrix: np.ndarray) -> np.ndarray:
        self.fit(adj_matrix)
        return self.labels_


class PhotonNetworkCommunityDetector:
    """
    Specialized community detection for photonic networks.
    
    Combines weighted and signed detection for microresonator networks
    where coupling coefficients κ_ij can be:
    - Real (lossless coupling)
    - Complex (with gain/loss)
    - Positive (attractive) or negative (repulsive)
    
    Directly interfaces with LLE solver outputs.
    """
    
    def __init__(self, n_clusters: int = 2, coupling_threshold: float = 0.01):
        """
        Args:
            n_clusters: Number of communities (resonator clusters)
            coupling_threshold: Minimum coupling strength to consider
        """
        self.n_clusters = n_clusters
        self.coupling_threshold = coupling_threshold
        self.labels_ = None
        self.coupling_matrix_ = None
        
    def from_lle_coupling(self, coupling_matrix: np.ndarray) -> 'PhotonNetworkCommunityDetector':
        """
        Build community detector from LLE solver coupling matrix.
        
        Args:
            coupling_matrix: Complex coupling matrix κ_ij from LLE steady-state
                            Shape: (n_modes, n_modes)
        
        Returns:
            self for method chaining
        """
        self.coupling_matrix_ = coupling_matrix
        
        # Extract real part (coupling strength)
        # For photonic networks, |κ_ij| represents coupling strength
        real_coupling = np.abs(coupling_matrix)
        
        # Threshold weak couplings
        real_coupling[real_coupling < self.coupling_threshold] = 0
        
        # Make symmetric (undirected graph)
        real_coupling = (real_coupling + real_coupling.T) / 2
        
        # Zero diagonal (no self-coupling)
        np.fill_diagonal(real_coupling, 0)
        
        self.adj_matrix_ = real_coupling
        
        return self
    
    def from_signed_coupling(self, coupling_matrix: np.ndarray, 
                            phase_threshold: float = np.pi/2) -> 'PhotonNetworkCommunityDetector':
        """
        Build signed network from coupling phases.
        
        Positive coupling: phase in [-π/2, π/2] (attractive)
        Negative coupling: phase outside [-π/2, π/2] (repulsive)
        
        Args:
            coupling_matrix: Complex coupling matrix
            phase_threshold: Phase threshold for sign determination
        """
        self.coupling_matrix_ = coupling_matrix
        
        # Magnitude as weight
        magnitude = np.abs(coupling_matrix)
        
        # Phase determines sign
        phase = np.angle(coupling_matrix)
        
        # Signed adjacency: |κ| * sign(cos(phase))
        # Positive when phase near 0 (in-phase coupling)
        # Negative when phase near π (anti-phase coupling)
        signed_adj = magnitude * np.sign(np.cos(phase))
        
        # Threshold
        signed_adj[np.abs(signed_adj) < self.coupling_threshold] = 0
        
        # Symmetrize
        signed_adj = (signed_adj + signed_adj.T) / 2
        np.fill_diagonal(signed_adj, 0)
        
        self.adj_matrix_ = signed_adj
        
        return self
    
    def detect_communities(self, method: str = 'weighted') -> np.ndarray:
        """
        Detect communities in photonic network.
        
        Args:
            method: 'weighted' for magnitude-only, 'signed' for phase-aware
        
        Returns:
            Community labels for each resonator
        """
        if not hasattr(self, 'adj_matrix_'):
            raise ValueError("Must call from_lle_coupling() or from_signed_coupling() first")
        
        if method == 'weighted':
            detector = WeightedSpectralCommunityDetector(n_clusters=self.n_clusters)
            self.labels_ = detector.fit_predict(self.adj_matrix_)
            self.modularity_ = detector.modularity_
        elif method == 'signed':
            detector = SignedSpectralCommunityDetector(n_clusters=self.n_clusters)
            self.labels_ = detector.fit_predict(self.adj_matrix_)
            self.modularity_ = detector.modularity_
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return self.labels_
    
    def get_coupling_statistics(self) -> Dict:
        """
        Get statistics about the coupling network.
        """
        if not hasattr(self, 'adj_matrix_'):
            raise ValueError("No coupling matrix loaded")
        
        adj = self.adj_matrix_
        
        return {
            'n_nodes': adj.shape[0],
            'n_edges': (adj != 0).sum() // 2,
            'total_coupling': np.abs(adj).sum() / 2,
            'mean_coupling': np.abs(adj[adj != 0]).mean() if (adj != 0).any() else 0,
            'max_coupling': np.abs(adj).max(),
            'signed': (adj < 0).any(),
            'n_positive': (adj > 0).sum() // 2,
            'n_negative': (adj < 0).sum() // 2 if (adj < 0).any() else 0
        }


def generate_weighted_karate_club(weight_noise: float = 0.1) -> Tuple[nx.Graph, np.ndarray]:
    """
    Generate weighted version of Karate Club network.
    
    Edge weights represent interaction strength with added noise.
    """
    G, ground_truth = load_karate_club_hack()
    
    # Add weights to edges
    for u, v in G.edges():
        # Base weight from node degrees
        base_weight = (G.degree(u) + G.degree(v)) / 20.0
        noise = np.random.normal(0, weight_noise)
        G[u][v]['weight'] = max(0.1, base_weight + noise)
    
    return G, ground_truth


def generate_signed_network(n: int = 50, n_communities: int = 2, 
                           p_pos: float = 0.7, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic signed network.
    
    Args:
        n: Number of nodes
        n_communities: Number of communities
        p_pos: Probability of positive edge (vs negative)
        seed: Random seed
    
    Returns:
        signed_adj: Signed adjacency matrix
        ground_truth: Community labels
    """
    np.random.seed(seed)
    
    # Assign communities
    nodes_per_comm = n // n_communities
    ground_truth = np.repeat(np.arange(n_communities), nodes_per_comm)
    if len(ground_truth) < n:
        ground_truth = np.concatenate([ground_truth, np.full(n - len(ground_truth), n_communities - 1)])
    np.random.shuffle(ground_truth)
    
    # Generate signed adjacency
    adj = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i + 1, n):
            if ground_truth[i] == ground_truth[j]:
                # Within community: mostly positive
                is_positive = np.random.random() < p_pos
                weight = np.random.uniform(0.5, 1.0)
            else:
                # Between communities: mostly negative
                is_positive = np.random.random() > p_pos
                weight = np.random.uniform(0.3, 0.8)
            
            if not is_positive:
                weight = -weight
            
            adj[i, j] = adj[j, i] = weight
    
    return adj, ground_truth


def load_karate_club_hack():
    """Quick hack to get karate club without circular import."""
    import sys
    sys.path.insert(0, '.')
    from datasets import load_karate_club
    return load_karate_club()


if __name__ == "__main__":
    print("=" * 70)
    print("WEIGHTED AND SIGNED NETWORK COMMUNITY DETECTION")
    print("For Photonic Networks and Microresonator Arrays")
    print("=" * 70)
    
    # Test 1: Weighted Karate Club
    print("\n1. Weighted Karate Club Network")
    print("-" * 50)
    
    G, gt = generate_weighted_karate_club(weight_noise=0.05)
    adj_weighted = nx.to_numpy_array(G, weight='weight')
    
    print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Weight range: [{adj_weighted[adj_weighted>0].min():.3f}, {adj_weighted.max():.3f}]")
    
    # Weighted detection
    detector_w = WeightedSpectralCommunityDetector(n_clusters=2)
    labels_w = detector_w.fit_predict(adj_weighted)
    
    from metrics import compute_nmi
    nmi_w = compute_nmi(gt, labels_w)
    print(f"Weighted Spectral: Modularity={detector_w.modularity_:.4f}, NMI={nmi_w:.4f}")
    
    # Compare with unweighted
    adj_binary = (adj_weighted > 0).astype(float)
    from spectral_community_detection import SpectralCommunityDetector
    detector_uw = SpectralCommunityDetector(n_clusters=2)
    labels_uw = detector_uw.fit_predict(adj_binary)
    nmi_uw = compute_nmi(gt, labels_uw)
    print(f"Unweighted Spectral: Modularity={detector_uw.modularity_:.4f}, NMI={nmi_uw:.4f}")
    
    # Test 2: Signed Network
    print("\n2. Synthetic Signed Network")
    print("-" * 50)
    
    adj_signed, gt_signed = generate_signed_network(n=100, n_communities=2, p_pos=0.8)
    
    n_pos = (adj_signed > 0).sum() // 2
    n_neg = (adj_signed < 0).sum() // 2
    print(f"Network: 100 nodes, {n_pos} positive edges, {n_neg} negative edges")
    
    # Signed detection
    detector_s = SignedSpectralCommunityDetector(n_clusters=2, lambda_param=0.5)
    labels_s = detector_s.fit_predict(adj_signed)
    nmi_s = compute_nmi(gt_signed, labels_s)
    print(f"Signed Spectral: Signed Modularity={detector_s.modularity_:.4f}, NMI={nmi_s:.4f}")
    
    # Test 3: LLE-like Photonic Network
    print("\n3. LLE-derived Photonic Network")
    print("-" * 50)
    
    # Simulate LLE coupling matrix (64-mode resonator)
    n_modes = 64
    coupling = np.random.randn(n_modes, n_modes) + 1j * np.random.randn(n_modes, n_modes)
    coupling = (coupling + coupling.T.conj()) / 2  # Hermitian
    np.fill_diagonal(coupling, 0)
    
    # Add structure: stronger coupling between nearby modes
    for i in range(n_modes):
        for j in range(i+1, min(i+5, n_modes)):
            coupling[i, j] *= 3.0
            coupling[j, i] = coupling[i, j].conj()
    
    # Detect communities
    photon_detector = PhotonNetworkCommunityDetector(n_clusters=4)
    photon_detector.from_lle_coupling(coupling)
    stats = photon_detector.get_coupling_statistics()
    
    print(f"Photonic network stats:")
    print(f"  Nodes: {stats['n_nodes']}")
    print(f"  Edges: {stats['n_edges']}")
    print(f"  Total coupling: {stats['total_coupling']:.2f}")
    print(f"  Mean coupling: {stats['mean_coupling']:.3f}")
    
    labels_photon = photon_detector.detect_communities(method='weighted')
    print(f"  Detected communities: {len(np.unique(labels_photon))}")
    print(f"  Modularity: {photon_detector.modularity_:.4f}")
    
    # Try signed detection
    photon_detector.from_signed_coupling(coupling)
    stats_signed = photon_detector.get_coupling_statistics()
    labels_photon_signed = photon_detector.detect_communities(method='signed')
    print(f"  Signed detection: {stats_signed['n_positive']}+ / {stats_signed['n_negative']}- edges")
    print(f"  Signed Modularity: {photon_detector.modularity_:.4f}")
    
    print("\n" + "=" * 70)
    print("All tests completed successfully!")
    print("Weighted/Signed spectral methods ready for LLE integration.")
    print("=" * 70)