"""
Spectral Community Detection Algorithm Implementation
Based on: Newman (2006) - Finding community structure using eigenvectors
"""

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from typing import List, Tuple, Dict, Optional
import networkx as nx


class SpectralCommunityDetector:
    """
    Spectral community detection using modularity matrix optimization.
    
    This implements Newman's spectral method for community detection,
    which uses the leading eigenvectors of the modularity matrix.
    """
    
    def __init__(self, n_clusters: int = 2, use_sparse: bool = True):
        """
        Initialize the spectral community detector.
        
        Args:
            n_clusters: Number of communities to detect
            use_sparse: Whether to use sparse matrix operations
        """
        self.n_clusters = n_clusters
        self.use_sparse = use_sparse
        self.labels_ = None
        self.eigenvectors_ = None
        self.eigenvalues_ = None
        self.modularity_ = None
        
    def _compute_modularity_matrix(self, adj_matrix: csr_matrix) -> csr_matrix:
        """
        Compute the modularity matrix B = A - (d*d^T)/(2m).
        
        Args:
            adj_matrix: Adjacency matrix (sparse)
            
        Returns:
            Modularity matrix (sparse)
        """
        # Compute degrees
        degrees = np.array(adj_matrix.sum(axis=1)).flatten()
        m = degrees.sum() / 2  # Total number of edges
        
        # Compute expected connections under null model: d_i * d_j / (2m)
        # For sparse representation, we compute this on-the-fly during eigendecomposition
        # B = A - (d @ d.T) / (2m)
        
        degree_matrix = diags(degrees)
        null_model = degree_matrix @ degree_matrix / (2 * m)
        
        modularity_matrix = adj_matrix - null_model
        
        return modularity_matrix
    
    def _compute_normalized_laplacian(self, adj_matrix: csr_matrix) -> csr_matrix:
        """
        Compute normalized Laplacian L_sym = I - D^(-1/2) A D^(-1/2).
        
        Alternative spectral approach using graph Laplacian.
        """
        degrees = np.array(adj_matrix.sum(axis=1)).flatten()
        m = degrees.sum() / 2
        
        # Avoid division by zero
        degrees_inv_sqrt = np.power(degrees, -0.5, where=degrees > 0)
        D_inv_sqrt = diags(degrees_inv_sqrt)
        
        I = diags(np.ones(adj_matrix.shape[0]))
        L_norm = I - D_inv_sqrt @ adj_matrix @ D_inv_sqrt
        
        return L_norm
    
    def fit(self, adj_matrix: np.ndarray or csr_matrix) -> 'SpectralCommunityDetector':
        """
        Fit the spectral community detection model.
        
        Args:
            adj_matrix: Adjacency matrix of the graph
            
        Returns:
            self
        """
        if isinstance(adj_matrix, np.ndarray):
            adj_matrix = csr_matrix(adj_matrix)
        
        n_nodes = adj_matrix.shape[0]
        
        # Compute modularity matrix
        B = self._compute_modularity_matrix(adj_matrix)
        
        # Compute eigendecomposition (leading eigenvectors)
        # We need the eigenvectors corresponding to the largest eigenvalues
        k = min(self.n_clusters, n_nodes - 1)
        
        try:
            eigenvalues, eigenvectors = eigsh(B, k=k, which='LA')
        except Exception as e:
            # Fall back to dense if sparse fails
            B_dense = B.toarray()
            eigenvalues, eigenvectors = np.linalg.eigh(B_dense)
            # Take largest k
            idx = np.argsort(eigenvalues)[::-1][:k]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
        
        self.eigenvalues_ = eigenvalues
        self.eigenvectors_ = eigenvectors
        
        # Apply k-means clustering on eigenvector embeddings
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.labels_ = kmeans.fit_predict(eigenvectors)
        
        # Compute modularity score
        self.modularity_ = self._compute_modularity(adj_matrix, self.labels_)
        
        return self
    
    def fit_predict(self, adj_matrix: np.ndarray or csr_matrix) -> np.ndarray:
        """
        Fit the model and return community labels.
        
        Args:
            adj_matrix: Adjacency matrix
            
        Returns:
            Community labels for each node
        """
        self.fit(adj_matrix)
        return self.labels_
    
    def _compute_modularity(self, adj_matrix: csr_matrix, labels: np.ndarray) -> float:
        """
        Compute modularity score for a given partition.
        
        Q = (1/2m) * sum_{ij} [A_{ij} - (d_i * d_j)/(2m)] * delta(c_i, c_j)
        """
        if isinstance(adj_matrix, csr_matrix):
            adj_matrix = adj_matrix.toarray()
        
        n_nodes = adj_matrix.shape[0]
        degrees = adj_matrix.sum(axis=1)
        m = degrees.sum() / 2
        
        Q = 0.0
        for i in range(n_nodes):
            for j in range(n_nodes):
                if labels[i] == labels[j]:
                    Q += adj_matrix[i, j] - (degrees[i] * degrees[j]) / (2 * m)
        
        Q /= (2 * m)
        return Q
    
    def get_partition(self) -> Dict[int, List[int]]:
        """
        Get partition as a dictionary mapping community ID to list of nodes.
        
        Returns:
            Dictionary {community_id: [node_indices]}
        """
        if self.labels_ is None:
            raise ValueError("Model has not been fitted yet.")
        
        partition = {}
        for node, community in enumerate(self.labels_):
            if community not in partition:
                partition[community] = []
            partition[community].append(node)
        
        return partition


class NormalizedCutDetector:
    """
    Community detection using normalized cut spectral partitioning.
    Based on Shi & Malik (2000) normalized cut criterion.
    """
    
    def __init__(self, n_clusters: int = 2):
        self.n_clusters = n_clusters
        self.labels_ = None
        
    def fit(self, adj_matrix: np.ndarray or csr_matrix) -> 'NormalizedCutDetector':
        """
        Fit using normalized cut spectral clustering.
        """
        if isinstance(adj_matrix, np.ndarray):
            adj_matrix = csr_matrix(adj_matrix)
        
        n_nodes = adj_matrix.shape[0]
        degrees = np.array(adj_matrix.sum(axis=1)).flatten()
        
        # Compute normalized Laplacian
        degrees_inv_sqrt = np.power(degrees, -0.5, where=degrees > 0)
        D_inv_sqrt = diags(degrees_inv_sqrt)
        
        I = diags(np.ones(n_nodes))
        L_norm = I - D_inv_sqrt @ adj_matrix @ D_inv_sqrt
        
        # Compute smallest eigenvectors (excluding the trivial one)
        k = min(self.n_clusters, n_nodes - 1)
        eigenvalues, eigenvectors = eigsh(L_norm, k=k + 1, which='SM')
        
        # Skip the first eigenvector (constant vector, eigenvalue 0)
        X = eigenvectors[:, 1:self.n_clusters+1]
        
        # Normalize rows to unit length
        row_norms = np.linalg.norm(X, axis=1, keepdims=True)
        row_norms[row_norms == 0] = 1  # Avoid division by zero
        X_normalized = X / row_norms
        
        # K-means clustering
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.labels_ = kmeans.fit_predict(X_normalized)
        
        return self
    
    def fit_predict(self, adj_matrix: np.ndarray or csr_matrix) -> np.ndarray:
        self.fit(adj_matrix)
        return self.labels_


def compute_modularity_matrix_dense(adj_matrix: np.ndarray) -> np.ndarray:
    """
    Compute modularity matrix (dense version for small graphs).
    
    Args:
        adj_matrix: Dense adjacency matrix
        
    Returns:
        Dense modularity matrix
    """
    n = adj_matrix.shape[0]
    degrees = adj_matrix.sum(axis=1)
    m = degrees.sum() / 2
    
    # Null model: expected connections
    null_model = np.outer(degrees, degrees) / (2 * m)
    
    # Modularity matrix
    B = adj_matrix - null_model
    
    return B


def leading_eigenvector_method(adj_matrix: np.ndarray, max_passes: int = 10) -> np.ndarray:
    """
    Newman's leading eigenvector method for bipartitioning.
    
    Iteratively splits communities using the leading eigenvector of 
    the modularity matrix.
    
    Args:
        adj_matrix: Adjacency matrix
        max_passes: Maximum number of refinement passes
        
    Returns:
        Community labels (starting with 2 communities)
    """
    n = adj_matrix.shape[0]
    labels = np.zeros(n, dtype=int)
    
    # Initial split
    B = compute_modularity_matrix_dense(adj_matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(B)
    
    # Leading eigenvector (corresponding to largest eigenvalue)
    leading_vec = eigenvectors[:, -1]
    
    # Split based on sign
    labels[leading_vec > 0] = 1
    
    # Refinement passes
    for _ in range(max_passes):
        improved = False
        
        for community in np.unique(labels):
            # Get subgraph for this community
            mask = labels == community
            indices = np.where(mask)[0]
            
            if len(indices) <= 2:
                continue
            
            sub_adj = adj_matrix[np.ix_(mask, mask)]
            sub_B = compute_modularity_matrix_dense(sub_adj)
            
            eigenvalues, eigenvectors = np.linalg.eigh(sub_B)
            leading_vec = eigenvectors[:, -1]
            
            # If there's a positive eigenvalue, we can split further
            if eigenvalues[-1] > 1e-10:
                # Create new labels
                new_labels = labels.copy()
                new_labels[mask] = labels.max() + 1
                new_labels[indices[leading_vec > 0]] = community
                
                # Check if modularity improved
                old_Q = _modularity_dense(adj_matrix, labels)
                new_Q = _modularity_dense(adj_matrix, new_labels)
                
                if new_Q > old_Q:
                    labels = new_labels
                    improved = True
        
        if not improved:
            break
    
    return labels


def _modularity_dense(adj_matrix: np.ndarray, labels: np.ndarray) -> float:
    """Compute modularity for dense matrix."""
    n = adj_matrix.shape[0]
    degrees = adj_matrix.sum(axis=1)
    m = degrees.sum() / 2
    
    Q = 0.0
    for i in range(n):
        for j in range(n):
            if labels[i] == labels[j]:
                Q += adj_matrix[i, j] - (degrees[i] * degrees[j]) / (2 * m)
    
    return Q / (2 * m)


if __name__ == "__main__":
    # Test on Zachary's Karate Club
    from datasets import load_karate_club
    
    print("Loading Karate Club dataset...")
    G, ground_truth = load_karate_club()
    adj = nx.to_numpy_array(G)
    
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Test spectral detection
    print("\n--- Spectral Community Detection ---")
    detector = SpectralCommunityDetector(n_clusters=2)
    labels = detector.fit_predict(adj)
    
    print(f"Detected communities: {np.unique(labels)}")
    print(f"Modularity: {detector.modularity_:.4f}")
    
    partition = detector.get_partition()
    for comm, nodes in partition.items():
        print(f"Community {comm}: {len(nodes)} nodes - {nodes}")
    
    # Test normalized cut
    print("\n--- Normalized Cut Detection ---")
    nc_detector = NormalizedCutDetector(n_clusters=2)
    nc_labels = nc_detector.fit_predict(adj)
    
    nc_modularity = detector._compute_modularity(csr_matrix(adj), nc_labels)
    print(f"Normalized Cut Modularity: {nc_modularity:.4f}")