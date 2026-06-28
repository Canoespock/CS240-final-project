"""
Baseline community detection algorithms for comparison.
Includes Girvan-Newman and Louvain algorithms.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import heapq


class GirvanNewman:
    """
    Girvan-Newman algorithm for community detection.
    
    Uses edge betweenness centrality to iteratively remove edges,
    revealing community structure.
    
    Reference:
    Girvan & Newman (2002) - Community structure in social and biological networks
    """
    
    def __init__(self, max_communities: Optional[int] = None):
        """
        Initialize Girvan-Newman algorithm.
        
        Args:
            max_communities: Stop when this many communities are found (None = go until no edges)
        """
        self.max_communities = max_communities
        self.labels_ = None
        self.modularity_history_ = []
        self.best_partition_ = None
        self.best_modularity_ = -np.inf
        
    def _compute_edge_betweenness(self, G: nx.Graph) -> Dict[Tuple[int, int], float]:
        """
        Compute edge betweenness centrality for all edges.
        
        Uses Brandes' algorithm for efficient computation.
        """
        return nx.edge_betweenness_centrality(G, normalized=False)
    
    def fit(self, G: nx.Graph) -> 'GirvanNewman':
        """
        Run Girvan-Newman algorithm.
        
        Args:
            G: Input graph
            
        Returns:
            self
        """
        # Work on a copy
        G_work = G.copy()
        n_nodes = G.number_of_nodes()
        
        # Track communities over time
        components_history = []
        
        while G_work.number_of_edges() > 0:
            # Compute edge betweenness
            betweenness = self._compute_edge_betweenness(G_work)
            
            # Find edge with maximum betweenness
            max_edge = max(betweenness, key=betweenness.get)
            
            # Remove the edge
            G_work.remove_edge(*max_edge)
            
            # Get connected components
            components = list(nx.connected_components(G_work))
            n_communities = len(components)
            
            # Create partition
            partition = np.zeros(n_nodes, dtype=int)
            for comm_id, component in enumerate(components):
                for node in component:
                    partition[node] = comm_id
            
            # Compute modularity
            adj = nx.to_numpy_array(G)
            modularity = self._compute_modularity(adj, partition)
            self.modularity_history_.append(modularity)
            
            # Track best partition
            if modularity > self.best_modularity_:
                self.best_modularity_ = modularity
                self.best_partition_ = partition.copy()
            
            components_history.append((n_communities, partition.copy()))
            
            # Stop condition
            if self.max_communities is not None and n_communities >= self.max_communities:
                break
        
        self.labels_ = self.best_partition_
        return self
    
    def fit_predict(self, G: nx.Graph) -> np.ndarray:
        """Fit and return labels."""
        self.fit(G)
        return self.labels_
    
    def _compute_modularity(self, adj_matrix: np.ndarray, labels: np.ndarray) -> float:
        """Compute modularity score."""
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


class LouvainAlgorithm:
    """
    Louvain algorithm for community detection.
    
    A greedy optimization method that maximizes modularity through
    iterative local moves and graph aggregation.
    
    Reference:
    Blondel et al. (2008) - Fast unfolding of communities in large networks
    """
    
    def __init__(self, resolution: float = 1.0, max_iterations: int = 100, seed: int = 42):
        """
        Initialize Louvain algorithm.
        
        Args:
            resolution: Resolution parameter (γ = 1.0 is standard modularity)
            max_iterations: Maximum number of passes
            seed: Random seed for reproducibility
        """
        self.resolution = resolution
        self.max_iterations = max_iterations
        self.seed = seed
        self.labels_ = None
        self.modularity_ = None
        
    def fit(self, G: nx.Graph) -> 'LouvainAlgorithm':
        """
        Run Louvain algorithm using NetworkX's implementation.
        
        Args:
            G: Input graph
            
        Returns:
            self
        """
        np.random.seed(self.seed)
        
        # Use NetworkX's community detection
        try:
            # Try using the greedy_modularity_communities from networkx
            from networkx.algorithms.community import greedy_modularity_communities
            
            # Find communities
            communities = list(greedy_modularity_communities(G, resolution=self.resolution))
            
            # Convert to labels
            n_nodes = G.number_of_nodes()
            self.labels_ = np.zeros(n_nodes, dtype=int)
            
            for comm_id, community in enumerate(communities):
                for node in community:
                    self.labels_[node] = comm_id
                    
        except ImportError:
            # Fallback: use our custom implementation
            self.labels_ = self._custom_louvain(G)
        
        # Compute final modularity
        adj = nx.to_numpy_array(G)
        self.modularity_ = self._compute_modularity(adj, self.labels_)
        
        return self
    
    def _custom_louvain(self, G: nx.Graph) -> np.ndarray:
        """
        Custom Louvain implementation using standard greedy modularity optimization.
        """
        n_nodes = G.number_of_nodes()
        
        # Compute adjacency and degrees
        adj_list = {i: set(G.neighbors(i)) for i in G.nodes()}
        degrees = {i: len(adj_list[i]) for i in range(n_nodes)}
        m = sum(degrees.values()) / 2
        
        if m == 0:
            return np.arange(n_nodes)
        
        # Initialize: each node in its own community
        communities = {i: {i} for i in range(n_nodes)}
        node_to_comm = {i: i for i in range(n_nodes)}
        
        # Track sum of degrees in each community
        comm_degree_sum = {i: degrees[i] for i in range(n_nodes)}
        
        changed = True
        iteration = 0
        
        while changed and iteration < self.max_iterations:
            changed = False
            iteration += 1
            
            nodes = list(range(n_nodes))
            np.random.shuffle(nodes)
            
            for node in nodes:
                current_comm = node_to_comm[node]
                
                # Compute connections to each community
                neighbor_comms = defaultdict(int)
                for neighbor in adj_list[node]:
                    neighbor_comms[node_to_comm[neighbor]] += 1
                
                # Remove node from current community
                communities[current_comm].discard(node)
                comm_degree_sum[current_comm] -= degrees[node]
                
                if len(communities[current_comm]) == 0:
                    del communities[current_comm]
                    del comm_degree_sum[current_comm]
                
                # Find best community
                best_comm = None
                best_gain = 0.0
                
                for comm_id, k_in in neighbor_comms.items():
                    if comm_id not in communities:
                        continue
                    
                    # Modularity gain
                    delta_Q = (k_in - self.resolution * degrees[node] * comm_degree_sum[comm_id] / (2 * m))
                    
                    if delta_Q > best_gain:
                        best_gain = delta_Q
                        best_comm = comm_id
                
                # Assign to best community or create new one
                if best_comm is not None and best_gain > 0:
                    node_to_comm[node] = best_comm
                    communities[best_comm].add(node)
                    comm_degree_sum[best_comm] += degrees[node]
                    changed = True
                else:
                    # Create new community for this node
                    new_comm = max(communities.keys()) + 1 if communities else 0
                    node_to_comm[node] = new_comm
                    communities[new_comm] = {node}
                    comm_degree_sum[new_comm] = degrees[node]
        
        # Reindex communities
        comm_list = list(communities.keys())
        comm_map = {old: new for new, old in enumerate(comm_list)}
        
        labels = np.zeros(n_nodes, dtype=int)
        for i in range(n_nodes):
            labels[i] = comm_map[node_to_comm[i]]
        
        return labels
    
    def fit_predict(self, G: nx.Graph) -> np.ndarray:
        """Fit and return labels."""
        self.fit(G)
        return self.labels_
    
    def _compute_modularity(self, adj_matrix: np.ndarray, labels: np.ndarray) -> float:
        """Compute modularity score."""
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


class LabelPropagation:
    """
    Label Propagation algorithm for community detection.
    
    Simple and fast algorithm where nodes adopt the majority label
    of their neighbors.
    
    Reference:
    Raghavan et al. (2007) - Near linear time algorithm to detect community structures
    """
    
    def __init__(self, max_iterations: int = 100):
        self.max_iterations = max_iterations
        self.labels_ = None
        
    def fit(self, G: nx.Graph) -> 'LabelPropagation':
        """
        Run label propagation algorithm.
        
        Args:
            G: Input graph
            
        Returns:
            self
        """
        n_nodes = G.number_of_nodes()
        
        # Initial unique labels
        labels = {i: i for i in G.nodes()}
        
        for iteration in range(self.max_iterations):
            # Random order
            nodes = list(G.nodes())
            np.random.shuffle(nodes)
            
            changed = False
            
            for node in nodes:
                if G.degree(node) == 0:
                    continue
                
                # Count neighbor labels
                neighbor_labels = defaultdict(int)
                for neighbor in G.neighbors(node):
                    neighbor_labels[labels[neighbor]] += 1
                
                # Find most common label
                if neighbor_labels:
                    max_count = max(neighbor_labels.values())
                    # Break ties randomly
                    best_labels = [l for l, c in neighbor_labels.items() if c == max_count]
                    new_label = np.random.choice(best_labels)
                    
                    if new_label != labels[node]:
                        labels[node] = new_label
                        changed = True
            
            if not changed:
                break
        
        # Convert to array format
        self.labels_ = np.array([labels[i] for i in range(n_nodes)])
        
        return self
    
    def fit_predict(self, G: nx.Graph) -> np.ndarray:
        """Fit and return labels."""
        self.fit(G)
        return self.labels_


def greedy_modularity_optimization(G: nx.Graph) -> np.ndarray:
    """
    Greedy modularity optimization (CNM algorithm).
    
    Reference:
    Clauset, Newman & Moore (2004) - Finding community structure in very large networks
    
    Args:
        G: Input graph
        
    Returns:
        Community labels
    """
    n = G.number_of_nodes()
    
    # Initial: each node in its own community
    communities = [{i} for i in G.nodes()]
    node_to_comm = {i: i for i in G.nodes()}
    
    # Precompute degrees and m
    degrees = dict(G.degree())
    m = sum(degrees.values()) / 2
    
    # Compute initial modularity matrix elements (delta Q)
    # delta_Q_ij = 1/(2m) - k_i*k_j/(2m)^2 for connected communities
    # We maintain a max-heap of possible merges
    
    heap = []
    for u, v in G.edges():
        comm_u = node_to_comm[u]
        comm_v = node_to_comm[v]
        if comm_u != comm_v:
            delta_Q = 1.0 / (2 * m) - degrees[u] * degrees[v] / ((2 * m) ** 2)
            # Use negative because heapq is min-heap
            heapq.heappush(heap, (-delta_Q, comm_u, comm_v))
    
    # Track community degrees (sum of degrees of nodes in community)
    comm_degrees = {i: degrees[i] for i in G.nodes()}
    
    # Track if a community has been merged
    active = {i: True for i in G.nodes()}
    
    while heap:
        # Get best merge
        neg_delta_Q, comm_i, comm_j = heapq.heappop(heap)
        
        # Check if communities are still active and separate
        if not active[comm_i] or not active[comm_j] or comm_i == comm_j:
            continue
        
        # Merge communities (merge smaller into larger)
        if len(communities[comm_j]) > len(communities[comm_i]):
            comm_i, comm_j = comm_j, comm_i
        
        # Perform merge
        communities[comm_i].update(communities[comm_j])
        active[comm_j] = False
        
        # Update node assignments
        for node in communities[comm_j]:
            node_to_comm[node] = comm_i
        
        # Update community degree
        comm_degrees[comm_i] += comm_degrees[comm_j]
    
    # Convert to labels
    labels = np.zeros(n, dtype=int)
    comm_id = 0
    for i, comm in enumerate(communities):
        if active[i]:
            for node in comm:
                labels[node] = comm_id
            comm_id += 1
    
    return labels


if __name__ == "__main__":
    from datasets import load_karate_club
    from metrics import compute_nmi
    
    print("Testing Baseline Algorithms on Karate Club Dataset")
    print("=" * 60)
    
    G, ground_truth = load_karate_club()
    adj = nx.to_numpy_array(G)
    
    # Girvan-Newman
    print("\n1. Girvan-Newman Algorithm")
    gn = GirvanNewman(max_communities=4)
    labels_gn = gn.fit_predict(G)
    nmi_gn = compute_nmi(ground_truth, labels_gn)
    print(f"   Communities: {len(np.unique(labels_gn))}")
    print(f"   Best Modularity: {gn.best_modularity_:.4f}")
    print(f"   NMI with ground truth: {nmi_gn:.4f}")
    
    # Louvain
    print("\n2. Louvain Algorithm")
    lv = LouvainAlgorithm()
    labels_lv = lv.fit_predict(G)
    nmi_lv = compute_nmi(ground_truth, labels_lv)
    print(f"   Communities: {len(np.unique(labels_lv))}")
    print(f"   Modularity: {lv.modularity_:.4f}")
    print(f"   NMI with ground truth: {nmi_lv:.4f}")
    
    # Label Propagation
    print("\n3. Label Propagation")
    lp = LabelPropagation()
    labels_lp = lp.fit_predict(G)
    nmi_lp = compute_nmi(ground_truth, labels_lp)
    print(f"   Communities: {len(np.unique(labels_lp))}")
    print(f"   NMI with ground truth: {nmi_lp:.4f}")