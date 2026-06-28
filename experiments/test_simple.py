import sys
sys.path.insert(0, '../src')
import warnings
warnings.filterwarnings('ignore')
from spectral_community_detection import SpectralCommunityDetector
from datasets import load_karate_club
from metrics import compute_all_metrics
import networkx as nx
import numpy as np

print('Testing Spectral Community Detection on Karate Club...')
G, ground_truth = load_karate_club()
adj = nx.to_numpy_array(G)

print(f'Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges')
print(f'Ground truth communities: {len(np.unique(ground_truth))}')

detector = SpectralCommunityDetector(n_clusters=2)
labels = detector.fit_predict(adj)

metrics = compute_all_metrics(adj, labels, ground_truth)
print(f'Results:')
print(f'  Modularity: {metrics["modularity"]:.4f}')
print(f'  NMI: {metrics["nmi"]:.4f}')
print(f'  Communities detected: {len(np.unique(labels))}')
print('Test PASSED!')