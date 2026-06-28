"""
Create community structure visualizations.
"""

import sys
sys.path.insert(0, '../src')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets import load_karate_club
from spectral_community_detection import SpectralCommunityDetector, compute_modularity_matrix_dense
from baselines import LouvainAlgorithm
from visualizations import visualize_communities, plot_eigenvalue_spectrum
import networkx as nx
import numpy as np

print("Creating community structure visualizations...")
print("=" * 60)

G, ground_truth = load_karate_club()

# 1. Ground Truth
print("\n1. Ground Truth Communities...")
visualize_communities(G, ground_truth, 
    title='Karate Club - Ground Truth Communities',
    save_path='../figures/karate_ground_truth.png')
plt.close()

# 2. Spectral Method
print("2. Spectral Clustering...")
detector = SpectralCommunityDetector(n_clusters=2)
labels_spectral = detector.fit_predict(nx.to_numpy_array(G))
visualize_communities(G, labels_spectral,
    title='Karate Club - Spectral Clustering',
    save_path='../figures/karate_spectral.png')
plt.close()

# 3. Louvain
print("3. Louvain Algorithm...")
lv = LouvainAlgorithm()
labels_louvain = lv.fit_predict(G)
visualize_communities(G, labels_louvain,
    title='Karate Club - Louvain Algorithm',
    save_path='../figures/karate_louvain.png')
plt.close()

# 4. Eigenvalue spectrum
print("4. Eigenvalue Spectrum...")
B = compute_modularity_matrix_dense(nx.to_numpy_array(G))
eigenvalues = np.linalg.eigvalsh(B)
plot_eigenvalue_spectrum(eigenvalues,
    title='Eigenvalue Spectrum of Modularity Matrix (Karate Club)',
    save_path='../figures/eigenvalue_spectrum.png')
plt.close()

print("\n" + "=" * 60)
print("✓ All visualizations created!")
print("Check the figures/ directory for:")
print("  - karate_ground_truth.png")
print("  - karate_spectral.png")
print("  - karate_louvain.png")
print("  - eigenvalue_spectrum.png")