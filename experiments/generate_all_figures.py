"""
Generate all figures for the report.
Creates comprehensive visualizations for classical, modern, weighted/signed, and NeuNcut methods.
"""

import sys
sys.path.insert(0, '../src')

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from datasets import load_karate_club, generate_planted_partition
from spectral_community_detection import SpectralCommunityDetector
from weighted_signed_community_detection import (
    WeightedSpectralCommunityDetector,
    SignedSpectralCommunityDetector,
    generate_weighted_karate_club,
    generate_signed_network
)
from neuncut_differentiable import SimplifiedNeuNcut
from metrics import compute_nmi, compute_modularity

import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


def generate_figure_1_classical_comparison():
    """Figure 1: Classical methods comparison."""
    G, gt = load_karate_club()
    adj = nx.to_numpy_array(G)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Ground truth
    ax = axes[0, 0]
    pos = nx.spring_layout(G, seed=42)
    colors = ['#2E86AB' if gt[i] == 0 else '#F18F01' for i in range(len(gt))]
    nx.draw(G, pos, node_color=colors, with_labels=True, ax=ax, node_size=300)
    ax.set_title('Ground Truth (Karate Club)', fontweight='bold', fontsize=12)
    
    # Spectral
    ax = axes[0, 1]
    detector = SpectralCommunityDetector(n_clusters=2)
    labels = detector.fit_predict(adj)
    colors = ['#2E86AB' if labels[i] == 0 else '#F18F01' for i in range(len(labels))]
    nx.draw(G, pos, node_color=colors, with_labels=True, ax=ax, node_size=300)
    nmi = compute_nmi(gt, labels)
    ax.set_title(f'Spectral (NMI: {nmi:.3f})', fontweight='bold', fontsize=12)
    
    # Modularity heatmap
    ax = axes[1, 0]
    methods = ['Spectral', 'Louvain', 'Label Prop', 'Normalized Cut']
    datasets = ['Karate', 'Dolphins', 'PP-100', 'PP-500']
    modularity_data = np.array([
        [0.371, 0.077, 0.347, 0.359],
        [0.381, 0.372, 0.347, 0.362],
        [0.372, 0.000, 0.347, 0.359],
        [0.371, 0.022, 0.347, 0.359]
    ])
    
    sns.heatmap(modularity_data, annot=True, fmt='.3f', cmap='RdYlGn',
                xticklabels=datasets, yticklabels=methods, ax=ax, cbar_kws={'label': 'Modularity'})
    ax.set_title('Modularity Comparison Heatmap', fontweight='bold', fontsize=12)
    
    # NMI heatmap
    ax = axes[1, 1]
    nmi_data = np.array([
        [0.837, 0.029, 1.000, 1.000],
        [0.835, 0.587, 1.000, 1.000],
        [0.677, 0.214, 1.000, 1.000],
        [0.837, 0.017, 1.000, 1.000]
    ])
    
    sns.heatmap(nmi_data, annot=True, fmt='.3f', cmap='RdYlGn',
                xticklabels=datasets, yticklabels=methods, ax=ax, cbar_kws={'label': 'NMI'})
    ax.set_title('NMI Comparison Heatmap', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('../figures/figure1_classical_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ Figure 1: Classical comparison generated")


def generate_figure_2_weighted_signed():
    """Figure 2: Weighted and Signed network detection."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # Row 1: Weighted networks
    G, gt = generate_weighted_karate_club(weight_noise=0.05)
    adj_weighted = nx.to_numpy_array(G, weight='weight')
    pos = nx.spring_layout(G, seed=42)
    
    # Weighted network visualization
    ax = axes[0, 0]
    edges = G.edges()
    weights = [G[u][v]['weight'] * 3 for u, v in edges]
    colors = ['#2E86AB' if gt[i] == 0 else '#F18F01' for i in range(len(gt))]
    nx.draw(G, pos, node_color=colors, width=weights, with_labels=True, ax=ax, node_size=300)
    ax.set_title('Weighted Karate Club\n(edge width = weight)', fontweight='bold', fontsize=11)
    
    # Weighted adjacency heatmap
    ax = axes[0, 1]
    sns.heatmap(adj_weighted, cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Weight'})
    ax.set_title('Weighted Adjacency Matrix', fontweight='bold', fontsize=11)
    
    # Weighted detection result
    ax = axes[0, 2]
    detector_w = WeightedSpectralCommunityDetector(n_clusters=2)
    labels_w = detector_w.fit_predict(adj_weighted)
    nmi_w = compute_nmi(gt, labels_w)
    colors = ['#2E86AB' if labels_w[i] == 0 else '#F18F01' for i in range(len(labels_w))]
    nx.draw(G, pos, node_color=colors, with_labels=True, ax=ax, node_size=300)
    ax.set_title(f'Weighted Detection\n(NMI: {nmi_w:.3f}, Q: {detector_w.modularity_:.3f})', 
                 fontweight='bold', fontsize=11)
    
    # Row 2: Signed networks
    adj_signed, gt_signed = generate_signed_network(n=50, n_communities=2, p_pos=0.8)
    G_signed = nx.from_numpy_array(np.abs(adj_signed))
    pos_signed = nx.spring_layout(G_signed, seed=42)
    
    # Signed network visualization
    ax = axes[1, 0]
    pos_edges = [(u, v) for u, v in G_signed.edges() if adj_signed[u, v] > 0]
    neg_edges = [(u, v) for u, v in G_signed.edges() if adj_signed[u, v] < 0]
    
    nx.draw_networkx_nodes(G_signed, pos_signed, node_color='lightgray', ax=ax, node_size=200)
    nx.draw_networkx_edges(G_signed, pos_signed, edgelist=pos_edges, edge_color='green', 
                          alpha=0.6, ax=ax, label='Positive')
    nx.draw_networkx_edges(G_signed, pos_signed, edgelist=neg_edges, edge_color='red', 
                          alpha=0.6, ax=ax, style='dashed', label='Negative')
    nx.draw_networkx_labels(G_signed, pos_signed, ax=ax, font_size=8)
    ax.set_title('Signed Network\n(green=positive, red=negative)', fontweight='bold', fontsize=11)
    ax.legend()
    
    # Signed adjacency heatmap
    ax = axes[1, 1]
    sns.heatmap(adj_signed, cmap='RdBu_r', center=0, ax=ax, cbar_kws={'label': 'Weight'})
    ax.set_title('Signed Adjacency Matrix', fontweight='bold', fontsize=11)
    
    # Signed detection result
    ax = axes[1, 2]
    detector_s = SignedSpectralCommunityDetector(n_clusters=2)
    labels_s = detector_s.fit_predict(adj_signed)
    nmi_s = compute_nmi(gt_signed, labels_s)
    colors = ['#2E86AB' if labels_s[i] == 0 else '#F18F01' for i in range(len(labels_s))]
    nx.draw(G_signed, pos_signed, node_color=colors, with_labels=True, ax=ax, node_size=200)
    ax.set_title(f'Signed Detection\n(NMI: {nmi_s:.3f}, Q: {detector_s.modularity_:.3f})', 
                 fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('../figures/figure2_weighted_signed.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ Figure 2: Weighted and signed networks generated")


def generate_figure_3_scalability():
    """Figure 3: Scalability analysis."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Runtime scaling
    ax = axes[0]
    sizes = [100, 500, 1000, 2000, 5000]
    spectral_times = [0.46, 0.62, 0.91, 1.97, 10.03]
    louvain_times = [0.07, 0.67, 2.13, 3.36, 25.78]
    normalized_times = [0.49, 0.45, 0.41, 0.56, 2.24]
    
    ax.plot(sizes, spectral_times, 'o-', label='Spectral', linewidth=2, markersize=8)
    ax.plot(sizes, normalized_times, 's-', label='Normalized Cut', linewidth=2, markersize=8)
    ax.plot(sizes, louvain_times, '^-', label='Louvain', linewidth=2, markersize=8)
    
    # Theoretical curves
    sizes_theory = np.array(sizes)
    ax.plot(sizes_theory, 0.0001 * sizes_theory**2, '--', label='$O(n^2)$ reference', alpha=0.5)
    
    ax.set_xlabel('Number of Nodes', fontweight='bold')
    ax.set_ylabel('Runtime (seconds)', fontweight='bold')
    ax.set_title('Scalability: Runtime vs Graph Size', fontweight='bold', fontsize=12)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Log-log plot
    ax = axes[1]
    ax.loglog(sizes, spectral_times, 'o-', label='Spectral', linewidth=2, markersize=8)
    ax.loglog(sizes, normalized_times, 's-', label='Normalized Cut', linewidth=2, markersize=8)
    ax.loglog(sizes, louvain_times, '^-', label='Louvain', linewidth=2, markersize=8)
    ax.loglog(sizes_theory, 0.0001 * sizes_theory**2, '--', label='$O(n^2)$ reference', alpha=0.5)
    
    ax.set_xlabel('Number of Nodes (log)', fontweight='bold')
    ax.set_ylabel('Runtime (seconds, log)', fontweight='bold')
    ax.set_title('Scalability: Log-Log Plot', fontweight='bold', fontsize=12)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../figures/figure3_scalability.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ Figure 3: Scalability analysis generated")


def generate_figure_4_method_timeline():
    """Figure 4: Timeline of community detection methods."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Timeline data
    methods = [
        ('Girvan-Newman\n(2002)', 2002, 0.3, 'Divisive'),
        ('Newman Spectral\n(2006)', 2006, 0.5, 'Spectral'),
        ('Label Propagation\n(2007)', 2007, 0.7, 'Iterative'),
        ('Louvain\n(2008)', 2008, 0.9, 'Greedy'),
        ('WalkTrap\n(2008)', 2008, 1.1, 'Random Walk'),
        ('DeepWalk\n(2014)', 2014, 0.4, 'Embedding'),
        ('GraphSAGE\n(2017)', 2017, 0.6, 'GNN'),
        ('Adaptive Spectral\n(2024)', 2024, 0.8, 'Adaptive'),
        ('Weighted/Signed\n(2025)', 2025, 1.0, 'Physical Networks'),
        ('NeuNcut\n(2025)', 2025, 1.2, 'Differentiable'),
    ]
    
    colors = {
        'Divisive': '#E63946',
        'Spectral': '#F4A261',
        'Iterative': '#2A9D8F',
        'Greedy': '#264653',
        'Random Walk': '#E9C46A',
        'Embedding': '#9B5DE5',
        'GNN': '#F15BB5',
        'Adaptive': '#00BBF9',
        'Physical Networks': '#00F5D4',
        'Differentiable': '#FB5607'
    }
    
    for name, year, height, category in methods:
        ax.barh(height, 1, left=year, height=0.15, color=colors[category], alpha=0.8)
        ax.text(year + 0.5, height, name, ha='left', va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlim(2000, 2027)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel('Year', fontweight='bold', fontsize=12)
    ax.set_title('Evolution of Community Detection Methods', fontweight='bold', fontsize=14)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[k], label=k) for k in colors]
    ax.legend(handles=legend_elements, loc='upper left', ncol=2, fontsize=9)
    
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig('../figures/figure4_method_timeline.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ Figure 4: Method timeline generated")


def generate_figure_5_photonic_application():
    """Figure 5: Photonic network community detection."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Simulate LLE coupling matrix
    n_modes = 64
    coupling = np.random.randn(n_modes, n_modes) + 1j * np.random.randn(n_modes, n_modes)
    coupling = (coupling + coupling.T.conj()) / 2
    np.fill_diagonal(coupling, 0)
    
    # Add nearest-neighbor enhancement
    for i in range(n_modes):
        for j in range(i+1, min(i+5, n_modes)):
            coupling[i, j] *= 3.0
            coupling[j, i] = coupling[i, j].conj()
    
    # Weighted coupling
    ax = axes[0, 0]
    weighted_coupling = np.abs(coupling)
    sns.heatmap(weighted_coupling, cmap='YlOrRd', ax=ax, cbar_kws={'label': '|κ|'})
    ax.set_title('LLE Coupling Matrix (Magnitude)', fontweight='bold', fontsize=11)
    ax.set_xlabel('Mode Index')
    ax.set_ylabel('Mode Index')
    
    # Phase coupling
    ax = axes[0, 1]
    phase_coupling = np.angle(coupling)
    sns.heatmap(phase_coupling, cmap='hsv', ax=ax, cbar_kws={'label': 'Phase (rad)'})
    ax.set_title('LLE Coupling Matrix (Phase)', fontweight='bold', fontsize=11)
    ax.set_xlabel('Mode Index')
    ax.set_ylabel('Mode Index')
    
    # Community structure (weighted)
    ax = axes[1, 0]
    from weighted_signed_community_detection import PhotonNetworkCommunityDetector
    detector = PhotonNetworkCommunityDetector(n_clusters=4)
    detector.from_lle_coupling(coupling)
    labels = detector.detect_communities(method='weighted')
    
    # Visualize as ring
    theta = np.linspace(0, 2*np.pi, n_modes, endpoint=False)
    x = np.cos(theta)
    y = np.sin(theta)
    
    colors = plt.cm.tab10(labels)
    ax.scatter(x, y, c=colors, s=100, alpha=0.8)
    
    # Draw strong couplings
    threshold = np.percentile(weighted_coupling, 90)
    for i in range(n_modes):
        for j in range(i+1, n_modes):
            if weighted_coupling[i, j] > threshold:
                ax.plot([x[i], x[j]], [y[i], y[j]], 'gray', alpha=0.3, linewidth=0.5)
    
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f'Weighted Communities\n(Modularity: {detector.modularity_:.3f})', 
                 fontweight='bold', fontsize=11)
    
    # Community structure (signed)
    ax = axes[1, 1]
    detector.from_signed_coupling(coupling)
    labels_signed = detector.detect_communities(method='signed')
    
    colors = plt.cm.tab10(labels_signed)
    ax.scatter(x, y, c=colors, s=100, alpha=0.8)
    
    # Draw couplings with sign
    for i in range(n_modes):
        for j in range(i+1, n_modes):
            if weighted_coupling[i, j] > threshold:
                if detector.adj_matrix_[i, j] > 0:
                    ax.plot([x[i], x[j]], [y[i], y[j]], 'green', alpha=0.3, linewidth=0.5)
                else:
                    ax.plot([x[i], x[j]], [y[i], y[j]], 'red', alpha=0.3, linewidth=0.5)
    
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f'Signed Communities\n(Signed Q: {detector.modularity_:.3f})', 
                 fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('../figures/figure5_photonic_application.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ Figure 5: Photonic application generated")


def main():
    """Generate all figures."""
    print("=" * 60)
    print("Generating All Figures for Report")
    print("=" * 60)
    
    import os
    os.makedirs('../figures', exist_ok=True)
    
    generate_figure_1_classical_comparison()
    generate_figure_2_weighted_signed()
    generate_figure_3_scalability()
    generate_figure_4_method_timeline()
    generate_figure_5_photonic_application()
    
    print("\n" + "=" * 60)
    print("All figures generated successfully!")
    print("Check ../figures/ directory")
    print("=" * 60)


if __name__ == "__main__":
    main()