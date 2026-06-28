"""
Visualization utilities for community detection results.
Creates publication-quality plots for paper figures.
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
import pandas as pd
import seaborn as sns

# Set publication-quality style
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300

# Professional color palette
COLORS = {
    'Spectral': '#2E86AB',      # Blue
    'LeadingEigenvector': '#A23B72',  # Magenta
    'NormalizedCut': '#F18F01',  # Orange
    'Louvain': '#C73E1D',       # Red
    'LabelPropagation': '#3B1F2B',  # Dark purple
    'GirvanNewman': '#6A994E'   # Green
}


def visualize_communities(G: nx.Graph, labels: np.ndarray, 
                         pos: Optional[Dict] = None,
                         title: str = "Community Structure",
                         node_size: int = 400,
                         save_path: Optional[str] = None):
    """
    Visualize graph with community structure using professional styling.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if pos is None:
        pos = nx.spring_layout(G, seed=42, k=2/np.sqrt(len(G)))
    
    # Create colormap
    unique_labels = np.unique(labels)
    n_communities = len(unique_labels)
    
    # Use distinct colors
    cmap = plt.cm.get_cmap('Set2', n_communities)
    
    # Draw nodes with community colors
    for i, label in enumerate(unique_labels):
        mask = labels == label
        nodes = np.where(mask)[0]
        nx.draw_networkx_nodes(G, pos, 
                              nodelist=nodes.tolist(),
                              node_color=[cmap(i)],
                              node_size=node_size,
                              alpha=0.9,
                              edgecolors='white',
                              linewidths=2,
                              label=f'Community {int(label)}',
                              ax=ax)
    
    # Draw edges with varying thickness based on weight (if weighted)
    nx.draw_networkx_edges(G, pos, 
                          alpha=0.2, 
                          width=1.5,
                          edge_color='gray',
                          ax=ax)
    
    # Draw labels for small graphs
    if len(G) <= 50:
        nx.draw_networkx_labels(G, pos, 
                               font_size=8,
                               font_color='black',
                               ax=ax)
    
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='best', framealpha=0.9, title='Communities')
    ax.axis('off')
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to {save_path}")
    
    return fig


def plot_modularity_comparison(results_df: pd.DataFrame,
                               save_path: Optional[str] = None):
    """
    Create professional bar plot comparing modularity scores.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Group by dataset
    datasets = results_df['dataset'].unique()
    algorithms = results_df['algorithm'].unique()
    
    x = np.arange(len(datasets))
    width = 0.8 / len(algorithms)
    
    # Custom colors for each algorithm
    colors = [COLORS.get(algo, '#333333') for algo in algorithms]
    
    for i, (algo, color) in enumerate(zip(algorithms, colors)):
        df_algo = results_df[results_df['algorithm'] == algo]
        values = []
        for d in datasets:
            val = df_algo[df_algo['dataset'] == d]['modularity'].values
            values.append(val[0] if len(val) > 0 else 0)
        
        bars = ax.bar(x + i * width, values, width, 
                     label=algo.replace('Propagation', ' Prop.'),
                     color=color,
                     edgecolor='white',
                     linewidth=1.5,
                     alpha=0.9)
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            if abs(val) > 0.01:  # Only show if significant
                ax.annotate(f'{val:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom',
                           fontsize=8, rotation=90 if len(datasets) > 3 else 0)
    
    ax.set_xlabel('Dataset', fontsize=13, fontweight='bold')
    ax.set_ylabel('Modularity Score', fontsize=13, fontweight='bold')
    ax.set_title('Modularity Comparison Across Algorithms', 
                fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x + width * (len(algorithms) - 1) / 2)
    ax.set_xticklabels([d.replace('PlantedPartition', 'PP-') for d in datasets], 
                       rotation=30, ha='right')
    ax.legend(loc='upper right', framealpha=0.95, edgecolor='gray')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linewidth=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to {save_path}")
    
    return fig


def plot_nmi_comparison(results_df: pd.DataFrame,
                       save_path: Optional[str] = None):
    """
    Create professional bar plot comparing NMI scores.
    """
    # Filter out rows without NMI
    df_nmi = results_df.dropna(subset=['nmi'])
    
    if len(df_nmi) == 0:
        print("No NMI data available for plotting")
        return None
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    datasets = df_nmi['dataset'].unique()
    algorithms = df_nmi['algorithm'].unique()
    
    x = np.arange(len(datasets))
    width = 0.8 / len(algorithms)
    
    colors = [COLORS.get(algo, '#333333') for algo in algorithms]
    
    for i, (algo, color) in enumerate(zip(algorithms, colors)):
        df_algo = df_nmi[df_nmi['algorithm'] == algo]
        values = []
        for d in datasets:
            val = df_algo[df_algo['dataset'] == d]['nmi'].values
            values.append(val[0] if len(val) > 0 else 0)
        
        bars = ax.bar(x + i * width, values, width,
                     label=algo.replace('Propagation', ' Prop.'),
                     color=color,
                     edgecolor='white',
                     linewidth=1.5,
                     alpha=0.9)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            if val > 0.1:
                ax.annotate(f'{val:.2f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom',
                           fontsize=9)
    
    ax.set_xlabel('Dataset', fontsize=13, fontweight='bold')
    ax.set_ylabel('Normalized Mutual Information', fontsize=13, fontweight='bold')
    ax.set_title('NMI Comparison vs Ground Truth', 
                fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x + width * (len(algorithms) - 1) / 2)
    ax.set_xticklabels([d.replace('PlantedPartition', 'PP-') for d in datasets],
                       rotation=30, ha='right')
    ax.legend(loc='upper right', framealpha=0.95, edgecolor='gray')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to {save_path}")
    
    return fig


def plot_scalability(scalability_df: pd.DataFrame,
                    log_scale: bool = True,
                    save_path: Optional[str] = None):
    """
    Plot scalability results with professional styling.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    
    for algo in scalability_df['algorithm'].unique():
        df_algo = scalability_df[scalability_df['algorithm'] == algo]
        
        x = df_algo['n_nodes']
        y = df_algo['runtime']
        
        color = COLORS.get(algo, '#333333')
        marker = {'Spectral': 'o', 'NormalizedCut': 's', 
                 'Louvain': '^', 'LabelPropagation': 'D'}.get(algo, 'o')
        
        ax.plot(x, y, marker=marker, linewidth=2.5, markersize=8,
               label=algo.replace('Propagation', ' Prop.'),
               color=color, markeredgecolor='white', markeredgewidth=1.5,
               alpha=0.9)
    
    ax.set_xlabel('Number of Nodes', fontsize=13, fontweight='bold')
    ax.set_ylabel('Runtime (seconds)', fontsize=13, fontweight='bold')
    
    title = 'Scalability Analysis: Runtime vs Graph Size'
    if log_scale:
        ax.set_xscale('log')
        ax.set_yscale('log')
        title += ' (Log-Log Scale)'
    
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc='upper left', framealpha=0.95, edgecolor='gray')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add annotation for complexity
    if log_scale:
        ax.text(0.95, 0.05, 'Slope ≈ 2 indicates O(n²) complexity\nSlope ≈ 3 indicates O(n³) complexity',
               transform=ax.transAxes, fontsize=9,
               verticalalignment='bottom', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to {save_path}")
    
    return fig


def plot_comparison_heatmap(results_df: pd.DataFrame, 
                           metric: str = 'nmi',
                           title: Optional[str] = None,
                           save_path: Optional[str] = None):
    """
    Create professional heatmap comparing algorithms.
    """
    # Pivot data
    pivot = results_df.pivot_table(
        index='dataset',
        columns='algorithm',
        values=metric,
        aggfunc='first'
    )
    
    # Rename datasets for cleaner display
    pivot.index = [idx.replace('PlantedPartition', 'PP-') for idx in pivot.index]
    pivot.columns = [col.replace('Propagation', ' Prop.') for col in pivot.columns]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create heatmap with custom colors
    cmap = sns.diverging_palette(250, 15, s=75, l=40, n=9, center="light", as_cmap=True) if metric == 'modularity' else 'YlOrRd'
    
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap=cmap,
                cbar_kws={'label': metric.upper(), 'shrink': 0.8},
                linewidths=1, linecolor='white',
                annot_kws={'size': 11, 'weight': 'bold'},
                ax=ax)
    
    ax.set_title(title or f'{metric.upper()} Comparison Heatmap', 
                fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel('Algorithm', fontsize=12, fontweight='bold')
    ax.set_ylabel('Dataset', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to {save_path}")
    
    return fig


def plot_eigenvalue_spectrum(eigenvalues: np.ndarray, 
                            title: str = "Eigenvalue Spectrum",
                            save_path: Optional[str] = None):
    """
    Plot eigenvalue spectrum of modularity matrix.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sort eigenvalues
    eig_sorted = np.sort(eigenvalues)[::-1]
    
    # Plot
    x = np.arange(1, len(eig_sorted) + 1)
    ax.bar(x, eig_sorted, color=COLORS['Spectral'], alpha=0.7, edgecolor='white')
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, label='λ = 0')
    
    # Highlight positive eigenvalues
    positive_mask = eig_sorted > 0
    ax.bar(x[positive_mask], eig_sorted[positive_mask], 
          color=COLORS['Louvain'], alpha=0.9, edgecolor='white',
          label='Positive (indicates communities)')
    
    ax.set_xlabel('Eigenvalue Index', fontsize=13, fontweight='bold')
    ax.set_ylabel('Eigenvalue', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to {save_path}")
    
    return fig


def create_all_figures(results_df: pd.DataFrame, 
                      scalability_df: pd.DataFrame,
                      output_dir: str = 'figures'):
    """
    Generate all publication-quality figures.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating all figures with improved styling...")
    
    # 1. NMI comparison
    plot_nmi_comparison(results_df, save_path=f'{output_dir}/nmi_comparison.png')
    plt.close()
    
    # 2. Modularity comparison
    plot_modularity_comparison(results_df, save_path=f'{output_dir}/modularity_comparison.png')
    plt.close()
    
    # 3. Scalability (linear scale)
    plot_scalability(scalability_df, log_scale=False, 
                    save_path=f'{output_dir}/scalability_linear.png')
    plt.close()
    
    # 4. Scalability (log scale)
    plot_scalability(scalability_df, log_scale=True,
                    save_path=f'{output_dir}/scalability_loglog.png')
    plt.close()
    
    # 5. Heatmap
    plot_comparison_heatmap(results_df, metric='nmi',
                           save_path=f'{output_dir}/nmi_heatmap.png')
    plt.close()
    
    # 6. Modularity heatmap
    plot_comparison_heatmap(results_df, metric='modularity',
                           save_path=f'{output_dir}/modularity_heatmap.png')
    plt.close()
    
    print(f"\n✓ All figures saved to {output_dir}/")


if __name__ == "__main__":
    # Test visualizations
    from datasets import load_karate_club
    from spectral_community_detection import SpectralCommunityDetector
    
    print("Testing Visualizations")
    print("=" * 60)
    
    # Load data
    G, ground_truth = load_karate_club()
    
    # Run algorithm
    detector = SpectralCommunityDetector(n_clusters=2)
    labels = detector.fit_predict(nx.to_numpy_array(G))
    
    # Visualize
    visualize_communities(G, labels, title="Spectral Clustering on Karate Club",
                         save_path='figures/test_visualization.png')
    plt.close()
    
    print("✓ Visualization test complete!")