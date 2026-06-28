"""
Extended experiments: Large-scale networks and parameter sensitivity analysis.
"""

import sys
sys.path.insert(0, '../src')

import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import time
from typing import Dict, List

# Import algorithms
from spectral_community_detection import SpectralCommunityDetector, leading_eigenvector_method
from baselines import LouvainAlgorithm, LabelPropagation
from baselines_extended import WalkTrap, FastModularity, SpectralClusteringNJW
from datasets import generate_planted_partition, load_karate_club
from metrics import compute_nmi, compute_modularity
from visualizations import plot_scalability


def run_large_scale_test():
    """
    Test algorithms on increasingly large networks (up to 20,000 nodes).
    """
    print("="*70)
    print("LARGE SCALE EXPERIMENTS")
    print("="*70)
    
    results = []
    
    # Test sizes
    sizes = [1000, 2000, 5000, 10000, 20000]
    algorithms = {
        'Louvain': lambda: LouvainAlgorithm(),
        'LabelPropagation': lambda: LabelPropagation(),
        'Spectral': lambda: SpectralCommunityDetector(n_clusters=2),
    }
    
    for n in sizes:
        print(f"\n--- Testing n={n} nodes ---")
        
        # Generate graph
        G, gt = generate_planted_partition(n, 2, 0.3, 0.05, seed=42)
        print(f"  Generated graph: {n} nodes, {G.number_of_edges()} edges")
        
        for algo_name, algo_factory in algorithms.items():
            print(f"  Running {algo_name}...", end=' ')
            
            try:
                algo = algo_factory()
                start = time.time()
                labels = algo.fit_predict(G)
                runtime = time.time() - start
                
                # Compute metrics
                adj = nx.to_numpy_array(G)
                mod = compute_modularity(adj, labels)
                nmi = compute_nmi(gt, labels)
                
                print(f"Runtime: {runtime:.2f}s, Modularity: {mod:.4f}, NMI: {nmi:.4f}")
                
                results.append({
                    'n_nodes': n,
                    'algorithm': algo_name,
                    'runtime': runtime,
                    'modularity': mod,
                    'nmi': nmi,
                    'n_edges': G.number_of_edges()
                })
                
            except Exception as e:
                print(f"FAILED: {e}")
                results.append({
                    'n_nodes': n,
                    'algorithm': algo_name,
                    'runtime': np.nan,
                    'modularity': np.nan,
                    'nmi': np.nan,
                    'n_edges': G.number_of_edges()
                })
    
    df = pd.DataFrame(results)
    df.to_csv('results/large_scale_results.csv', index=False)
    print("\n✓ Results saved to results/large_scale_results.csv")
    
    # Plot scalability
    plot_scalability(df, log_scale=True, save_path='../figures/scalability_large_scale.png')
    plt.close()
    
    return df


def run_parameter_sensitivity():
    """
    Analyze sensitivity to key parameters.
    """
    print("\n" + "="*70)
    print("PARAMETER SENSITIVITY ANALYSIS")
    print("="*70)
    
    # Load Karate Club
    G, gt = load_karate_club()
    adj = nx.to_numpy_array(G)
    
    results = []
    
    # 1. Spectral: Effect of number of clusters (k)
    print("\n1. Spectral: Effect of n_clusters")
    k_values = [2, 3, 4, 5, 6]
    for k in k_values:
        detector = SpectralCommunityDetector(n_clusters=k)
        labels = detector.fit_predict(adj)
        mod = detector.modularity_
        nmi = compute_nmi(gt, labels)
        print(f"   k={k}: Modularity={mod:.4f}, NMI={nmi:.4f}, Communities={len(np.unique(labels))}")
        results.append({
            'parameter': 'n_clusters',
            'value': k,
            'algorithm': 'Spectral',
            'modularity': mod,
            'nmi': nmi,
            'n_communities': len(np.unique(labels))
        })
    
    # 2. Louvain: Effect of resolution parameter
    print("\n2. Louvain: Effect of resolution")
    resolutions = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
    for res in resolutions:
        algo = LouvainAlgorithm(resolution=res)
        labels = algo.fit_predict(G)
        mod = algo.modularity_
        nmi = compute_nmi(gt, labels)
        print(f"   γ={res}: Modularity={mod:.4f}, NMI={nmi:.4f}, Communities={len(np.unique(labels))}")
        results.append({
            'parameter': 'resolution',
            'value': res,
            'algorithm': 'Louvain',
            'modularity': mod,
            'nmi': nmi,
            'n_communities': len(np.unique(labels))
        })
    
    # 3. Label Propagation: Effect of max iterations
    print("\n3. Label Propagation: Effect of max_iterations")
    max_iters = [10, 50, 100, 200, 500]
    for max_iter in max_iters:
        algo = LabelPropagation(max_iterations=max_iter)
        labels = algo.fit_predict(G)
        adj_array = nx.to_numpy_array(G)
        mod = compute_modularity(adj_array, labels)
        nmi = compute_nmi(gt, labels)
        print(f"   max_iter={max_iter}: Modularity={mod:.4f}, NMI={nmi:.4f}, Communities={len(np.unique(labels))}")
        results.append({
            'parameter': 'max_iterations',
            'value': max_iter,
            'algorithm': 'LabelPropagation',
            'modularity': mod,
            'nmi': nmi,
            'n_communities': len(np.unique(labels))
        })
    
    # 4. WalkTrap: Effect of walk length
    print("\n4. WalkTrap: Effect of walk_length")
    walk_lengths = [2, 3, 4, 5, 6]
    for wl in walk_lengths:
        algo = WalkTrap(n_clusters=2, walk_length=wl)
        labels = algo.fit_predict(G)
        adj_array = nx.to_numpy_array(G)
        mod = compute_modularity(adj_array, labels)
        nmi = compute_nmi(gt, labels)
        print(f"   walk_length={wl}: Modularity={mod:.4f}, NMI={nmi:.4f}")
        results.append({
            'parameter': 'walk_length',
            'value': wl,
            'algorithm': 'WalkTrap',
            'modularity': mod,
            'nmi': nmi,
            'n_communities': len(np.unique(labels))
        })
    
    df = pd.DataFrame(results)
    df.to_csv('results/parameter_sensitivity.csv', index=False)
    print("\n✓ Results saved to results/parameter_sensitivity.csv")
    
    # Create visualization
    plot_parameter_sensitivity(df, save_path='../figures/parameter_sensitivity.png')
    plt.close()
    
    return df


def plot_parameter_sensitivity(df: pd.DataFrame, save_path: str = None):
    """
    Visualize parameter sensitivity results.
    """
    import seaborn as sns
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    parameters = df['parameter'].unique()
    
    for idx, param in enumerate(parameters):
        ax = axes[idx // 2, idx % 2]
        data = df[df['parameter'] == param]
        algo = data['algorithm'].iloc[0]
        
        # Plot modularity and NMI
        ax2 = ax.twinx()
        
        line1 = ax.plot(data['value'], data['modularity'], 
                       marker='o', linewidth=2, markersize=8,
                       label='Modularity', color='#2E86AB')
        line2 = ax2.plot(data['value'], data['nmi'], 
                        marker='s', linewidth=2, markersize=8,
                        label='NMI', color='#F18F01')
        
        ax.set_xlabel(f'{param} (value)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Modularity', fontsize=11, fontweight='bold', color='#2E86AB')
        ax2.set_ylabel('NMI', fontsize=11, fontweight='bold', color='#F18F01')
        ax.set_title(f'{algo}: Sensitivity to {param}', 
                    fontsize=13, fontweight='bold')
        
        ax.tick_params(axis='y', labelcolor='#2E86AB')
        ax2.tick_params(axis='y', labelcolor='#F18F01')
        
        # Combine legends
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='best')
        
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to {save_path}")
    
    return fig


def run_extended_algorithm_comparison():
    """
    Compare all algorithms including extended baselines.
    """
    print("\n" + "="*70)
    print("EXTENDED ALGORITHM COMPARISON")
    print("="*70)
    
    G, gt = load_karate_club()
    
    algorithms = {
        'Spectral (Modularity)': SpectralCommunityDetector(n_clusters=2),
        'Spectral (NJW)': SpectralClusteringNJW(n_clusters=2),
        'Louvain': LouvainAlgorithm(),
        'Label Propagation': LabelPropagation(),
        'WalkTrap': WalkTrap(n_clusters=2),
        'Fast Modularity': FastModularity(),
    }
    
    results = []
    
    for name, algo in algorithms.items():
        print(f"\n{name}:")
        try:
            start = time.time()
            labels = algo.fit_predict(G)
            runtime = time.time() - start
            
            adj = nx.to_numpy_array(G)
            mod = compute_modularity(adj, labels)
            nmi = compute_nmi(gt, labels)
            
            print(f"  Modularity: {mod:.4f}, NMI: {nmi:.4f}, Runtime: {runtime:.4f}s")
            print(f"  Communities: {len(np.unique(labels))}")
            
            results.append({
                'algorithm': name,
                'modularity': mod,
                'nmi': nmi,
                'runtime': runtime,
                'n_communities': len(np.unique(labels))
            })
        except Exception as e:
            print(f"  ERROR: {e}")
    
    df = pd.DataFrame(results)
    df.to_csv('results/extended_comparison.csv', index=False)
    print("\n✓ Results saved to results/extended_comparison.csv")
    
    return df


def main():
    """
    Run all extended experiments.
    """
    import os
    os.makedirs('results', exist_ok=True)
    
    print("Extended Experiments Suite")
    print("="*70)
    
    # 1. Parameter sensitivity
    run_parameter_sensitivity()
    
    # 2. Extended algorithm comparison
    run_extended_algorithm_comparison()
    
    # 3. Large scale test (optional - may take time)
    print("\nDo you want to run large-scale tests? (may take 5-10 minutes)")
    print("Press Ctrl+C to skip, or wait 3 seconds to continue...")
    
    try:
        import time
        time.sleep(3)
        run_large_scale_test()
    except KeyboardInterrupt:
        print("\nSkipped large-scale test.")
    
    print("\n" + "="*70)
    print("All extended experiments complete!")
    print("Check results/ and figures/ directories for outputs.")
    print("="*70)


if __name__ == "__main__":
    main()