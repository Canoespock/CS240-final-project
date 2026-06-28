"""
Main experiment runner for community detection algorithms.
Reproduces results from Newman (2006) spectral method paper.
"""

import sys
sys.path.insert(0, '../src')

import numpy as np
import networkx as nx
import pandas as pd
import time
import pickle
import os
from typing import Dict, List, Tuple

# Import algorithms
from spectral_community_detection import (
    SpectralCommunityDetector, 
    NormalizedCutDetector,
    leading_eigenvector_method
)
from baselines import GirvanNewman, LouvainAlgorithm, LabelPropagation
from datasets import (
    load_karate_club, 
    load_dolphins,
    generate_planted_partition,
    generate_barabasi_albert
)
from metrics import compute_all_metrics, print_metrics
from visualizations import create_all_figures


def run_single_experiment(algorithm_name: str, 
                          G: nx.Graph, 
                          ground_truth: np.ndarray = None,
                          n_clusters: int = 2) -> Dict:
    """
    Run a single experiment with a given algorithm.
    
    Args:
        algorithm_name: Name of the algorithm to run
        G: NetworkX graph
        ground_truth: Ground truth labels (optional)
        n_clusters: Number of clusters for spectral methods
        
    Returns:
        Dictionary with results
    """
    adj = nx.to_numpy_array(G)
    
    # Initialize algorithm
    if algorithm_name == 'Spectral':
        detector = SpectralCommunityDetector(n_clusters=n_clusters)
    elif algorithm_name == 'NormalizedCut':
        detector = NormalizedCutDetector(n_clusters=n_clusters)
    elif algorithm_name == 'LeadingEigenvector':
        # Special case - function not class
        start_time = time.time()
        labels = leading_eigenvector_method(adj)
        runtime = time.time() - start_time
        metrics = compute_all_metrics(adj, labels, ground_truth)
        metrics['runtime'] = runtime
        metrics['algorithm'] = algorithm_name
        return metrics
    elif algorithm_name == 'GirvanNewman':
        detector = GirvanNewman(max_communities=n_clusters)
    elif algorithm_name == 'Louvain':
        detector = LouvainAlgorithm()
    elif algorithm_name == 'LabelPropagation':
        detector = LabelPropagation()
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")
    
    # Run algorithm and measure time
    start_time = time.time()
    
    if algorithm_name in ['GirvanNewman', 'Louvain', 'LabelPropagation']:
        labels = detector.fit_predict(G)
    else:
        labels = detector.fit_predict(adj)
    
    runtime = time.time() - start_time
    
    # Compute metrics
    metrics = compute_all_metrics(adj, labels, ground_truth)
    metrics['runtime'] = runtime
    metrics['algorithm'] = algorithm_name
    
    return metrics


def run_all_accuracy_experiments() -> pd.DataFrame:
    """
    Run accuracy experiments on all datasets.
    Reproduces Table 1 from the report.
    """
    print("="*70)
    print("ACCURACY EXPERIMENTS")
    print("="*70)
    
    results = []
    
    # Define datasets
    datasets = [
        ('Karate Club', load_karate_club(), 2),
        ('Dolphins', load_dolphins(), 2),
        ('PlantedPartition100', generate_planted_partition(100, 2, 0.3, 0.05, seed=42), 2),
        ('PlantedPartition500', generate_planted_partition(500, 2, 0.3, 0.05, seed=42), 2),
    ]
    
    algorithms = ['Spectral', 'NormalizedCut', 'Louvain', 'LabelPropagation']
    
    for dataset_name, (G, ground_truth), n_clusters in datasets:
        print(f"\n--- Dataset: {dataset_name} ---")
        print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
        
        for algo_name in algorithms:
            print(f"  Running {algo_name}...")
            try:
                result = run_single_experiment(algo_name, G, ground_truth, n_clusters)
                result['dataset'] = dataset_name
                results.append(result)
                print(f"    Modularity: {result['modularity']:.4f}, NMI: {result.get('nmi', 'N/A')}")
            except Exception as e:
                print(f"    Error: {e}")
    
    return pd.DataFrame(results)


def run_scalability_experiments() -> pd.DataFrame:
    """
    Run scalability experiments with increasing graph sizes.
    Reproduces Figure 2 from the report.
    """
    print("\n" + "="*70)
    print("SCALABILITY EXPERIMENTS")
    print("="*70)
    
    results = []
    algorithms = ['Spectral', 'NormalizedCut', 'Louvain']
    
    # Test on planted partition graphs of increasing size
    sizes = [100, 200, 500, 1000, 2000, 5000]
    
    for n in sizes:
        print(f"\n--- Graph Size: {n} nodes ---")
        
        # Generate graph
        G, _ = generate_planted_partition(n, 2, 0.3, 0.05, seed=42)
        
        for algo_name in algorithms:
            print(f"  Running {algo_name}...", end=' ')
            try:
                result = run_single_experiment(algo_name, G, None, 2)
                result['n_nodes'] = n
                result['n_edges'] = G.number_of_edges()
                results.append(result)
                print(f"Runtime: {result['runtime']:.3f}s")
            except Exception as e:
                print(f"Error: {e}")
    
    return pd.DataFrame(results)


def reproduce_newman_results():
    """
    Reproduce specific results from Newman (2006) paper.
    
    Newman reports modularity scores for spectral method on various networks.
    """
    print("\n" + "="*70)
    print("REPRODUCING NEWMAN (2006) RESULTS")
    print("="*70)
    
    # Load karate club
    G, gt = load_karate_club()
    adj = nx.to_numpy_array(G)
    
    # Run leading eigenvector method (Newman's original algorithm)
    print("\nLeading Eigenvector Method (Newman 2006):")
    labels = leading_eigenvector_method(adj)
    metrics = compute_all_metrics(adj, labels, gt)
    print(f"  Modularity: {metrics['modularity']:.4f}")
    print(f"  NMI: {metrics['nmi']:.4f}")
    print(f"  Communities: {len(np.unique(labels))}")
    
    # Run spectral method with 2 clusters
    print("\nSpectral Method (2 clusters):")
    detector = SpectralCommunityDetector(n_clusters=2)
    labels_sp = detector.fit_predict(adj)
    metrics_sp = compute_all_metrics(adj, labels_sp, gt)
    print(f"  Modularity: {metrics_sp['modularity']:.4f}")
    print(f"  NMI: {metrics_sp['nmi']:.4f}")
    
    # Newman reports modularity ~0.38 for karate club
    # Our target is to get close to this value
    print(f"\n  Note: Newman (2006) reports modularity ~0.38 for Karate Club")
    print(f"  Our result: {metrics_sp['modularity']:.4f}")
    
    return metrics_sp


def main():
    """
    Run all experiments and save results.
    """
    print("Community Detection Experiments")
    print("="*70)
    print("Reproducing: Newman (2006) - Spectral Community Detection")
    print("="*70)
    
    # Create output directories
    os.makedirs('results', exist_ok=True)
    os.makedirs('../figures', exist_ok=True)
    
    # Run experiments
    accuracy_results = run_all_accuracy_experiments()
    scalability_results = run_scalability_experiments()
    newman_results = reproduce_newman_results()
    
    # Save results
    accuracy_results.to_csv('results/accuracy_results.csv', index=False)
    scalability_results.to_csv('results/scalability_results.csv', index=False)
    
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    # Print accuracy table
    print("\nAccuracy Results:")
    pivot = accuracy_results.pivot_table(
        index='dataset',
        columns='algorithm',
        values=['modularity', 'nmi'],
        aggfunc='first'
    )
    print(pivot)
    
    # Generate figures
    print("\nGenerating figures...")
    try:
        create_all_figures(accuracy_results, scalability_results, 
                          output_dir='../figures')
    except Exception as e:
        print(f"Error generating figures: {e}")
        print("Continuing without figure generation...")
    
    # Save processed results
    with open('results/all_results.pkl', 'wb') as f:
        pickle.dump({
            'accuracy': accuracy_results,
            'scalability': scalability_results,
            'newman': newman_results
        }, f)
    
    print("\n" + "="*70)
    print("Experiments complete!")
    print("Results saved to: results/")
    print("Figures saved to: ../figures/")
    print("="*70)
    
    return accuracy_results, scalability_results


if __name__ == "__main__":
    main()