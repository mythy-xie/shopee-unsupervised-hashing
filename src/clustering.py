import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from tqdm import tqdm
from typing import Dict, Tuple


def run_clustering_experiments(
        feature_sets: Dict[str, np.ndarray],
        df: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Runs clustering algorithms on extracted features and evaluates them."""

    print("\nStarting Clustering Algorithm Showdown...")
    n_clusters: int = df['label_group'].nunique()
    print(f"Targeting {n_clusters} clusters based on ground truth labels...")

    clustering_results: Dict[str, np.ndarray] = {}
    eval_metrics: list[dict] = []

    for name, X in feature_sets.items():
        print(f"Running clustering on {name} features...")
        X_scaled = StandardScaler().fit_transform(X)

        kmeans = KMeans(n_clusters=n_clusters, init='k-means++', n_init=3, random_state=42)
        clustering_results[f"{name}_KMeans"] = kmeans.fit_predict(X_scaled)

        if name != "Shape":
            agglo = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
            clustering_results[f"{name}_Agglo"] = agglo.fit_predict(X_scaled)

    print("Evaluating clustering quality...")
    for method_name, labels in tqdm(clustering_results.items(), desc="Evaluating"):
        feature_type: str = method_name.rsplit('_', 1)[0]
        algo_name: str = method_name.rsplit('_', 1)[1]
        X_to_eval: np.ndarray = feature_sets[feature_type]

        s_score: float = silhouette_score(X_to_eval, labels, sample_size=2000, random_state=42)
        ari_score: float = adjusted_rand_score(df['label_group'], labels)

        eval_metrics.append({
            "Experiment": method_name,
            "Feature": feature_type,
            "Algorithm": algo_name,
            "Silhouette": s_score,
            "ARI (vs Ground Truth)": ari_score
        })

    results_df: pd.DataFrame = pd.DataFrame(eval_metrics)
    results_df = results_df.sort_values(by="ARI (vs Ground Truth)", ascending=False)

    print("\n--- Final Algorithm Showdown Table ---")
    print(results_df.to_string(index=False))

    return results_df, clustering_results