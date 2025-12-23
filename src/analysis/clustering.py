"""
Clustering Analysis Module
==========================
Functions for K-Means clustering, PCA dimensionality reduction,
and country profiling based on economic indicators.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional, Tuple, List
from dataclasses import dataclass

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# Import configuration
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import CLUSTERING_CONFIG, PCA_CONFIG, INDICATOR_NAMES

logger = logging.getLogger(__name__)


@dataclass
class ClusteringResult:
    """Container for clustering results."""
    labels: np.ndarray
    cluster_centers: np.ndarray
    n_clusters: int
    inertia: float
    silhouette: float
    clustered_data: pd.DataFrame


@dataclass 
class PCAResult:
    """Container for PCA results."""
    transformed_data: pd.DataFrame
    explained_variance: np.ndarray
    components: np.ndarray
    total_variance_explained: float


def standardize_features(df: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
    """
    Standardize features for clustering.
    
    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix (countries x indicators)
    
    Returns
    -------
    Tuple[np.ndarray, StandardScaler]
        (scaled_data, fitted_scaler)
    """
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df)
    return scaled_data, scaler


def find_optimal_clusters(
    data: np.ndarray,
    max_clusters: int = 10,
    method: str = 'silhouette'
) -> int:
    """
    Find optimal number of clusters using elbow method or silhouette score.
    
    Parameters
    ----------
    data : np.ndarray
        Scaled feature matrix
    max_clusters : int
        Maximum number of clusters to try
    method : str
        'silhouette' or 'elbow'
    
    Returns
    -------
    int
        Optimal number of clusters
    """
    if len(data) < 3:
        return 2
    
    max_clusters = min(max_clusters, len(data) - 1)
    
    if method == 'silhouette':
        scores = []
        cluster_range = range(2, max_clusters + 1)
        
        for k in cluster_range:
            kmeans = KMeans(
                n_clusters=k, 
                random_state=CLUSTERING_CONFIG['random_state'],
                n_init=CLUSTERING_CONFIG['n_init']
            )
            labels = kmeans.fit_predict(data)
            score = silhouette_score(data, labels)
            scores.append(score)
        
        optimal_k = cluster_range[np.argmax(scores)]
        logger.info(f"Optimal clusters by silhouette: {optimal_k}")
        return optimal_k
    
    else:  # elbow method
        inertias = []
        cluster_range = range(2, max_clusters + 1)
        
        for k in cluster_range:
            kmeans = KMeans(
                n_clusters=k,
                random_state=CLUSTERING_CONFIG['random_state'],
                n_init=CLUSTERING_CONFIG['n_init']
            )
            kmeans.fit(data)
            inertias.append(kmeans.inertia_)
        
        # Find elbow using rate of change
        diffs = np.diff(inertias)
        diffs2 = np.diff(diffs)
        optimal_k = cluster_range[np.argmax(diffs2) + 2]
        
        logger.info(f"Optimal clusters by elbow: {optimal_k}")
        return optimal_k


def cluster_countries(
    profile_matrix: pd.DataFrame,
    n_clusters: Optional[int] = None,
    auto_select: bool = False
) -> Optional[ClusteringResult]:
    """
    Cluster countries based on economic indicators using K-Means.
    
    Parameters
    ----------
    profile_matrix : pd.DataFrame
        Matrix with countries as rows, indicators as columns
    n_clusters : int, optional
        Number of clusters. Uses config default if not specified.
    auto_select : bool
        If True, automatically determine optimal number of clusters
    
    Returns
    -------
    ClusteringResult or None
        Clustering results
    """
    if profile_matrix.empty:
        logger.warning("Empty profile matrix")
        return None
    
    # Clean the data
    clean_data = profile_matrix.copy()
    
    # Drop columns with all NaN
    clean_data = clean_data.dropna(axis=1, how='all')
    
    # Fill remaining NaN with column means
    clean_data = clean_data.fillna(clean_data.mean())
    
    # Remove rows with remaining NaN
    clean_data = clean_data.dropna()
    
    if clean_data.shape[0] < 3 or clean_data.shape[1] < 2:
        logger.warning("Insufficient data for clustering")
        return None
    
    # Standardize
    scaled_data, scaler = standardize_features(clean_data)
    
    # Determine number of clusters
    if auto_select:
        n_clusters = find_optimal_clusters(scaled_data)
    elif n_clusters is None:
        n_clusters = CLUSTERING_CONFIG['n_clusters']
    
    # Ensure we don't have more clusters than samples
    n_clusters = min(n_clusters, len(clean_data) - 1)
    
    logger.info(f"Clustering {len(clean_data)} countries into {n_clusters} clusters")
    
    # Perform K-Means
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=CLUSTERING_CONFIG['random_state'],
        n_init=CLUSTERING_CONFIG['n_init'],
        max_iter=CLUSTERING_CONFIG['max_iter']
    )
    
    labels = kmeans.fit_predict(scaled_data)
    
    # Calculate silhouette score
    sil_score = silhouette_score(scaled_data, labels) if n_clusters > 1 else 0
    
    # Create result dataframe
    clustered_data = clean_data.copy()
    clustered_data['Cluster'] = labels
    
    # Get cluster centers in original scale
    centers_scaled = kmeans.cluster_centers_
    centers_original = scaler.inverse_transform(centers_scaled)
    
    # Log cluster sizes
    cluster_sizes = pd.Series(labels).value_counts().sort_index()
    logger.info(f"Cluster sizes: {cluster_sizes.to_dict()}")
    
    return ClusteringResult(
        labels=labels,
        cluster_centers=centers_original,
        n_clusters=n_clusters,
        inertia=kmeans.inertia_,
        silhouette=sil_score,
        clustered_data=clustered_data
    )


def perform_pca(
    clustered_data: pd.DataFrame,
    n_components: Optional[int] = None
) -> Optional[PCAResult]:
    """
    Perform PCA for visualization of clustering results.
    
    Parameters
    ----------
    clustered_data : pd.DataFrame
        Clustered data with 'Cluster' column
    n_components : int, optional
        Number of principal components
    
    Returns
    -------
    PCAResult or None
        PCA results
    """
    if clustered_data.empty:
        logger.warning("Empty data for PCA")
        return None
    
    if n_components is None:
        n_components = PCA_CONFIG['n_components']
    
    # Separate features and cluster labels
    if 'Cluster' in clustered_data.columns:
        cluster_labels = clustered_data['Cluster']
        features = clustered_data.drop('Cluster', axis=1)
    else:
        cluster_labels = None
        features = clustered_data
    
    # Handle missing values
    features = features.fillna(0)
    
    if features.shape[1] < n_components:
        n_components = features.shape[1]
    
    # Standardize
    scaled_data, _ = standardize_features(features)
    
    # Perform PCA
    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(scaled_data)
    
    # Create result dataframe
    columns = [f'PC{i+1}' for i in range(n_components)]
    pca_df = pd.DataFrame(
        transformed,
        index=features.index,
        columns=columns
    )
    
    if cluster_labels is not None:
        pca_df['Cluster'] = cluster_labels.values
    
    total_variance = sum(pca.explained_variance_ratio_) * 100
    
    logger.info(f"PCA: {n_components} components explain {total_variance:.2f}% variance")
    
    return PCAResult(
        transformed_data=pca_df,
        explained_variance=pca.explained_variance_ratio_,
        components=pca.components_,
        total_variance_explained=total_variance
    )


def get_cluster_profiles(
    clustering_result: ClusteringResult,
    indicator_columns: List[str]
) -> pd.DataFrame:
    """
    Get average indicator values for each cluster.
    
    Parameters
    ----------
    clustering_result : ClusteringResult
        Clustering results
    indicator_columns : List[str]
        Indicator column names
    
    Returns
    -------
    pd.DataFrame
        Cluster profiles with average values
    """
    data = clustering_result.clustered_data
    
    # Filter to existing columns
    valid_cols = [c for c in indicator_columns if c in data.columns]
    
    if not valid_cols:
        logger.warning("No valid indicator columns found")
        return pd.DataFrame()
    
    # Calculate cluster averages
    profiles = data.groupby('Cluster')[valid_cols].mean()
    
    # Rename columns to friendly names
    profiles.columns = [INDICATOR_NAMES.get(c, c) for c in profiles.columns]
    
    return profiles


def get_countries_in_cluster(
    clustering_result: ClusteringResult,
    cluster_id: int
) -> List[str]:
    """
    Get list of countries in a specific cluster.
    
    Parameters
    ----------
    clustering_result : ClusteringResult
        Clustering results
    cluster_id : int
        Cluster identifier
    
    Returns
    -------
    List[str]
        Country names in the cluster
    """
    data = clustering_result.clustered_data
    countries = data[data['Cluster'] == cluster_id].index.tolist()
    return countries


def describe_clusters(clustering_result: ClusteringResult) -> dict:
    """
    Generate descriptive summary of each cluster.
    
    Parameters
    ----------
    clustering_result : ClusteringResult
        Clustering results
    
    Returns
    -------
    dict
        Cluster descriptions with size and member countries
    """
    data = clustering_result.clustered_data
    descriptions = {}
    
    for cluster_id in range(clustering_result.n_clusters):
        countries = get_countries_in_cluster(clustering_result, cluster_id)
        descriptions[cluster_id] = {
            'size': len(countries),
            'countries': countries
        }
    
    return descriptions


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Clustering analysis module loaded successfully")
