import json
import pandas as pd
from typing import List

def generate_cluster_profiles(
    df: pd.DataFrame,
    feature_cols: List[str],
    output_path: str
):
    """
    Analizza il dataset e genera profili interpretativi per ogni cluster.
    """
    profiles = {}
    
    for cluster_id in df['cluster'].unique():
        cluster_df = df[df['cluster'] == cluster_id]
        
        dominant = {}
        for col in feature_cols[:10]:
            if col in cluster_df.columns:
                mean_val = cluster_df[col].mean()
                if not pd.isna(mean_val):
                    dominant[col] = round(float(mean_val), 2)
        
        pattern = f"Cluster {cluster_id} profile"
        if 'local_score' in dominant:
            if dominant['local_score'] > 60:
                pattern = "High local food consumption"
            elif dominant['local_score'] < 30:
                pattern = "Low local food preference"
        
        profiles[str(cluster_id)] = {
            'size': len(cluster_df),
            'dominant_features': dominant,
            'pattern': pattern
        }
    
    with open(output_path, 'w') as f:
        json.dump(profiles, f, indent=2)
    
    print(f"✅ Cluster profiles saved to {output_path}")
    return profiles
