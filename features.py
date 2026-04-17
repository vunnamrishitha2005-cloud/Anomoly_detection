import numpy as np
import pandas as pd

def select_features(df):
    """
    Selects numerical features from the dataframe for training.
    """
    # Exclude non-numeric and target columns
    target_candidates = ['FLAG', 'Flag', 'flag', 'fraud', 'Label', 'label']
    target_col = next((c for c in target_candidates if c in df.columns), None)
    
    # Drop irrelevant columns
    cols_to_drop = ['Unnamed: 0', 'Index', 'Address', 'address']
    if target_col:
        cols_to_drop.append(target_col)
    
    df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    # Select only numeric columns
    features_df = df_clean.select_dtypes(include=[np.number])
    
    if features_df.empty:
        raise ValueError("No numeric features found in the dataset.")
        
    return features_df, features_df.columns
