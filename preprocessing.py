import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def load_data(filepath):
    """
    Loads the dataset and handles target column identification.
    """
    df = pd.read_csv(filepath)
    df.columns = [c.strip() for c in df.columns]
    
    target_candidates = ['FLAG', 'Flag', 'flag', 'fraud', 'Label', 'label']
    target_col = next((c for c in target_candidates if c in df.columns), 'FLAG')
    
    if target_col not in df.columns:
        raise ValueError(f"Target column not found. Available: {list(df.columns[:5])}")
        
    return df, target_col

def clean_and_scale(X):
    """
    Cleans missing values and scales features.
    """
    X_clean = X.dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    # Preserve indices from X_clean
    X_scaled_df = pd.DataFrame(X_scaled, columns=X_clean.columns, index=X_clean.index)
    return X_scaled_df, scaler

def apply_smote(X, y):
    """
    Applies SMOTE to balance classes.
    """
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    return X_res, y_res
