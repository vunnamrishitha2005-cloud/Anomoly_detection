import numpy as np
import pandas as pd

def find_transaction(df, search_id):
    """
    Finds a transaction by various ID columns.
    """
    search_id_norm = search_id.strip().lower()
    look_cols = ['Address', 'Index', 'id', 'address', 'Record']
    for col in look_cols:
        if col in df.columns:
            # Case-insensitive check for address strings, direct check for indices
            if col.lower() == 'address':
                match = df[df[col].astype(str).str.lower() == search_id_norm]
            else:
                match = df[df[col].astype(str) == search_id]
                
            if not match.empty:
                return match.iloc[0]
    return None

def predict_transaction(models, scaler, features_to_use, match_row, results_metrics):
    """
    Predicts if a transaction is fraudulent and calculates comparison data.
    """
    feature_values = match_row[features_to_use].values.reshape(1, -1)
    scaled_features = scaler.transform(feature_values)[0]
    
    predictions = {}
    for name, model in models.items():
        p_input = scaled_features.reshape(1, -1)
        pred = int(model.predict(p_input)[0])
        prob = float(model.predict_proba(p_input)[0][1])
        
        # Confidence calculation
        address_accuracy = prob if pred == 1 else (1.0 - prob)
        global_accuracy = results_metrics.get(name, {}).get("accuracy", 0)
        
        predictions[name] = {
            "prediction": "Fraudulent" if pred == 1 else "Legitimate",
            "probability": round(prob * 100, 2),
            "address_accuracy": round(address_accuracy * 100, 2),
            "model_reliability": round(global_accuracy * 100, 2)
        }
        
    return predictions, scaled_features

def get_comparison_data(df, target_col, features_to_use):
    """
    Calculates average profiles for legitimate and fraudulent transactions.
    """
    legit_df = df[df[target_col] == 0]
    fraud_df = df[df[target_col] == 1]
    
    avg_legit = legit_df[features_to_use].mean().to_dict()
    avg_fraud = fraud_df[features_to_use].mean().to_dict()
    
    return avg_legit, avg_fraud
