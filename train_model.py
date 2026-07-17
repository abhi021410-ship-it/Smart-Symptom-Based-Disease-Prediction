# train_model.py (Corrected – auto‑detects target column)
# ========================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib
import os

def load_dataset(filepath="dataset.csv"):
    df = pd.read_csv(filepath)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Try to find the target column (disease name)
    target_col = None
    # Common names for disease column
    possible_targets = ['prognosis', 'disease', 'Disease', 'label', 'target', 'condition']
    for col in possible_targets:
        if col in df.columns:
            target_col = col
            break
    
    # If not found, assume the column with string/object dtype and small number of unique values is target
    if target_col is None:
        for col in df.columns:
            if df[col].dtype == 'object' or df[col].dtype.name == 'string':
                unique_vals = df[col].nunique()
                # Disease columns typically have tens of unique values (e.g., 41)
                if 2 < unique_vals < 100:
                    target_col = col
                    break
    
    if target_col is None:
        raise ValueError("Could not automatically detect disease column. Please ensure your dataset has a column named 'prognosis' or 'disease'.")
    
    # All other columns are symptoms (must be numeric)
    symptom_cols = [c for c in df.columns if c != target_col]
    print(f"Target column: '{target_col}'")
    print(f"Symptom columns: {len(symptom_cols)}")
    
    # Convert symptom columns to numeric (coerce errors -> NaN then fill 0)
    X_df = df[symptom_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    X = X_df.values
    y = df[target_col].values
    
    # Validate that all symptom values are 0 or 1 (warn if not)
    unique_vals = np.unique(X)
    if not np.all(np.isin(unique_vals, [0, 1])):
        print(f"Warning: Symptom values contain {unique_vals}. Clipping to 0/1.")
        X = np.where(X > 0, 1, 0)
    
    return X, y, symptom_cols

def encode_labels(y):
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    print(f"Unique diseases: {len(encoder.classes_)}")
    # Show first few disease names
    print("Disease examples:", encoder.classes_[:5])
    return y_encoded, encoder

def train_and_evaluate(X, y_encoded):
    if X.shape[0] < 2:
        raise ValueError("Not enough samples to train. Need at least 2 rows.")
    
    # If only one class, stratification would fail, so handle that
    unique_classes = np.unique(y_encoded)
    stratify = y_encoded if len(unique_classes) > 1 else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=stratify
    )
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    acc_dt = accuracy_score(y_test, dt.predict(X_test))
    print(f"Decision Tree Accuracy: {acc_dt:.4f}")
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    acc_rf = accuracy_score(y_test, rf.predict(X_test))
    print(f"Random Forest Accuracy: {acc_rf:.4f}")
    
    if acc_rf >= acc_dt:
        best_model = rf
        best_acc = acc_rf
        print(f"Best model: Random Forest ({best_acc:.4f})")
    else:
        best_model = dt
        best_acc = acc_dt
        print(f"Best model: Decision Tree ({best_acc:.4f})")
    
    return best_model, best_acc

def save_artifacts(model, symptom_names, encoder, model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, "best_model.joblib"))
    joblib.dump(symptom_names, os.path.join(model_dir, "symptom_columns.joblib"))
    joblib.dump(encoder, os.path.join(model_dir, "disease_encoder.joblib"))
    print(f"Artifacts saved in '{model_dir}/'")

if __name__ == "__main__":
    print("===== Universal Disease Prediction Trainer (Corrected) =====")
    X, y, symptom_list = load_dataset("dataset.csv")
    print(f"Feature matrix shape: {X.shape}, dtype: {X.dtype}")
    y_encoded, encoder = encode_labels(y)
    best_model, best_acc = train_and_evaluate(X, y_encoded)
    save_artifacts(best_model, symptom_list, encoder)
    print("\n✅ Training complete. Run 'python app.py'")