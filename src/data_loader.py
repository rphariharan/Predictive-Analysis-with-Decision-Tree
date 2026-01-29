import pandas as pd
import numpy as np
import os
from sklearn.datasets import fetch_openml, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_classification_data():
    """
    Loads and preprocesses the Adult Census Income dataset for classification.
    Target: '>50K'
    """
    print("Loading Adult Census dataset...")
    # Fetch from OpenML (ID 1590 is adult census)
    data = fetch_openml(data_id=1590, as_frame=True, parser='auto')
    df = data.frame
    
    # Target column handling (usually 'class')
    target_col = 'class'
    
    # Drop rows with missing values for simplicity or impute
    df = df.dropna()
    
    # Encode categorical variables
    le = LabelEncoder()
    for col in df.select_dtypes(include=['category', 'object']).columns:
        df[col] = le.fit_transform(df[col])
        
    # Save to CSV
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/adult_census.csv', index=False)
    print("Saved adult_census.csv to data/")

    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    feature_names = X.columns.tolist()
    
    print(f"Classification Data Loaded. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test, feature_names

def load_regression_data():
    """
    Loads and preprocesses the California Housing dataset for regression.
    Target: Median House Value
    """
    print("Loading California Housing dataset...")
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    
    # Save to CSV
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/california_housing.csv', index=False)
    print("Saved california_housing.csv to data/")
    
    X = data.data
    y = data.target
    
    # Standardize features (often good practice, though trees are robust)
    # Keeping raw for interpretability usually fine, but let's just return raw for now.
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    feature_names = data.feature_names
    
    print(f"Regression Data Loaded. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test, feature_names

if __name__ == "__main__":
    # Test loading
    load_classification_data()
    load_regression_data()
