import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import pandas as pd
import numpy as np
import os

def plot_decision_tree(model, feature_names, class_names=None, title="Decision Tree", filename="tree_plot.png"):
    """
    Plots the decision tree and saves it to a file.
    """
    plt.figure(figsize=(20, 10))
    plot_tree(model, feature_names=feature_names, class_names=class_names, filled=True, rounded=True, fontsize=10, max_depth=3)
    plt.title(title)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename)
    plt.close()
    print(f"Tree plot saved to {filename}")

def plot_feature_importance(model, feature_names, title="Feature Importance", filename="feature_importance.png"):
    """
    Plots feature importance bar chart.
    """
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title(title)
    plt.bar(range(len(importance)), importance[indices], align="center")
    plt.xticks(range(len(importance)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename)
    plt.close()
    print(f"Feature importance plot saved to {filename}")

def plot_pruning_path(ccp_alphas, impurities, filename="pruning_path.png"):
    """
    Plots total impurity vs effective alpha for training set.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(ccp_alphas[:-1], impurities[:-1], marker='o', drawstyle="steps-post")
    plt.xlabel("effective alpha")
    plt.ylabel("total impurity of leaves")
    plt.title("Total Impurity vs effective alpha for training set")
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename)
    plt.close()
    print(f"Pruning path plot saved to {filename}")
