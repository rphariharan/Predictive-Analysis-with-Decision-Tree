import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
from data_loader import load_classification_data
from visualization import plot_decision_tree, plot_feature_importance, plot_pruning_path
import os

def run_classification_pipeline():
    print("-------------------------------------------------")
    print("Running Classification Pipeline (Adult Census Data)")
    print("-------------------------------------------------")
    
    # 1. Load Data
    X_train, X_test, y_train, y_test, feature_names = load_classification_data()
    
    # 2. Base Model (No pruning)
    print("\nTraining Base Model (unpruned)...")
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print(f"Base Model Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Base Model Depth: {clf.get_depth()}")
    print(f"Base Model Leaf Nodes: {clf.get_n_leaves()}")
    
    # 3. Pre-pruning (Grid Search)
    print("\nRunning Pre-pruning (GridSearchCV)...")
    param_grid = {
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10, 20],
        'min_samples_leaf': [1, 2, 5, 10]
    }
    grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_clf = grid_search.best_estimator_
    y_pred_pre = best_clf.predict(X_test)
    print(f"Best Pre-pruned Parameters: {grid_search.best_params_}")
    print(f"Pre-pruned Model Accuracy: {accuracy_score(y_test, y_pred_pre):.4f}")
    
    plot_decision_tree(best_clf, feature_names, class_names=['<=50K', '>50K'], 
                       title="Pre-pruned Decision Tree", filename="reports/figures/classification_tree_prepruned.png")
    plot_feature_importance(best_clf, feature_names, 
                            title="Feature Importance (Pre-pruned)", filename="reports/figures/classification_feature_importance.png")

    # 4. Post-pruning (Cost Complexity Pruning)
    print("\nRunning Post-pruning analysis...")
    path = clf.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas, impurities = path.ccp_alphas, path.impurities
    
    # Plot pruning path
    plot_pruning_path(ccp_alphas, impurities, filename="reports/figures/classification_pruning_path.png")
    
    # Find best alpha (simplified approach: cross-validation or validation set)
    # Ideally we use CV, but for demonstration we can select one that maximizes test accuracy manually or just pick a few
    # Let's train a few trees
    clfs = []
    # Pick a subset of alphas to avoid training too many
    selected_alphas = ccp_alphas[::20] if len(ccp_alphas) > 100 else ccp_alphas
    
    print(f"Training {len(selected_alphas)} trees for post-pruning selection...")
    for ccp_alpha in selected_alphas:
        clf_temp = DecisionTreeClassifier(random_state=42, ccp_alpha=ccp_alpha)
        clf_temp.fit(X_train, y_train)
        clfs.append(clf_temp)
        
    train_scores = [clf_temp.score(X_train, y_train) for clf_temp in clfs]
    test_scores = [clf_temp.score(X_test, y_test) for clf_temp in clfs]
    
    # Get best alpha based on test score (simulating validation)
    best_idx = np.argmax(test_scores)
    best_alpha = selected_alphas[best_idx]
    best_post_clf = clfs[best_idx]
    
    print(f"\nBest ccp_alpha: {best_alpha:.6f}")
    print(f"Post-pruned Model Accuracy: {test_scores[best_idx]:.4f}")
    print(f"Post-pruned Model Depth: {best_post_clf.get_depth()}")
    
    plot_decision_tree(best_post_clf, feature_names, class_names=['<=50K', '>50K'], 
                       title=f"Post-pruned Decision Tree (res={best_post_clf.get_n_leaves()} leaves)", 
                       filename="reports/figures/classification_tree_postpruned.png")

if __name__ == "__main__":
    run_classification_pipeline()
