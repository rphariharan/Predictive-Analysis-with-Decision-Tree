import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
from data_loader import load_regression_data
from visualization import plot_decision_tree, plot_feature_importance, plot_pruning_path
import os

def run_regression_pipeline():
    print("-------------------------------------------------")
    print("Running Regression Pipeline (California Housing)")
    print("-------------------------------------------------")
    
    # 1. Load Data
    X_train, X_test, y_train, y_test, feature_names = load_regression_data()
    
    # 2. Base Model (No pruning)
    print("\nTraining Base Regressor (unpruned)...")
    reg = DecisionTreeRegressor(random_state=42)
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)
    print(f"Base Model MSE: {mean_squared_error(y_test, y_pred):.4f}")
    print(f"Base Model R2: {r2_score(y_test, y_pred):.4f}")
    print(f"Base Model Depth: {reg.get_depth()}")
    print(f"Base Model Leaf Nodes: {reg.get_n_leaves()}")
    
    # 3. Pre-pruning (Grid Search)
    print("\nRunning Pre-pruning (GridSearchCV)...")
    param_grid = {
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 10, 20, 40],
        'min_samples_leaf': [1, 5, 10, 20]
    }
    grid_search = GridSearchCV(DecisionTreeRegressor(random_state=42), param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_reg = grid_search.best_estimator_
    y_pred_pre = best_reg.predict(X_test)
    print(f"Best Pre-pruned Parameters: {grid_search.best_params_}")
    print(f"Pre-pruned Model MSE: {mean_squared_error(y_test, y_pred_pre):.4f}")
    print(f"Pre-pruned Model R2: {r2_score(y_test, y_pred_pre):.4f}")
    
    plot_decision_tree(best_reg, feature_names, 
                       title="Pre-pruned Decision Tree Regressor", filename="reports/figures/regression_tree_prepruned.png")
    plot_feature_importance(best_reg, feature_names, 
                            title="Feature Importance (Regression)", filename="reports/figures/regression_feature_importance.png")

    # 4. Post-pruning (Cost Complexity Pruning)
    print("\nRunning Post-pruning analysis...")
    path = reg.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas, impurities = path.ccp_alphas, path.impurities
    
    # Plot pruning path
    plot_pruning_path(ccp_alphas, impurities, filename="reports/figures/regression_pruning_path.png")
    
    # Select alpha
    regs = []
    # Regression trees can be deep, let's sample alphas carefully
    selected_alphas = ccp_alphas[::20] if len(ccp_alphas) > 100 else ccp_alphas
    
    print(f"Training {len(selected_alphas)} trees for post-pruning selection...")
    for ccp_alpha in selected_alphas:
        reg_temp = DecisionTreeRegressor(random_state=42, ccp_alpha=ccp_alpha)
        reg_temp.fit(X_train, y_train)
        regs.append(reg_temp)
        
    test_scores = [r2_score(y_test, r.predict(X_test)) for r in regs]
    
    best_idx = np.argmax(test_scores)
    best_alpha = selected_alphas[best_idx]
    best_post_reg = regs[best_idx]
    
    print(f"\nBest ccp_alpha: {best_alpha:.6f}")
    print(f"Post-pruned Model R2: {test_scores[best_idx]:.4f}")
    print(f"Post-pruned Model Depth: {best_post_reg.get_depth()}")
    
    plot_decision_tree(best_post_reg, feature_names, 
                       title=f"Post-pruned Decision Tree (res={best_post_reg.get_n_leaves()} leaves)", 
                       filename="reports/figures/regression_tree_postpruned.png")

if __name__ == "__main__":
    run_regression_pipeline()
