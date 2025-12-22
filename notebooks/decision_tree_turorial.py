"""
COMPLETE DECISION TREE TUTORIAL - FROM BASICS TO ADVANCED
Dataset: Iris Classification
Author: [Your Name]
GitHub: [Your Repository Link]
"""

# ============================================================================
# PART 1: IMPORTS AND SETUP
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, roc_curve, auc)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("DECISION TREE COMPREHENSIVE TUTORIAL")
print("="*80)

# ============================================================================
# PART 2: LOAD AND EXPLORE DATA
# ============================================================================

print("\n" + "="*80)
print("PART 1: DATA LOADING AND EXPLORATION")
print("="*80)

# Load Iris dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name='species')
target_names = iris.target_names

print(f"\nDataset Shape: {X.shape}")
print(f"Features: {list(X.columns)}")
print(f"Target Classes: {list(target_names)}")
print(f"\nClass Distribution:\n{y.value_counts()}")

# Display first few rows
df = X.copy()
df['species'] = y
print(f"\nFirst 5 rows:\n{df.head()}")

# Statistical summary
print(f"\nStatistical Summary:\n{X.describe()}")

# ============================================================================
# PART 3: UNDERSTANDING ENTROPY AND INFORMATION GAIN
# ============================================================================

print("\n" + "="*80)
print("PART 2: ENTROPY AND INFORMATION GAIN CONCEPTS")
print("="*80)

def calculate_entropy(y):
    """Calculate entropy of a target variable"""
    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
    return entropy

def calculate_gini(y):
    """Calculate Gini impurity"""
    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    gini = 1 - np.sum(probabilities ** 2)
    return gini

def information_gain(X_feature, y, threshold):
    """Calculate information gain for a split"""
    parent_entropy = calculate_entropy(y)
    
    # Split data
    left_mask = X_feature <= threshold
    right_mask = X_feature > threshold
    
    if sum(left_mask) == 0 or sum(right_mask) == 0:
        return 0
    
    # Calculate weighted entropy of children
    n = len(y)
    n_left, n_right = sum(left_mask), sum(right_mask)
    e_left = calculate_entropy(y[left_mask])
    e_right = calculate_entropy(y[right_mask])
    
    child_entropy = (n_left/n) * e_left + (n_right/n) * e_right
    
    # Information gain
    ig = parent_entropy - child_entropy
    return ig

# Calculate metrics for original dataset
original_entropy = calculate_entropy(y)
original_gini = calculate_gini(y)

print(f"\n📊 IMPURITY MEASURES FOR ORIGINAL DATASET:")
print(f"   Entropy: {original_entropy:.4f}")
print(f"   Gini Impurity: {original_gini:.4f}")

# Example: Information gain for petal length feature
feature_idx = 2  # petal length
feature_values = X.iloc[:, feature_idx].values
best_threshold = np.median(feature_values)
ig = information_gain(feature_values, y.values, best_threshold)

print(f"\n📈 INFORMATION GAIN EXAMPLE:")
print(f"   Feature: {X.columns[feature_idx]}")
print(f"   Threshold: {best_threshold:.2f}")
print(f"   Information Gain: {ig:.4f}")

# ============================================================================
# PART 4: GINI VS ENTROPY COMPARISON
# ============================================================================

print("\n" + "="*80)
print("PART 3: GINI VS ENTROPY COMPARISON")
print("="*80)

# Create visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gini vs Entropy curves
p = np.linspace(0.01, 0.99, 100)
entropy_values = -p * np.log2(p) - (1-p) * np.log2(1-p)
gini_values = 2 * p * (1-p)

axes[0].plot(p, entropy_values, label='Entropy', linewidth=2)
axes[0].plot(p, gini_values, label='Gini', linewidth=2)
axes[0].set_xlabel('Probability of Class 1', fontsize=12)
axes[0].set_ylabel('Impurity', fontsize=12)
axes[0].set_title('Entropy vs Gini Impurity', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Feature importance visualization (will be filled later)
axes[1].text(0.5, 0.5, 'Feature importance will be\nshown after training', 
             ha='center', va='center', fontsize=12)
axes[1].set_title('Feature Importance Comparison', fontsize=14, fontweight='bold')
axes[1].axis('off')

plt.tight_layout()
plt.savefig('01_gini_vs_entropy.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: 01_gini_vs_entropy.png")
plt.close()

# ============================================================================
# PART 5: TRAIN-TEST SPLIT
# ============================================================================

print("\n" + "="*80)
print("PART 4: TRAIN-TEST SPLIT")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")
print(f"\nTraining set class distribution:\n{y_train.value_counts()}")
print(f"\nTesting set class distribution:\n{y_test.value_counts()}")

# ============================================================================
# PART 6: DECISION TREE WITH DIFFERENT CRITERIA
# ============================================================================

print("\n" + "="*80)
print("PART 5: TRAINING DECISION TREES (GINI vs ENTROPY)")
print("="*80)

# Train with Gini
dt_gini = DecisionTreeClassifier(criterion='gini', random_state=42)
dt_gini.fit(X_train, y_train)
y_pred_gini = dt_gini.predict(X_test)
acc_gini = accuracy_score(y_test, y_pred_gini)

# Train with Entropy
dt_entropy = DecisionTreeClassifier(criterion='entropy', random_state=42)
dt_entropy.fit(X_train, y_train)
y_pred_entropy = dt_entropy.predict(X_test)
acc_entropy = accuracy_score(y_test, y_pred_entropy)

print(f"\n🌳 GINI CRITERION:")
print(f"   Accuracy: {acc_gini:.4f}")
print(f"   Tree Depth: {dt_gini.get_depth()}")
print(f"   Number of Leaves: {dt_gini.get_n_leaves()}")

print(f"\n🌳 ENTROPY CRITERION:")
print(f"   Accuracy: {acc_entropy:.4f}")
print(f"   Tree Depth: {dt_entropy.get_depth()}")
print(f"   Number of Leaves: {dt_entropy.get_n_leaves()}")

# ============================================================================
# PART 7: UNDERSTANDING OVERFITTING
# ============================================================================

print("\n" + "="*80)
print("PART 6: UNDERSTANDING OVERFITTING")
print("="*80)

# Train trees with different max_depths
depths = range(1, 15)
train_scores = []
test_scores = []

for depth in depths:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_train, y_train)
    
    train_score = dt.score(X_train, y_train)
    test_score = dt.score(X_test, y_test)
    
    train_scores.append(train_score)
    test_scores.append(test_score)

# Plot overfitting
plt.figure(figsize=(10, 6))
plt.plot(depths, train_scores, marker='o', label='Training Score', linewidth=2)
plt.plot(depths, test_scores, marker='s', label='Testing Score', linewidth=2)
plt.xlabel('Tree Depth', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Overfitting Analysis: Training vs Testing Accuracy', 
          fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('02_overfitting_analysis.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: 02_overfitting_analysis.png")
plt.close()

optimal_depth = depths[np.argmax(test_scores)]
print(f"\n🎯 OPTIMAL TREE DEPTH: {optimal_depth}")
print(f"   Best Test Accuracy: {max(test_scores):.4f}")

# ============================================================================
# PART 8: PRUNING - PRE-PRUNING AND POST-PRUNING
# ============================================================================

print("\n" + "="*80)
print("PART 7: TREE PRUNING TECHNIQUES")
print("="*80)

# Pre-pruning (constraint-based)
print("\n🔧 PRE-PRUNING (Constraint-based):")
dt_prepruned = DecisionTreeClassifier(
    max_depth=3,
    min_samples_split=5,
    min_samples_leaf=2,
    max_leaf_nodes=10,
    random_state=42
)
dt_prepruned.fit(X_train, y_train)
acc_prepruned = dt_prepruned.score(X_test, y_test)

print(f"   Max Depth: 3")
print(f"   Min Samples Split: 5")
print(f"   Min Samples Leaf: 2")
print(f"   Max Leaf Nodes: 10")
print(f"   Accuracy: {acc_prepruned:.4f}")
print(f"   Actual Depth: {dt_prepruned.get_depth()}")
print(f"   Actual Leaves: {dt_prepruned.get_n_leaves()}")

# Post-pruning using cost complexity pruning
print("\n🔧 POST-PRUNING (Cost Complexity Pruning):")

# Get alpha values
path = dt_gini.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas[:-1]  # Remove the last alpha (trivial tree)

# Train trees with different alphas
train_scores_ccp = []
test_scores_ccp = []

for alpha in ccp_alphas:
    dt = DecisionTreeClassifier(random_state=42, ccp_alpha=alpha)
    dt.fit(X_train, y_train)
    train_scores_ccp.append(dt.score(X_train, y_train))
    test_scores_ccp.append(dt.score(X_test, y_test))

# Find optimal alpha
optimal_alpha = ccp_alphas[np.argmax(test_scores_ccp)]
dt_postpruned = DecisionTreeClassifier(random_state=42, ccp_alpha=optimal_alpha)
dt_postpruned.fit(X_train, y_train)
acc_postpruned = dt_postpruned.score(X_test, y_test)

print(f"   Optimal Alpha: {optimal_alpha:.6f}")
print(f"   Accuracy: {acc_postpruned:.4f}")
print(f"   Tree Depth: {dt_postpruned.get_depth()}")
print(f"   Number of Leaves: {dt_postpruned.get_n_leaves()}")

# Plot cost complexity pruning
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(ccp_alphas, train_scores_ccp, marker='o', label='Train', linewidth=2)
ax1.plot(ccp_alphas, test_scores_ccp, marker='s', label='Test', linewidth=2)
ax1.set_xlabel('Alpha (Complexity Parameter)', fontsize=12)
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.set_title('Cost Complexity Pruning', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# Tree size vs alpha
tree_sizes = [DecisionTreeClassifier(random_state=42, ccp_alpha=alpha)
              .fit(X_train, y_train).get_n_leaves() for alpha in ccp_alphas]
ax2.plot(ccp_alphas, tree_sizes, marker='o', color='green', linewidth=2)
ax2.set_xlabel('Alpha (Complexity Parameter)', fontsize=12)
ax2.set_ylabel('Number of Leaves', fontsize=12)
ax2.set_title('Tree Size vs Alpha', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('03_pruning_analysis.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: 03_pruning_analysis.png")
plt.close()

# ============================================================================
# PART 9: FEATURE IMPORTANCE AND SELECTION
# ============================================================================

print("\n" + "="*80)
print("PART 8: FEATURE IMPORTANCE AND SELECTION")
print("="*80)

# Get feature importance
feature_importance = dt_gini.feature_importances_
feature_names = X.columns

# Create DataFrame
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importance
}).sort_values('Importance', ascending=False)

print("\n📊 FEATURE IMPORTANCE:")
for idx, row in importance_df.iterrows():
    print(f"   {row['Feature']:30s}: {row['Importance']:.4f}")

# Visualize feature importance
plt.figure(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importance_df)))
bars = plt.barh(importance_df['Feature'], importance_df['Importance'], color=colors)
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.title('Feature Importance in Decision Tree', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('04_feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: 04_feature_importance.png")
plt.close()

# ============================================================================
# PART 10: HYPERPARAMETER TUNING WITH GRID SEARCH
# ============================================================================

print("\n" + "="*80)
print("PART 9: HYPERPARAMETER TUNING")
print("="*80)

param_grid = {
    'max_depth': [2, 3, 4, 5, 6],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'criterion': ['gini', 'entropy']
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

print("\n🔍 Running Grid Search (this may take a moment)...")
grid_search.fit(X_train, y_train)

print(f"\n🏆 BEST PARAMETERS:")
for param, value in grid_search.best_params_.items():
    print(f"   {param:20s}: {value}")

print(f"\n📈 BEST CROSS-VALIDATION SCORE: {grid_search.best_score_:.4f}")

# Use best model
best_dt = grid_search.best_estimator_
y_pred_best = best_dt.predict(X_test)
acc_best = accuracy_score(y_test, y_pred_best)

print(f"📈 TEST SET ACCURACY: {acc_best:.4f}")

# ============================================================================
# PART 11: TREE VISUALIZATION
# ============================================================================

print("\n" + "="*80)
print("PART 10: TREE VISUALIZATION")
print("="*80)

# Plot the optimized tree
plt.figure(figsize=(20, 10))
plot_tree(
    best_dt,
    feature_names=feature_names,
    class_names=target_names,
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title('Optimized Decision Tree (After Hyperparameter Tuning)', 
          fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('05_decision_tree_plot.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: 05_decision_tree_plot.png")
plt.close()

# Export tree rules as text
tree_rules = export_text(best_dt, feature_names=list(feature_names))
print("\n🌳 DECISION TREE RULES:")
print(tree_rules)

# Save rules to file
with open('decision_tree_rules.txt', 'w') as f:
    f.write(tree_rules)
print("\n✅ Saved: decision_tree_rules.txt")

# ============================================================================
# PART 12: MODEL EVALUATION
# ============================================================================

print("\n" + "="*80)
print("PART 11: COMPREHENSIVE MODEL EVALUATION")
print("="*80)

# Classification report
print("\n📋 CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred_best, target_names=target_names))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=target_names, yticklabels=target_names,
            cbar_kws={'label': 'Count'})
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('06_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: 06_confusion_matrix.png")
plt.close()

# Cross-validation scores
cv_scores = cross_val_score(best_dt, X, y, cv=10, scoring='accuracy')
print(f"\n📊 10-FOLD CROSS-VALIDATION:")
print(f"   Scores: {cv_scores}")
print(f"   Mean: {cv_scores.mean():.4f}")
print(f"   Std: {cv_scores.std():.4f}")

# ============================================================================
# PART 13: COMPARING ALL MODELS
# ============================================================================

print("\n" + "="*80)
print("PART 12: MODEL COMPARISON SUMMARY")
print("="*80)

models_comparison = pd.DataFrame({
    'Model': ['Unpruned (Gini)', 'Unpruned (Entropy)', 
              'Pre-Pruned', 'Post-Pruned', 'Optimized'],
    'Accuracy': [acc_gini, acc_entropy, acc_prepruned, acc_postpruned, acc_best],
    'Depth': [dt_gini.get_depth(), dt_entropy.get_depth(), 
              dt_prepruned.get_depth(), dt_postpruned.get_depth(), 
              best_dt.get_depth()],
    'Leaves': [dt_gini.get_n_leaves(), dt_entropy.get_n_leaves(),
               dt_prepruned.get_n_leaves(), dt_postpruned.get_n_leaves(),
               best_dt.get_n_leaves()]
})

print("\n" + models_comparison.to_string(index=False))

# Visualize comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

models_comparison.plot(x='Model', y='Accuracy', kind='bar', ax=axes[0], 
                       legend=False, color='skyblue')
axes[0].set_ylabel('Accuracy', fontsize=12)
axes[0].set_title('Model Accuracy Comparison', fontsize=13, fontweight='bold')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha='right')
axes[0].grid(axis='y', alpha=0.3)

models_comparison.plot(x='Model', y='Depth', kind='bar', ax=axes[1], 
                       legend=False, color='lightcoral')
axes[1].set_ylabel('Tree Depth', fontsize=12)
axes[1].set_title('Tree Depth Comparison', fontsize=13, fontweight='bold')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
axes[1].grid(axis='y', alpha=0.3)

models_comparison.plot(x='Model', y='Leaves', kind='bar', ax=axes[2], 
                       legend=False, color='lightgreen')
axes[2].set_ylabel('Number of Leaves', fontsize=12)
axes[2].set_title('Tree Complexity Comparison', fontsize=13, fontweight='bold')
axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=45, ha='right')
axes[2].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('07_model_comparison.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: 07_model_comparison.png")
plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("PROJECT SUMMARY")
print("="*80)

print(f"""
✅ COMPLETED CONCEPTS:
   1. ✓ Entropy and Gini Impurity calculations
   2. ✓ Information Gain computation
   3. ✓ CART algorithm (Classification and Regression Trees)
   4. ✓ Overfitting analysis and detection
   5. ✓ Pre-pruning techniques (max_depth, min_samples, etc.)
   6. ✓ Post-pruning (Cost Complexity Pruning)
   7. ✓ Feature importance and selection
   8. ✓ Hyperparameter tuning with Grid Search
   9. ✓ Tree visualization
   10. ✓ Comprehensive model evaluation

📊 GENERATED OUTPUTS:
   • 01_gini_vs_entropy.png
   • 02_overfitting_analysis.png
   • 03_pruning_analysis.png
   • 04_feature_importance.png
   • 05_decision_tree_plot.png
   • 06_confusion_matrix.png
   • 07_model_comparison.png
   • decision_tree_rules.txt

🎯 BEST MODEL PERFORMANCE:
   • Accuracy: {acc_best:.4f}
   • Tree Depth: {best_dt.get_depth()}
   • Number of Leaves: {best_dt.get_n_leaves()}
   • Cross-validation Score: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}

📚 KEY LEARNINGS:
   • Gini and Entropy both work well for classification
   • Proper pruning prevents overfitting
   • Feature importance helps understand model decisions
   • Hyperparameter tuning improves performance
   • Cross-validation provides robust evaluation
""")

print("="*80)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("="*80)
