"""
ADVANCED DECISION TREE VISUALIZATION WITH DTREEVIZ
Enhanced visualizations for better understanding of decision trees
Dataset: Iris Classification
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Try to import dtreeviz (optional)
try:
    from dtreeviz.trees import dtreeviz
    DTREEVIZ_AVAILABLE = True
except ImportError:
    print("⚠️  dtreeviz not available. Install with: pip install dtreeviz")
    print("    Continuing with standard visualizations...\n")
    DTREEVIZ_AVAILABLE = False

print("="*80)
print("ADVANCED DECISION TREE VISUALIZATION")
print("="*80)

# Load data
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name='species')
target_names = iris.target_names

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train optimized model
print("\n🌳 Training optimized decision tree...")
dt = DecisionTreeClassifier(
    max_depth=3,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
dt.fit(X_train, y_train)

accuracy = dt.score(X_test, y_test)
print(f"✅ Model trained successfully!")
print(f"   Accuracy: {accuracy:.4f}")
print(f"   Tree Depth: {dt.get_depth()}")
print(f"   Number of Leaves: {dt.get_n_leaves()}")

# ============================================================================
# DTREEVIZ VISUALIZATIONS
# ============================================================================

if DTREEVIZ_AVAILABLE:
    print("\n" + "="*80)
    print("GENERATING ENHANCED VISUALIZATIONS WITH DTREEVIZ")
    print("="*80)
    
    try:
        # 1. Full tree visualization
        print("\n📊 Creating enhanced tree visualization...")
        viz = dtreeviz(
            dt,
            X_train,
            y_train,
            target_name='species',
            feature_names=list(X.columns),
            class_names=list(target_names),
            title="Enhanced Decision Tree - Iris Classification",
            orientation="TD",  # Top-Down
            scale=1.5
        )
        viz.save("output/08_dtreeviz_tree.svg")
        print("   ✅ Saved: output/08_dtreeviz_tree.svg")
        
        # 2. Decision path for a sample
        print("\n📊 Creating decision path visualization...")
        sample_idx = 0
        viz_path = dtreeviz(
            dt,
            X_train,
            y_train,
            target_name='species',
            feature_names=list(X.columns),
            class_names=list(target_names),
            title=f"Decision Path for Sample {sample_idx}",
            X=X_train.iloc[sample_idx],
            orientation="TD",
            scale=1.5
        )
        viz_path.save("output/09_dtreeviz_path.svg")
        print("   ✅ Saved: output/09_dtreeviz_path.svg")
        
        # 3. Feature space visualization
        print("\n📊 Creating feature space partitions...")
        
        # For each pair of features
        feature_pairs = [
            (2, 3),  # petal length vs petal width
            (0, 1),  # sepal length vs sepal width
        ]
        
        for idx, (feat1, feat2) in enumerate(feature_pairs):
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Create meshgrid
            x_min, x_max = X_train.iloc[:, feat1].min() - 0.5, X_train.iloc[:, feat1].max() + 0.5
            y_min, y_max = X_train.iloc[:, feat2].min() - 0.5, X_train.iloc[:, feat2].max() + 0.5
            xx, yy = np.meshgrid(
                np.linspace(x_min, x_max, 200),
                np.linspace(y_min, y_max, 200)
            )
            
            # Predict on meshgrid
            Z_data = np.c_[
                np.full(xx.ravel().shape, X_train.iloc[:, 0].mean()) if 0 not in [feat1, feat2] else (xx.ravel() if feat1 == 0 else yy.ravel()),
                np.full(xx.ravel().shape, X_train.iloc[:, 1].mean()) if 1 not in [feat1, feat2] else (xx.ravel() if feat1 == 1 else yy.ravel()),
                np.full(xx.ravel().shape, X_train.iloc[:, 2].mean()) if 2 not in [feat1, feat2] else (xx.ravel() if feat1 == 2 else yy.ravel()),
                np.full(xx.ravel().shape, X_train.iloc[:, 3].mean()) if 3 not in [feat1, feat2] else (xx.ravel() if feat1 == 3 else yy.ravel()),
            ]
            
            Z = dt.predict(Z_data)
            Z = Z.reshape(xx.shape)
            
            # Plot decision boundaries
            ax.contourf(xx, yy, Z, alpha=0.4, cmap='viridis')
            
            # Plot training points
            scatter = ax.scatter(
                X_train.iloc[:, feat1],
                X_train.iloc[:, feat2],
                c=y_train,
                cmap='viridis',
                edgecolor='black',
                s=50,
                alpha=0.8
            )
            
            ax.set_xlabel(X.columns[feat1], fontsize=12)
            ax.set_ylabel(X.columns[feat2], fontsize=12)
            ax.set_title(f'Decision Boundaries: {X.columns[feat1]} vs {X.columns[feat2]}',
                        fontsize=14, fontweight='bold')
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Species', fontsize=11)
            cbar.set_ticks([0, 1, 2])
            cbar.set_ticklabels(target_names)
            
            plt.tight_layout()
            plt.savefig(f'output/10_decision_boundaries_{idx}.png', dpi=300, bbox_inches='tight')
            print(f"   ✅ Saved: output/10_decision_boundaries_{idx}.png")
            plt.close()
        
    except Exception as e:
        print(f"   ⚠️  Error generating dtreeviz visualizations: {e}")
        print("   Continuing with alternative visualizations...")

# ============================================================================
# LEAF STATISTICS AND ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("LEAF NODE ANALYSIS")
print("="*80)

# Get leaf information
leaf_ids = dt.apply(X_train)
unique_leaves = np.unique(leaf_ids)

print(f"\n📊 Tree has {len(unique_leaves)} leaf nodes")
print("\nLeaf Node Statistics:")
print("-" * 60)

for leaf_id in unique_leaves:
    leaf_samples = X_train[leaf_ids == leaf_id]
    leaf_targets = y_train[leaf_ids == leaf_id]
    
    # Get class distribution
    class_counts = pd.Series(leaf_targets).value_counts().sort_index()
    majority_class = class_counts.idxmax()
    purity = class_counts.max() / len(leaf_targets)
    
    print(f"\nLeaf {leaf_id}:")
    print(f"  Samples: {len(leaf_samples)}")
    print(f"  Purity: {purity:.2%}")
    print(f"  Majority Class: {target_names[majority_class]}")
    print(f"  Class Distribution: {dict(class_counts)}")

# ============================================================================
# DECISION PATH ANALYSIS FOR MULTIPLE SAMPLES
# ============================================================================

print("\n" + "="*80)
print("DECISION PATH ANALYSIS")
print("="*80)

# Get decision paths for test samples
feature = dt.tree_.feature
threshold = dt.tree_.threshold

def get_decision_path(tree, sample):
    """Get the decision path for a sample"""
    node = 0
    path = []
    
    while tree.feature[node] != -2:  # -2 indicates leaf node
        feature_idx = tree.feature[node]
        threshold_val = tree.threshold[node]
        feature_name = X.columns[feature_idx]
        sample_val = sample[feature_idx]
        
        if sample_val <= threshold_val:
            decision = f"{feature_name} <= {threshold_val:.2f} (value: {sample_val:.2f})"
            path.append(decision)
            node = tree.children_left[node]
        else:
            decision = f"{feature_name} > {threshold_val:.2f} (value: {sample_val:.2f})"
            path.append(decision)
            node = tree.children_right[node]
    
    return path, node

print("\n🔍 Decision paths for 3 test samples:\n")

for i in range(min(3, len(X_test))):
    sample = X_test.iloc[i]
    true_class = y_test.iloc[i]
    predicted_class = dt.predict([sample])[0]
    
    path, leaf_node = get_decision_path(dt.tree_, sample)
    
    print(f"Sample {i}:")
    print(f"  True Class: {target_names[true_class]}")
    print(f"  Predicted Class: {target_names[predicted_class]}")
    print(f"  Decision Path:")
    for j, step in enumerate(path, 1):
        print(f"    {j}. {step}")
    print()

# ============================================================================
# TREE COMPLEXITY METRICS
# ============================================================================

print("\n" + "="*80)
print("TREE COMPLEXITY METRICS")
print("="*80)

n_nodes = dt.tree_.node_count
n_leaves = dt.get_n_leaves()
max_depth = dt.get_depth()

# Calculate tree balance
def calculate_balance(tree):
    """Calculate how balanced the tree is (0 = perfectly balanced, 1 = completely unbalanced)"""
    n_leaves = tree.get_n_leaves()
    depth = tree.get_depth()
    
    if n_leaves <= 1:
        return 0
    
    # Perfect binary tree would have depth = log2(n_leaves)
    perfect_depth = np.log2(n_leaves)
    imbalance = (depth - perfect_depth) / depth
    return max(0, min(1, imbalance))

balance_score = calculate_balance(dt)

print(f"""
📊 COMPLEXITY METRICS:
   Total Nodes: {n_nodes}
   Leaf Nodes: {n_leaves}
   Internal Nodes: {n_nodes - n_leaves}
   Max Depth: {max_depth}
   Balance Score: {balance_score:.4f} (0=balanced, 1=unbalanced)
""")

# ============================================================================
# MISCLASSIFICATION ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("MISCLASSIFICATION ANALYSIS")
print("="*80)

y_pred = dt.predict(X_test)
misclassified = X_test[y_pred != y_test]

if len(misclassified) > 0:
    print(f"\n⚠️  Found {len(misclassified)} misclassified samples:")
    
    for idx in misclassified.index:
        true_label = target_names[y_test[idx]]
        pred_label = target_names[dt.predict([X_test.loc[idx]])[0]]
        
        print(f"\n  Sample {idx}:")
        print(f"    True Label: {true_label}")
        print(f"    Predicted Label: {pred_label}")
        print(f"    Features: {X_test.loc[idx].to_dict()}")
else:
    print("\n✅ No misclassifications! Perfect accuracy on test set.")

# ============================================================================
# SAVE MODEL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("SAVING MODEL SUMMARY")
print("="*80)

summary = f"""
DECISION TREE MODEL SUMMARY
{'='*80}

Dataset: Iris Flower Classification
Training Samples: {len(X_train)}
Testing Samples: {len(X_test)}

MODEL PARAMETERS:
  Max Depth: {dt.max_depth}
  Min Samples Split: {dt.min_samples_split}
  Min Samples Leaf: {dt.min_samples_leaf}
  Criterion: {dt.criterion}

MODEL STRUCTURE:
  Total Nodes: {n_nodes}
  Leaf Nodes: {n_leaves}
  Actual Depth: {max_depth}
  Balance Score: {balance_score:.4f}

PERFORMANCE:
  Training Accuracy: {dt.score(X_train, y_train):.4f}
  Testing Accuracy: {accuracy:.4f}
  Misclassified Samples: {len(misclassified)}

FEATURE IMPORTANCE:
"""

for feat, imp in zip(X.columns, dt.feature_importances_):
    summary += f"  {feat:30s}: {imp:.4f}\n"

summary += f"""
{'='*80}
Generated: {pd.Timestamp.now()}
"""

with open('output/model_summary.txt', 'w') as f:
    f.write(summary)

print("✅ Saved: output/model_summary.txt")

print("\n" + "="*80)
print("ADVANCED ANALYSIS COMPLETED!")
print("="*80)
print("""
Generated Files:
  • output/08_dtreeviz_tree.svg (if dtreeviz available)
  • output/09_dtreeviz_path.svg (if dtreeviz available)
  • output/10_decision_boundaries_*.png
  • output/model_summary.txt
""")