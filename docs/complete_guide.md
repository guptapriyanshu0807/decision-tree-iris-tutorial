# 📚 Decision Tree Concepts - Complete Guide

## Table of Contents
1. [Introduction](#1-introduction)
2. [Entropy](#2-entropy)
3. [Gini Impurity](#3-gini-impurity)
4. [Information Gain](#4-information-gain)
5. [CART Algorithm](#5-cart-algorithm)
6. [Overfitting](#6-overfitting)
7. [Pruning Techniques](#7-pruning-techniques)
8. [Feature Selection](#8-feature-selection)

---

## 1. Introduction

### What is a Decision Tree?

A **Decision Tree** is a supervised learning algorithm that uses a tree-like model of decisions. It breaks down a dataset into smaller subsets while incrementally developing an associated decision tree.

### Key Characteristics
- **Interpretable**: Easy to understand and visualize
- **Non-parametric**: Makes no assumptions about data distribution
- **Handles both classification and regression**
- **Captures non-linear relationships**

### How Does It Work?

```
                    [Root Node]
                   Petal Length <= 2.5?
                    /              \
                 Yes                No
                  /                  \
            [Setosa]         Petal Width <= 1.75?
                              /              \
                           Yes                No
                            /                  \
                     [Versicolor]          [Virginica]
```

---

## 2. Entropy

### Definition

**Entropy** is a measure of impurity or disorder in a dataset. It quantifies the uncertainty in a random variable.

### Mathematical Formula

```
H(S) = -Σ p(i) * log₂(p(i))
```

Where:
- `H(S)` = Entropy of set S
- `p(i)` = Probability of class i
- `Σ` = Sum over all classes

### Properties

1. **Minimum Entropy (0)**: All samples belong to one class (pure)
2. **Maximum Entropy (1)**: Equal distribution across all classes (maximum disorder)

### Example Calculation

Consider a dataset with 3 classes: 30 samples of class A, 30 of B, 40 of C

```python
# Probabilities
p_A = 30/100 = 0.30
p_B = 30/100 = 0.30
p_C = 40/100 = 0.40

# Entropy
H = -(0.30*log₂(0.30) + 0.30*log₂(0.30) + 0.40*log₂(0.40))
H = -(0.30*(-1.737) + 0.30*(-1.737) + 0.40*(-1.322))
H = -(-0.521 - 0.521 - 0.529)
H = 1.571 bits
```

### Interpretation

- **H = 0**: Perfect purity (all samples same class)
- **H = 0.5**: Moderate disorder
- **H = 1**: Maximum disorder (binary classification with 50-50 split)
- **H > 1**: Multi-class problems can exceed 1

### Why Use Entropy?

- Comes from **Information Theory**
- Measures "surprise" or uncertainty
- Used in **ID3** and **C4.5** algorithms

---

## 3. Gini Impurity

### Definition

**Gini Impurity** measures the probability of incorrectly classifying a randomly chosen element if it were labeled according to the distribution of labels in the subset.

### Mathematical Formula

```
Gini(S) = 1 - Σ p(i)²
```

Where:
- `Gini(S)` = Gini impurity of set S
- `p(i)` = Probability of class i
- `Σ` = Sum over all classes

### Properties

1. **Minimum Gini (0)**: Pure node (all samples same class)
2. **Maximum Gini**: Varies with number of classes
   - Binary: 0.5 (50-50 split)
   - Multi-class: Higher values possible

### Example Calculation

Same dataset: 30 A, 30 B, 40 C

```python
# Probabilities
p_A = 0.30
p_B = 0.30
p_C = 0.40

# Gini Impurity
Gini = 1 - (0.30² + 0.30² + 0.40²)
Gini = 1 - (0.09 + 0.09 + 0.16)
Gini = 1 - 0.34
Gini = 0.66
```

### Gini vs Entropy

| Aspect | Gini | Entropy |
|--------|------|---------|
| **Computation** | Faster (no logarithm) | Slower (requires log) |
| **Range (Binary)** | [0, 0.5] | [0, 1] |
| **Range (Multi-class)** | [0, 1-1/k] | [0, log₂(k)] |
| **Sensitivity** | Less sensitive to changes | More sensitive |
| **Algorithm** | CART | ID3, C4.5 |
| **Performance** | Usually similar | Usually similar |

### Visual Comparison

For binary classification:
```
Impurity
    1.0 │    E
        │   / \
    0.8 │  /   \
        │ /     \
    0.6 │/       \___Gini
        │\       /
    0.4 │ \     /
        │  \   /
    0.2 │   \ /
        │    ╲
    0.0 └────┴────┴────┴────┴────► p(class=1)
        0.0  0.2  0.4  0.6  0.8  1.0
```

### Why Use Gini?

- **Computationally efficient**
- Default in **scikit-learn**
- Used in **CART algorithm**
- Performs similarly to Entropy in practice

---

## 4. Information Gain

### Definition

**Information Gain** (IG) measures the reduction in entropy (or Gini) after splitting on an attribute. It's the criterion used to select the best feature for splitting.

### Mathematical Formula

```
IG(S, A) = H(S) - Σ (|Sᵥ|/|S|) * H(Sᵥ)
```

Where:
- `IG(S, A)` = Information Gain for attribute A
- `H(S)` = Entropy before split
- `Sᵥ` = Subset of S where attribute A has value v
- `|S|` = Number of samples in S

### Example Calculation

**Dataset**: 100 samples, 60 Class A, 40 Class B

**Parent Entropy**:
```python
H(parent) = -(0.6*log₂(0.6) + 0.4*log₂(0.4))
          = -(0.6*(-0.737) + 0.4*(-1.322))
          = 0.971
```

**After Split on Feature X (threshold = 5)**:
- Left: 40 samples (35 A, 5 B) → H = 0.545
- Right: 60 samples (25 A, 35 B) → H = 0.996

**Weighted Entropy**:
```python
H(children) = (40/100)*0.545 + (60/100)*0.996
            = 0.218 + 0.598
            = 0.816
```

**Information Gain**:
```python
IG = 0.971 - 0.816 = 0.155
```

### Gain Ratio (Normalized IG)

To prevent bias toward features with many values:

```
GainRatio(S, A) = IG(S, A) / SplitInfo(S, A)

SplitInfo(S, A) = -Σ (|Sᵥ|/|S|) * log₂(|Sᵥ|/|S|)
```

### Decision Making

- **Higher IG = Better split**
- Select feature with maximum Information Gain
- Continue recursively until stopping criterion

---

## 5. CART Algorithm

### Overview

**CART** (Classification and Regression Trees) is the most popular decision tree algorithm.

### Key Features

1. **Binary Splits**: Always splits into 2 nodes
2. **Gini Criterion**: Uses Gini impurity (can also use entropy)
3. **Handles Regression**: Can predict continuous values
4. **Post-pruning**: Uses cost complexity pruning

### Algorithm Steps

```
1. Start with entire dataset at root
2. For each feature:
   a. Try all possible split points
   b. Calculate Gini after split
3. Select feature & split with lowest Gini
4. Create two child nodes
5. Recursively repeat for each child
6. Stop when:
   - All samples same class (pure node)
   - Max depth reached
   - Min samples constraint violated
   - No information gain
```

### Pseudocode

```python
def build_tree(data, depth=0):
    # Stopping conditions
    if is_pure(data) or depth >= max_depth:
        return create_leaf(data)
    
    # Find best split
    best_feature, best_threshold = find_best_split(data)
    
    if best_feature is None:
        return create_leaf(data)
    
    # Split data
    left_data = data[data[best_feature] <= best_threshold]
    right_data = data[data[best_feature] > best_threshold]
    
    # Recursive calls
    left_child = build_tree(left_data, depth+1)
    right_child = build_tree(right_data, depth+1)
    
    return create_node(best_feature, best_threshold, 
                       left_child, right_child)
```

### Split Selection

For numerical features:
```python
# Sort unique values
thresholds = sorted(unique_values)

# Try midpoints
for i in range(len(thresholds)-1):
    threshold = (thresholds[i] + thresholds[i+1]) / 2
    
    # Calculate weighted Gini
    left_gini = calculate_gini(left_split)
    right_gini = calculate_gini(right_split)
    
    weighted_gini = (n_left/n)*left_gini + (n_right/n)*right_gini
    
    # Track best
    if weighted_gini < best_gini:
        best_gini = weighted_gini
        best_threshold = threshold
```

---

## 6. Overfitting

### Definition

**Overfitting** occurs when a model learns the training data too well, including noise and outliers, leading to poor generalization on new data.

### Signs of Overfitting

1. **Training accuracy >> Test accuracy**
2. **Very deep trees** (10+ levels)
3. **Many leaf nodes** with few samples
4. **Perfect training accuracy** (100%)

### Example

```
Tree Depth  Train Acc  Test Acc
    1         70%       68%
    3         85%       84%
    5         95%       92%
    10        98%       85%  ← Starting to overfit
    20       100%       75%  ← Severely overfit
```

### Causes

1. **No depth limit**: Tree grows until pure leaves
2. **Small leaf nodes**: Captures individual noise
3. **Complex model**: Too many parameters
4. **Insufficient data**: Not enough examples

### Visual Representation

```
            Underfitting    Just Right      Overfitting
Complexity:    Too Low        Optimal        Too High
                  │              │               │
Train Error:   ██████          ███              █
Test Error:    ██████          ███          ████████
                  │              │               │
                Simple         Medium         Complex
```

### Prevention Strategies

See [Pruning Techniques](#7-pruning-techniques)

---

## 7. Pruning Techniques

### Overview

**Pruning** reduces tree complexity to prevent overfitting by removing branches that provide little predictive power.

### Types of Pruning

## A. Pre-Pruning (Early Stopping)

Stop growing the tree before it becomes too complex.

### 1. **Max Depth**
```python
DecisionTreeClassifier(max_depth=5)
```
- Limits tree height
- **Pro**: Fast, simple
- **Con**: May stop too early

### 2. **Min Samples Split**
```python
DecisionTreeClassifier(min_samples_split=10)
```
- Minimum samples required to split a node
- **Pro**: Prevents splitting small groups
- **Con**: May miss important splits

### 3. **Min Samples Leaf**
```python
DecisionTreeClassifier(min_samples_leaf=5)
```
- Minimum samples required in leaf nodes
- **Pro**: Ensures statistical significance
- **Con**: May create unbalanced trees

### 4. **Max Leaf Nodes**
```python
DecisionTreeClassifier(max_leaf_nodes=20)
```
- Limits total number of leaves
- **Pro**: Controls model complexity directly
- **Con**: Less intuitive to tune

### 5. **Min Impurity Decrease**
```python
DecisionTreeClassifier(min_impurity_decrease=0.01)
```
- Split only if it decreases impurity by at least this amount
- **Pro**: Focuses on meaningful splits
- **Con**: Requires domain knowledge to set

## B. Post-Pruning (Cost Complexity Pruning)

Grow full tree, then remove branches that don't improve performance.

### Cost Complexity Pruning (CCP)

**Formula**:
```
R_α(T) = R(T) + α * |T|

Where:
- R(T) = Classification error
- |T| = Number of leaf nodes
- α = Complexity parameter (penalty)
```

**How it works**:
1. Grow full tree
2. Calculate R_α for all possible sub-trees
3. Select tree with minimum R_α
4. Use cross-validation to find optimal α

**Implementation**:
```python
# Get alpha path
path = tree.cost_complexity_pruning_path(X_train, y_train)
alphas = path.ccp_alphas

# Train trees for each alpha
trees = []
for alpha in alphas:
    tree = DecisionTreeClassifier(ccp_alpha=alpha)
    tree.fit(X_train, y_train)
    trees.append(tree)

# Select best on validation set
best_alpha = alphas[np.argmax(test_scores)]
```

### Comparison Table

| Method | When Applied | Pros | Cons |
|--------|-------------|------|------|
| **Pre-Pruning** | During growth | Fast, efficient | May stop too early |
| **Post-Pruning** | After full growth | Better accuracy | Slower, requires more memory |

---

## 8. Feature Selection

### Importance in Decision Trees

Decision trees naturally perform feature selection by choosing features that provide the most information gain.

### Feature Importance Calculation

```python
importance = (n_samples_reached / n_total_samples) * 
             (impurity - left_impurity * left_weight - 
                        right_impurity * right_weight)
```

### Interpretation

- **Values**: [0, 1], sum to 1.0
- **High importance**: Feature used frequently near root
- **Zero importance**: Feature never used

### Example Output

```
Feature                     Importance
petal width (cm)              0.456
petal length (cm)             0.420
sepal length (cm)             0.083
sepal width (cm)              0.041
```

### Using for Feature Selection

```python
# Get importance
importances = tree.feature_importances_

# Select top features
threshold = 0.1
important_features = features[importances > threshold]

# Retrain with selected features
X_selected = X[important_features]
tree_selected = DecisionTreeClassifier()
tree_selected.fit(X_selected, y)
```

### Benefits

1. **Reduces complexity**: Fewer features = simpler model
2. **Faster training**: Less computation
3. **Prevents overfitting**: Removes noise features
4. **Improves interpretability**: Focus on key drivers

---

## 9. Practical Tips

### Hyperparameter Tuning Priority

1. **Start with**: `max_depth` (most important)
2. **Then tune**: `min_samples_split`, `min_samples_leaf`
3. **Finally**: `max_features`, `max_leaf_nodes`

### Common Parameter Ranges

```python
{
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 4, 8],
    'criterion': ['gini', 'entropy'],
    'max_features': ['sqrt', 'log2', None]
}
```

### Decision Tree Checklist

- [ ] Check for class imbalance
- [ ] Scale features (not required, but helps visualization)
- [ ] Split data properly (stratified if imbalanced)
- [ ] Start with simple tree (max_depth=3)
- [ ] Visualize tree to understand decisions
- [ ] Check training vs test accuracy
- [ ] Apply pruning if overfitting
- [ ] Analyze feature importance
- [ ] Use cross-validation for robust evaluation
- [ ] Consider ensemble methods if single tree insufficient

---

## 10. Common Pitfalls

### 1. No Pruning
❌ **Problem**: Overfitting
✅ **Solution**: Always apply some form of pruning

### 2. Imbalanced Classes
❌ **Problem**: Biased predictions
✅ **Solution**: Use `class_weight='balanced'` or SMOTE

### 3. Too Many Features
❌ **Problem**: Sparse splits, overfitting
✅ **Solution**: Feature selection or `max_features` parameter

### 4. Small Dataset
❌ **Problem**: Unreliable tree structure
✅ **Solution**: Use cross-validation, ensemble methods

### 5. Not Using Cross-Validation
❌ **Problem**: Optimistic performance estimates
✅ **Solution**: Always use k-fold cross-validation

---

## 11. Further Reading

### Books
- "The Elements of Statistical Learning" - Hastie et al.
- "Pattern Recognition and Machine Learning" - Bishop
- "Introduction to Data Mining" - Tan et al.

### Papers
- Breiman et al. (1984) - "Classification and Regression Trees"
- Quinlan (1986) - "Induction of Decision Trees"
- Quinlan (1993) - "C4.5: Programs for Machine Learning"

### Online Resources
- [scikit-learn Documentation](https://scikit-learn.org/stable/modules/tree.html)
- [StatQuest: Decision Trees](https://www.youtube.com/watch?v=7VeUPuFGJHk)

---

**Made with ❤️ for ML learners**