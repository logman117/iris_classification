"""
Iris Flower Classification
==========================
A comprehensive multi-class classification project demonstrating:
- Data exploration and visualization
- Multiple ML algorithms comparison
- Decision boundary visualization
- Model evaluation with cross-validation

Author: Logan
Dataset: sklearn.datasets.load_iris()
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def load_and_explore_data():
    """Load Iris dataset and perform initial exploration."""
    # Load dataset
    iris = load_iris()

    # Create DataFrame for easier manipulation
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    df['target'] = iris.target

    print("=" * 60)
    print("IRIS DATASET EXPLORATION")
    print("=" * 60)
    print(f"\nDataset Shape: {df.shape}")
    print(f"Features: {iris.feature_names}")
    print(f"Classes: {iris.target_names}")
    print(f"\nSamples per class:")
    print(df['species'].value_counts())
    print(f"\nDataset Statistics:")
    print(df.describe())
    print(f"\nMissing Values: {df.isnull().sum().sum()}")

    return df, iris


def visualize_data(df, iris, save_path='results/'):
    """Create comprehensive visualizations of the dataset."""
    import os
    os.makedirs(save_path, exist_ok=True)

    # 1. Pairplot - Feature relationships colored by species
    fig = plt.figure(figsize=(12, 10))
    pair_plot = sns.pairplot(df, hue='species', markers=['o', 's', 'D'],
                              diag_kind='kde', height=2.5)
    pair_plot.fig.suptitle('Iris Dataset - Feature Pairplot', y=1.02, fontsize=14)
    plt.savefig(f'{save_path}01_pairplot.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}01_pairplot.png")

    # 2. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    correlation_matrix = df.drop(['species', 'target'], axis=1).corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.savefig(f'{save_path}02_correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}02_correlation_heatmap.png")

    # 3. Box plots for each feature
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    feature_names = iris.feature_names

    for idx, (ax, feature) in enumerate(zip(axes, feature_names)):
        sns.boxplot(x='species', y=feature, data=df, ax=ax, palette='Set2')
        ax.set_title(f'{feature}', fontsize=12, fontweight='bold')
        ax.set_xlabel('')

    plt.suptitle('Feature Distribution by Species', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_path}03_boxplots.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}03_boxplots.png")

    # 4. Violin plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (ax, feature) in enumerate(zip(axes, feature_names)):
        sns.violinplot(x='species', y=feature, data=df, ax=ax, palette='Set3')
        ax.set_title(f'{feature}', fontsize=12, fontweight='bold')
        ax.set_xlabel('')

    plt.suptitle('Feature Violin Plots by Species', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_path}04_violinplots.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}04_violinplots.png")


def train_and_evaluate_models(X, y, feature_names):
    """Train multiple models and compare their performance."""
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Support Vector Machine': SVC(kernel='rbf', random_state=42)
    }

    results = {}
    print("\n" + "=" * 60)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 60)

    for name, model in models.items():
        # Train model
        model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred = model.predict(X_test_scaled)

        # Cross-validation score
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)

        # Store results
        results[name] = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred
        }

        print(f"\n{name}")
        print("-" * 40)
        print(f"Test Accuracy: {results[name]['accuracy']:.4f}")
        print(f"CV Score: {results[name]['cv_mean']:.4f} (+/- {results[name]['cv_std']:.4f})")

    return results, X_train_scaled, X_test_scaled, y_train, y_test, scaler


def plot_model_comparison(results, save_path='results/'):
    """Create comparison visualization of model performances."""
    import os
    os.makedirs(save_path, exist_ok=True)

    # Extract metrics
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    cv_means = [results[name]['cv_mean'] for name in model_names]
    cv_stds = [results[name]['cv_std'] for name in model_names]

    # Create comparison bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(model_names))
    width = 0.35

    bars1 = ax.bar(x - width/2, accuracies, width, label='Test Accuracy', color='steelblue')
    bars2 = ax.bar(x + width/2, cv_means, width, label='CV Mean', color='coral',
                   yerr=cv_stds, capsize=5)

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0.8, 1.05)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(f'{save_path}05_model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {save_path}05_model_comparison.png")


def plot_confusion_matrices(results, y_test, iris, save_path='results/'):
    """Plot confusion matrices for all models."""
    import os
    os.makedirs(save_path, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (name, data) in enumerate(results.items()):
        if idx >= 5:
            break
        cm = confusion_matrix(y_test, data['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=iris.target_names, yticklabels=iris.target_names)
        axes[idx].set_title(f'{name}\nAccuracy: {data["accuracy"]:.3f}', fontsize=11)
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')

    # Hide the last subplot if not used
    if len(results) < 6:
        axes[-1].axis('off')

    plt.suptitle('Confusion Matrices for All Models', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_path}06_confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}06_confusion_matrices.png")


def plot_decision_boundaries(X, y, iris, save_path='results/'):
    """
    Plot decision boundaries for different classifiers.
    Uses only 2 features (petal length and petal width) for visualization.
    """
    import os
    os.makedirs(save_path, exist_ok=True)

    # Use only petal features (most discriminative)
    X_2d = X[:, 2:4]  # petal length and petal width
    feature_names = ['petal length (cm)', 'petal width (cm)']

    # Scale for better visualization
    scaler = StandardScaler()
    X_2d_scaled = scaler.fit_transform(X_2d)

    # Models to visualize
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'K-Nearest Neighbors (k=5)': KNeighborsClassifier(n_neighbors=5),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM (RBF Kernel)': SVC(kernel='rbf', random_state=42),
        'SVM (Linear Kernel)': SVC(kernel='linear', random_state=42)
    }

    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    axes = axes.flatten()

    # Create mesh grid
    h = 0.02  # step size
    x_min, x_max = X_2d_scaled[:, 0].min() - 1, X_2d_scaled[:, 0].max() + 1
    y_min, y_max = X_2d_scaled[:, 1].min() - 1, X_2d_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Color maps
    cmap_light = plt.cm.RdYlBu
    cmap_bold = ['#FF0000', '#00FF00', '#0000FF']

    for idx, (name, model) in enumerate(models.items()):
        ax = axes[idx]

        # Train model
        model.fit(X_2d_scaled, y)

        # Predict on mesh grid
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        # Plot decision boundary
        ax.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_light)
        ax.contour(xx, yy, Z, colors='k', linewidths=0.5, alpha=0.5)

        # Plot training points
        scatter = ax.scatter(X_2d_scaled[:, 0], X_2d_scaled[:, 1], c=y,
                            cmap=plt.cm.RdYlBu, edgecolors='black', s=50)

        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_xlabel(feature_names[0], fontsize=10)
        ax.set_ylabel(feature_names[1], fontsize=10)

        # Calculate accuracy
        accuracy = model.score(X_2d_scaled, y)
        ax.set_title(f'{name}\nAccuracy: {accuracy:.3f}', fontsize=11, fontweight='bold')

    # Add legend
    handles, labels = scatter.legend_elements()
    fig.legend(handles, iris.target_names, loc='lower center', ncol=3,
               fontsize=11, bbox_to_anchor=(0.5, -0.02))

    plt.suptitle('Decision Boundaries Comparison\n(Using Petal Length & Petal Width)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_path}07_decision_boundaries.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}07_decision_boundaries.png")


def generate_classification_report(results, y_test, iris, save_path='results/'):
    """Generate and save detailed classification report."""
    import os
    os.makedirs(save_path, exist_ok=True)

    # Find best model
    best_model_name = max(results, key=lambda x: results[x]['cv_mean'])
    best_result = results[best_model_name]

    report = f"""
================================================================================
IRIS CLASSIFICATION - FINAL REPORT
================================================================================

DATASET SUMMARY
---------------
- Total Samples: 150
- Features: 4 (sepal length, sepal width, petal length, petal width)
- Classes: 3 (setosa, versicolor, virginica)
- Class Balance: Perfectly balanced (50 samples each)

MODEL COMPARISON RESULTS
------------------------
"""

    for name, data in results.items():
        report += f"\n{name}:\n"
        report += f"  - Test Accuracy: {data['accuracy']:.4f}\n"
        report += f"  - CV Mean Score: {data['cv_mean']:.4f} (+/- {data['cv_std']:.4f})\n"

    report += f"""
BEST PERFORMING MODEL
---------------------
Model: {best_model_name}
Cross-Validation Score: {best_result['cv_mean']:.4f} (+/- {best_result['cv_std']:.4f})
Test Accuracy: {best_result['accuracy']:.4f}

DETAILED CLASSIFICATION REPORT ({best_model_name})
{'-' * 50}
{classification_report(y_test, best_result['y_pred'], target_names=iris.target_names)}

KEY INSIGHTS
------------
1. All models achieve high accuracy (>90%) on this dataset
2. Setosa is linearly separable from other species
3. Versicolor and Virginica have some overlap in feature space
4. Petal measurements are more discriminative than sepal measurements
5. Random Forest and SVM typically perform best due to their ability to
   capture non-linear decision boundaries

VISUALIZATIONS GENERATED
------------------------
1. 01_pairplot.png - Feature relationships and distributions
2. 02_correlation_heatmap.png - Feature correlations
3. 03_boxplots.png - Feature distribution by species
4. 04_violinplots.png - Detailed feature distributions
5. 05_model_comparison.png - Model performance comparison
6. 06_confusion_matrices.png - Confusion matrices for all models
7. 07_decision_boundaries.png - Decision boundary visualization

================================================================================
"""

    print(report)

    with open(f'{save_path}classification_report.txt', 'w') as f:
        f.write(report)
    print(f"Saved: {save_path}classification_report.txt")

    return best_model_name, best_result


def main():
    """Main execution function."""
    print("\n" + "=" * 60)
    print("IRIS FLOWER CLASSIFICATION PROJECT")
    print("=" * 60)

    # 1. Load and explore data
    df, iris = load_and_explore_data()

    # 2. Create visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    visualize_data(df, iris)

    # 3. Train and evaluate models
    X = iris.data
    y = iris.target
    results, X_train, X_test, y_train, y_test, scaler = train_and_evaluate_models(
        X, y, iris.feature_names
    )

    # 4. Plot model comparison
    plot_model_comparison(results)

    # 5. Plot confusion matrices
    plot_confusion_matrices(results, y_test, iris)

    # 6. Plot decision boundaries
    print("\n" + "=" * 60)
    print("GENERATING DECISION BOUNDARY PLOTS")
    print("=" * 60)
    plot_decision_boundaries(X, y, iris)

    # 7. Generate final report
    print("\n")
    best_model, best_result = generate_classification_report(results, y_test, iris)

    print("\n" + "=" * 60)
    print("PROJECT COMPLETE!")
    print("=" * 60)
    print(f"\nBest Model: {best_model}")
    print(f"CV Score: {best_result['cv_mean']:.4f}")
    print(f"\nAll results saved to 'results/' directory")


if __name__ == "__main__":
    main()
