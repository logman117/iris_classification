# Iris Flower Classification

A comprehensive multi-class classification project demonstrating fundamental machine learning concepts through the classic Iris dataset.

## Project Overview

This project classifies iris flowers into three species (Setosa, Versicolor, Virginica) based on four measurements: sepal length, sepal width, petal length, and petal width.

### Why This Project Matters

The Iris dataset is the "Hello World" of machine learning. This implementation goes beyond basic classification to demonstrate:

- **Data Exploration**: Understanding feature distributions and relationships
- **Model Comparison**: Evaluating multiple algorithms systematically
- **Visualization**: Decision boundaries and model performance charts
- **Best Practices**: Cross-validation, scaling, and proper evaluation metrics

## Dataset

- **Source**: `sklearn.datasets.load_iris()` (built-in, no download required)
- **Samples**: 150 (50 per class)
- **Features**: 4 continuous measurements
- **Classes**: 3 species (perfectly balanced)

## Models Implemented

| Model | Description |
|-------|-------------|
| Logistic Regression | Linear classifier with probabilistic output |
| Decision Tree | Rule-based classifier with interpretable structure |
| K-Nearest Neighbors | Instance-based learning using k=5 neighbors |
| Random Forest | Ensemble of decision trees for robustness |
| Support Vector Machine | Maximum margin classifier with RBF kernel |

## Results

All models achieve **>95% accuracy** on this dataset due to its clean, well-separated nature.

### Key Findings

1. **Setosa is linearly separable** - Any linear model can perfectly classify it
2. **Petal features are more discriminative** than sepal features
3. **Versicolor and Virginica overlap** slightly, requiring non-linear boundaries
4. **Random Forest and SVM** typically achieve the highest accuracy

## Visualizations Generated

| File | Description |
|------|-------------|
| `01_pairplot.png` | Feature relationships colored by species |
| `02_correlation_heatmap.png` | Feature correlation matrix |
| `03_boxplots.png` | Feature distributions by species |
| `04_violinplots.png` | Detailed distribution shapes |
| `05_model_comparison.png` | Model accuracy comparison |
| `06_confusion_matrices.png` | Prediction accuracy breakdown |
| `07_decision_boundaries.png` | How different models "slice" the data |

## Project Structure

```
01_iris_classification/
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── iris_classification.py    # Main implementation
└── results/                  # Generated visualizations and reports
    ├── 01_pairplot.png
    ├── 02_correlation_heatmap.png
    ├── 03_boxplots.png
    ├── 04_violinplots.png
    ├── 05_model_comparison.png
    ├── 06_confusion_matrices.png
    ├── 07_decision_boundaries.png
    └── classification_report.txt
```

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Navigate to project directory
cd 01_iris_classification

# Install dependencies
pip install -r requirements.txt

# Run the classification
python iris_classification.py
```

### Expected Output

The script will:
1. Load and explore the dataset
2. Generate 7 visualization files
3. Train and evaluate 5 different models
4. Print a comprehensive classification report
5. Save all results to the `results/` directory

## Skills Demonstrated

- **Data Analysis**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-learn
  - Train/test splitting
  - Feature scaling
  - Cross-validation
  - Multiple classifier comparison
- **Model Evaluation**: Accuracy, confusion matrix, classification report

## Future Improvements

- [ ] Add hyperparameter tuning with GridSearchCV
- [ ] Implement feature importance analysis
- [ ] Add ROC curves and AUC scores
- [ ] Deploy as a simple Flask/FastAPI endpoint

## Author

Logan - AI/ML Engineer

## License

MIT License
