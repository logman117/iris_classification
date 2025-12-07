# Iris Flower Classification

A comprehensive multi-class classification project demonstrating professional software engineering practices including **Test-Driven Development (TDD)** and **Bayesian Hyperparameter Optimization**.

---

## Development Philosophy

### Test-Driven Development (TDD)
This project follows strict TDD methodology:
1. **RED**: Tests written first (see `tests/` directory)
2. **GREEN**: Code implemented to pass tests
3. **REFACTOR**: Code optimized while keeping tests green

### Bayesian Hyperparameter Optimization
- Uses **Optuna** for intelligent hyperparameter search
- More efficient than grid search - uses probabilistic models
- Optimization history and parameter importance visualized

### Hardware Optimization
- **GPU**: NVIDIA RTX 5080 ready (CUDA support documented)
- **CPU**: Intel Core Ultra 9 285K (24 cores) - uses `n_jobs=-1` for parallel processing
- All cross-validation and optimization runs utilize full hardware capacity

---

## Project Overview

Classifies iris flowers into three species (Setosa, Versicolor, Virginica) based on four measurements using multiple ML algorithms with Bayesian-optimized hyperparameters.

### Why This Project Stands Out

| Feature | Implementation |
|---------|---------------|
| **TDD** | 50+ unit tests written before code |
| **Bayesian Optimization** | Optuna with convergence plots |
| **Multiple Algorithms** | 5 classifiers compared |
| **Professional Structure** | Modular `src/` and `tests/` layout |
| **Visualization** | Decision boundaries, confusion matrices |
| **Hardware Aware** | CUDA and multi-core optimized |

---

## Project Structure

```
01_iris_classification/
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── main.py                   # Main entry point
├── tests/                    # Unit tests (TDD)
│   ├── __init__.py
│   ├── test_data_loading.py  # 20+ data loading tests
│   ├── test_preprocessing.py # 15+ preprocessing tests
│   ├── test_model.py         # 25+ model tests
│   ├── test_evaluation.py    # 20+ evaluation tests
│   ├── test_optimizer.py     # 25+ optimization tests
│   └── test_overfitting.py   # 19 overfitting detection tests
├── src/                      # Source modules
│   ├── __init__.py
│   ├── data_loader.py        # Data loading utilities
│   ├── preprocessing.py      # Scaling & splitting
│   ├── model.py              # Unified classifier interface
│   ├── evaluation.py         # Metrics & evaluation
│   └── optimizer.py          # Bayesian optimization
└── results/                  # Generated outputs
    ├── 01_pairplot.png
    ├── 02_correlation_heatmap.png
    ├── 03_model_comparison.png
    ├── 04_confusion_matrices.png
    ├── 05_decision_boundaries.png
    ├── optimization_*_history.png
    ├── optimization_*_importance.png
    └── classification_report.txt
```

---

## Getting Started

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA (optional, for GPU acceleration)

### Installation

```bash
# Navigate to project
cd 01_iris_classification

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Run Tests First (TDD!)

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=html

# Run specific test file
pytest tests/test_model.py -v
```

### Run the Project

```bash
# Full run with default 30 trials per algorithm
python main.py

# Custom number of optimization trials
set OPTUNA_TRIALS=100  # Windows
export OPTUNA_TRIALS=100  # Linux/Mac
python main.py
```

---

## Hardware Optimization

### GPU (RTX 5080) Setup

For future deep learning projects or GPU-accelerated sklearn:

```bash
# Install RAPIDS cuML for GPU-accelerated ML
pip install cuml-cu12

# Use GPU-accelerated Random Forest
from cuml.ensemble import RandomForestClassifier as cuRF
```

### CPU (Ultra 9 285K) Optimization

This project uses parallel processing for:
- Cross-validation: `cv=5, n_jobs=-1`
- Bayesian optimization: Parallel trial evaluation
- All 24 cores utilized automatically

```python
# Already configured in the codebase:
evaluator.cross_val_score(model, X, y, cv=5, n_jobs=-1)
optimizer = BayesianOptimizer(algorithm='rf', n_jobs=-1)
```

---

## Models Implemented

All models are Bayesian-optimized with the following search spaces:

| Model | Hyperparameters Optimized |
|-------|--------------------------|
| **Logistic Regression** | C, solver, max_iter |
| **Decision Tree** | max_depth, min_samples_split, min_samples_leaf, criterion |
| **K-Nearest Neighbors** | n_neighbors, weights, metric |
| **Random Forest** | n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features |
| **Support Vector Machine** | C, gamma, kernel |

---

## Results

### Expected Performance (after Bayesian optimization)

| Model | Test Accuracy | CV Score |
|-------|--------------|----------|
| Random Forest | ~96-100% | ~96-98% |
| SVM | ~96-100% | ~96-98% |
| KNN | ~93-97% | ~95-97% |
| Logistic Regression | ~93-97% | ~95-97% |
| Decision Tree | ~93-97% | ~94-96% |

### Key Visualizations

1. **Optimization History**: Shows Bayesian search convergence
2. **Parameter Importance**: Which hyperparameters matter most
3. **Decision Boundaries**: How models separate classes
4. **Confusion Matrices**: Prediction accuracy breakdown

---

## Test Coverage

The test suite covers:

### Data Loading Tests (`test_data_loading.py`)
- Dataset shape and structure
- Feature/target separation
- Class balance verification
- Data type validation
- Edge case handling

### Preprocessing Tests (`test_preprocessing.py`)
- Train/test splitting
- Stratification verification
- Feature scaling (zero mean, unit variance)
- No data leakage validation
- Transform without fit error handling

### Model Tests (`test_model.py`)
- All algorithm support
- Prediction correctness
- Probability outputs
- Minimum accuracy thresholds
- Model persistence (save/load)

### Evaluation Tests (`test_evaluation.py`)
- Accuracy calculation
- Precision/recall/F1 per class
- Confusion matrix structure
- Cross-validation functionality
- Edge case handling

### Optimizer Tests (`test_optimizer.py`)
- Search space configuration
- Optimization convergence
- Parameter bounds validation
- Visualization generation
- Parallel optimization

### Overfitting Detection Tests (`test_overfitting.py`)
- Train/test accuracy gap validation (<10% gap required)
- Cross-validation variance checks (<5% std required)
- Learning curve convergence analysis
- Model stability across random seeds
- Regularization impact verification
- Generalization gap monitoring

---

## Overfitting Prevention

This project includes **19 dedicated overfitting detection tests** to ensure models generalize well:

### Key Overfitting Checks

| Check | Threshold | Purpose |
|-------|-----------|---------|
| Train/Test Gap | < 10% | Ensures model doesn't memorize training data |
| CV Std Deviation | < 5% | Ensures stable performance across folds |
| Learning Curve Convergence | Gap < 8% | Verifies train/val curves converge |
| Multi-Seed Stability | Std < 8% | Ensures results aren't seed-dependent |

### Why High Accuracy is Valid for Iris

The Iris dataset achieves 95-100% accuracy legitimately because:
1. **Well-separated classes**: Setosa is linearly separable from others
2. **Clean data**: No missing values, no noise
3. **Discriminative features**: Petal measurements strongly predict species
4. **Small dataset**: 150 samples with clear structure

### Overfitting Detection Code

```python
# Train/test gap check
train_acc = (clf.predict(X_train) == y_train).mean()
test_acc = (clf.predict(X_test) == y_test).mean()
gap = train_acc - test_acc
assert gap < 0.10, f"Overfitting: train={train_acc:.3f}, test={test_acc:.3f}"

# CV stability check
cv_scores = cross_val_score(model, X, y, cv=5)
assert cv_scores.std() < 0.05, f"High variance: std={cv_scores.std():.3f}"
```

### Why We Don't Use CNNs for Iris

CNNs are for **image data** (2D spatial patterns). Iris is **tabular data** (4 numeric features):
- No spatial relationships between features
- No hierarchical patterns to learn
- Traditional ML (SVM, RF, LR) are optimal for this data type

---

## API Reference

### IrisDataLoader
```python
from src.data_loader import IrisDataLoader

loader = IrisDataLoader()
df = loader.load_data()           # Get DataFrame
X = loader.get_features()         # Get feature matrix
y = loader.get_target()           # Get target vector
names = loader.get_class_names()  # ['setosa', 'versicolor', 'virginica']
```

### IrisPreprocessor
```python
from src.preprocessing import IrisPreprocessor

preprocessor = IrisPreprocessor()
X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
X_train_scaled = preprocessor.fit_transform(X_train)
X_test_scaled = preprocessor.transform(X_test)
```

### IrisClassifier
```python
from src.model import IrisClassifier

clf = IrisClassifier(algorithm='random_forest', n_estimators=100)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)
clf.save_model('model.pkl')
```

### BayesianOptimizer
```python
from src.optimizer import BayesianOptimizer

optimizer = BayesianOptimizer(algorithm='random_forest', n_jobs=-1)
best_params = optimizer.optimize(X_train, y_train, n_trials=100)
best_model = optimizer.get_best_model()
optimizer.save_plots('history.png', 'importance.png')
```

### ModelEvaluator
```python
from src.evaluation import ModelEvaluator

evaluator = ModelEvaluator(class_names=['setosa', 'versicolor', 'virginica'])
accuracy = evaluator.accuracy(y_true, y_pred)
metrics = evaluator.get_all_metrics(y_true, y_pred)
cv_scores = evaluator.cross_val_score(model, X, y, cv=5)
```

---

## Skills Demonstrated

- **Test-Driven Development**: Tests written before implementation
- **Bayesian Optimization**: Efficient hyperparameter search with Optuna
- **Machine Learning**: Multiple classification algorithms
- **Software Engineering**: Modular, documented, testable code
- **Data Visualization**: Matplotlib, Seaborn
- **Hardware Optimization**: CUDA-ready, multi-core parallel processing

---

## Future Improvements

- [ ] Add XGBoost and LightGBM with GPU acceleration
- [ ] Implement SHAP values for model interpretability
- [ ] Add ROC curves and AUC scores
- [ ] Deploy as FastAPI endpoint
- [ ] Add CI/CD pipeline with GitHub Actions

---

## Author

Logan - AI/ML Engineer

## License

MIT License
