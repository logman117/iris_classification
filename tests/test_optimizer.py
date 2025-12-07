"""
Test Optimizer Module
=====================
TDD tests for Bayesian hyperparameter optimization.
Tests written FIRST to define expected behavior.
"""

import pytest
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from optimizer import BayesianOptimizer


class TestBayesianOptimizer:
    """Test suite for BayesianOptimizer class."""

    def setup_method(self):
        """Setup test fixtures."""
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
        )
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(X_train)
        self.X_test = scaler.transform(X_test)
        self.y_train = y_train
        self.y_test = y_test

    # ==================== Initialization Tests ====================

    def test_optimizer_initialization(self):
        """Test that optimizer initializes correctly."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        assert optimizer is not None
        assert optimizer.algorithm == 'random_forest'

    def test_optimizer_accepts_different_algorithms(self):
        """Test that optimizer accepts all supported algorithms."""
        algorithms = ['logistic_regression', 'random_forest', 'svm', 'knn', 'decision_tree']
        for algo in algorithms:
            optimizer = BayesianOptimizer(algorithm=algo)
            assert optimizer.algorithm == algo

    def test_optimizer_invalid_algorithm_raises_error(self):
        """Test that invalid algorithm raises ValueError."""
        with pytest.raises(ValueError):
            BayesianOptimizer(algorithm='invalid_algorithm')

    # ==================== Search Space Tests ====================

    def test_get_search_space_returns_dict(self):
        """Test that get_search_space returns a dictionary."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        space = optimizer.get_search_space()
        assert isinstance(space, dict), "Search space should be a dict"

    def test_search_space_has_parameters(self):
        """Test that search space has hyperparameters."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        space = optimizer.get_search_space()
        assert len(space) > 0, "Search space should not be empty"

    def test_random_forest_search_space(self):
        """Test Random Forest has expected hyperparameters."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        space = optimizer.get_search_space()
        expected_params = ['n_estimators', 'max_depth', 'min_samples_split']
        for param in expected_params:
            assert param in space, f"RF should have {param} in search space"

    def test_svm_search_space(self):
        """Test SVM has expected hyperparameters."""
        optimizer = BayesianOptimizer(algorithm='svm')
        space = optimizer.get_search_space()
        expected_params = ['C', 'gamma']
        for param in expected_params:
            assert param in space, f"SVM should have {param} in search space"

    def test_knn_search_space(self):
        """Test KNN has expected hyperparameters."""
        optimizer = BayesianOptimizer(algorithm='knn')
        space = optimizer.get_search_space()
        assert 'n_neighbors' in space, "KNN should have n_neighbors"

    # ==================== Optimization Tests ====================

    def test_optimize_returns_dict(self):
        """Test that optimize returns a dictionary of best params."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        best_params = optimizer.optimize(
            self.X_train, self.y_train,
            n_trials=5  # Small number for testing
        )
        assert isinstance(best_params, dict), "Should return dict of best params"

    def test_optimize_returns_valid_params(self):
        """Test that optimized params are within search space bounds."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        best_params = optimizer.optimize(
            self.X_train, self.y_train,
            n_trials=5
        )
        # Check n_estimators is in valid range
        assert 10 <= best_params.get('n_estimators', 100) <= 500

    def test_optimize_with_cv(self):
        """Test that optimization uses cross-validation."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        best_params = optimizer.optimize(
            self.X_train, self.y_train,
            n_trials=5,
            cv=3
        )
        assert best_params is not None

    def test_optimize_stores_study(self):
        """Test that optimization stores the Optuna study."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        optimizer.optimize(self.X_train, self.y_train, n_trials=5)
        assert optimizer.study is not None, "Study should be stored"

    def test_optimize_tracks_best_score(self):
        """Test that optimization tracks the best score."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        optimizer.optimize(self.X_train, self.y_train, n_trials=5)
        assert hasattr(optimizer, 'best_score'), "Should track best score"
        assert 0 <= optimizer.best_score <= 1, "Best score should be between 0 and 1"

    # ==================== Performance Tests ====================

    def test_optimized_model_achieves_good_accuracy(self):
        """Test that optimized model achieves reasonable accuracy."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        best_params = optimizer.optimize(
            self.X_train, self.y_train,
            n_trials=10
        )
        # Best CV score should be good on Iris
        assert optimizer.best_score >= 0.90, \
            f"Optimized RF should achieve >= 90% CV score, got {optimizer.best_score:.2f}"

    def test_optimization_improves_over_default(self):
        """Test that optimization finds params at least as good as default."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score

        # Default model score
        default_model = RandomForestClassifier(random_state=42)
        default_scores = cross_val_score(default_model, self.X_train, self.y_train, cv=5)
        default_mean = default_scores.mean()

        # Optimized score
        optimizer = BayesianOptimizer(algorithm='random_forest')
        optimizer.optimize(self.X_train, self.y_train, n_trials=15)

        # Should be at least as good (accounting for some variance)
        assert optimizer.best_score >= default_mean - 0.02, \
            f"Optimized ({optimizer.best_score:.3f}) should be >= default ({default_mean:.3f})"

    # ==================== Results Export Tests ====================

    def test_get_optimization_history_returns_dataframe(self):
        """Test that get_optimization_history returns a DataFrame."""
        import pandas as pd
        optimizer = BayesianOptimizer(algorithm='random_forest')
        optimizer.optimize(self.X_train, self.y_train, n_trials=5)
        history = optimizer.get_optimization_history()
        assert isinstance(history, pd.DataFrame), "Should return DataFrame"

    def test_optimization_history_has_trials(self):
        """Test that history has one row per trial."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        n_trials = 5
        optimizer.optimize(self.X_train, self.y_train, n_trials=n_trials)
        history = optimizer.get_optimization_history()
        assert len(history) == n_trials, f"Should have {n_trials} trials in history"

    def test_optimization_history_has_score_column(self):
        """Test that history includes the objective score."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        optimizer.optimize(self.X_train, self.y_train, n_trials=5)
        history = optimizer.get_optimization_history()
        assert 'value' in history.columns or 'score' in history.columns, \
            "History should have score column"

    def test_get_best_model_returns_fitted_model(self):
        """Test that get_best_model returns a fitted sklearn model."""
        optimizer = BayesianOptimizer(algorithm='random_forest')
        optimizer.optimize(self.X_train, self.y_train, n_trials=5)
        best_model = optimizer.get_best_model()

        # Should be able to predict
        predictions = best_model.predict(self.X_test)
        assert len(predictions) == len(self.X_test)


class TestOptimizerVisualization:
    """Test suite for optimization visualization."""

    def setup_method(self):
        """Setup test fixtures."""
        iris = load_iris()
        X_train, _, y_train, _ = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42
        )
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(X_train)
        self.y_train = y_train

        # Run optimization
        self.optimizer = BayesianOptimizer(algorithm='random_forest')
        self.optimizer.optimize(self.X_train, self.y_train, n_trials=10)

    def test_plot_optimization_history_creates_figure(self):
        """Test that plot_optimization_history creates a matplotlib figure."""
        import matplotlib.pyplot as plt
        fig = self.optimizer.plot_optimization_history()
        assert fig is not None, "Should return a figure"
        plt.close(fig)

    def test_plot_param_importances_creates_figure(self):
        """Test that plot_param_importances creates a figure."""
        import matplotlib.pyplot as plt
        fig = self.optimizer.plot_param_importances()
        assert fig is not None, "Should return a figure"
        plt.close(fig)

    def test_save_optimization_plots(self, tmp_path):
        """Test that optimization plots can be saved."""
        history_path = tmp_path / "optimization_history.png"
        importance_path = tmp_path / "param_importance.png"

        self.optimizer.save_plots(
            history_path=str(history_path),
            importance_path=str(importance_path)
        )

        assert history_path.exists(), "History plot should be saved"
        assert importance_path.exists(), "Importance plot should be saved"


class TestOptimizerParallelization:
    """Test suite for parallel optimization using multiple cores."""

    def setup_method(self):
        """Setup test fixtures."""
        iris = load_iris()
        X_train, _, y_train, _ = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42
        )
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(X_train)
        self.y_train = y_train

    def test_optimizer_accepts_n_jobs_parameter(self):
        """Test that optimizer accepts n_jobs for parallel CV."""
        optimizer = BayesianOptimizer(algorithm='random_forest', n_jobs=-1)
        assert optimizer.n_jobs == -1

    def test_parallel_optimization_completes(self):
        """Test that parallel optimization completes successfully."""
        optimizer = BayesianOptimizer(algorithm='random_forest', n_jobs=-1)
        best_params = optimizer.optimize(
            self.X_train, self.y_train,
            n_trials=5
        )
        assert best_params is not None
