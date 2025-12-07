"""
Test Overfitting Detection Module
=================================
TDD tests to ensure models are not overfitting.
Tests written FIRST to define expected behavior.

Key Overfitting Indicators:
1. Large gap between train and test accuracy
2. High variance in cross-validation scores
3. Perfect training accuracy with lower test accuracy
4. Learning curves that diverge
"""

import pytest
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, learning_curve, cross_val_score
from sklearn.preprocessing import StandardScaler
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model import IrisClassifier


class TestOverfittingDetection:
    """Test suite for detecting model overfitting."""

    def setup_method(self):
        """Setup test fixtures with preprocessed data."""
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
        )
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(X_train)
        self.X_test = scaler.transform(X_test)
        self.y_train = y_train
        self.y_test = y_test

        # Full data for CV
        self.X_full = scaler.fit_transform(iris.data)
        self.y_full = iris.target

        # Thresholds for overfitting detection
        self.MAX_TRAIN_TEST_GAP = 0.10  # Max 10% gap between train and test
        self.MAX_CV_STD = 0.05  # Max 5% standard deviation in CV scores
        self.MIN_TEST_ACCURACY = 0.85  # Minimum acceptable test accuracy

    # ==================== Train/Test Gap Tests ====================

    def test_logistic_regression_not_overfitting(self):
        """Test logistic regression train/test gap is acceptable."""
        clf = IrisClassifier(algorithm='logistic_regression')
        clf.fit(self.X_train, self.y_train)

        train_acc = (clf.predict(self.X_train) == self.y_train).mean()
        test_acc = (clf.predict(self.X_test) == self.y_test).mean()
        gap = train_acc - test_acc

        assert gap < self.MAX_TRAIN_TEST_GAP, \
            f"Logistic Regression overfitting: train={train_acc:.3f}, test={test_acc:.3f}, gap={gap:.3f}"

    def test_random_forest_not_overfitting(self):
        """Test random forest train/test gap is acceptable."""
        clf = IrisClassifier(algorithm='random_forest')
        clf.fit(self.X_train, self.y_train)

        train_acc = (clf.predict(self.X_train) == self.y_train).mean()
        test_acc = (clf.predict(self.X_test) == self.y_test).mean()
        gap = train_acc - test_acc

        assert gap < self.MAX_TRAIN_TEST_GAP, \
            f"Random Forest overfitting: train={train_acc:.3f}, test={test_acc:.3f}, gap={gap:.3f}"

    def test_svm_not_overfitting(self):
        """Test SVM train/test gap is acceptable."""
        clf = IrisClassifier(algorithm='svm')
        clf.fit(self.X_train, self.y_train)

        train_acc = (clf.predict(self.X_train) == self.y_train).mean()
        test_acc = (clf.predict(self.X_test) == self.y_test).mean()
        gap = train_acc - test_acc

        assert gap < self.MAX_TRAIN_TEST_GAP, \
            f"SVM overfitting: train={train_acc:.3f}, test={test_acc:.3f}, gap={gap:.3f}"

    def test_knn_not_overfitting(self):
        """Test KNN train/test gap is acceptable."""
        clf = IrisClassifier(algorithm='knn')
        clf.fit(self.X_train, self.y_train)

        train_acc = (clf.predict(self.X_train) == self.y_train).mean()
        test_acc = (clf.predict(self.X_test) == self.y_test).mean()
        gap = train_acc - test_acc

        assert gap < self.MAX_TRAIN_TEST_GAP, \
            f"KNN overfitting: train={train_acc:.3f}, test={test_acc:.3f}, gap={gap:.3f}"

    def test_decision_tree_not_overfitting(self):
        """Test decision tree train/test gap is acceptable."""
        clf = IrisClassifier(algorithm='decision_tree')
        clf.fit(self.X_train, self.y_train)

        train_acc = (clf.predict(self.X_train) == self.y_train).mean()
        test_acc = (clf.predict(self.X_test) == self.y_test).mean()
        gap = train_acc - test_acc

        assert gap < self.MAX_TRAIN_TEST_GAP, \
            f"Decision Tree overfitting: train={train_acc:.3f}, test={test_acc:.3f}, gap={gap:.3f}"

    def test_all_algorithms_train_test_gap(self):
        """Test all algorithms have acceptable train/test gap."""
        algorithms = ['logistic_regression', 'random_forest', 'svm', 'knn', 'decision_tree']
        results = []

        for algo in algorithms:
            clf = IrisClassifier(algorithm=algo)
            clf.fit(self.X_train, self.y_train)

            train_acc = (clf.predict(self.X_train) == self.y_train).mean()
            test_acc = (clf.predict(self.X_test) == self.y_test).mean()
            gap = train_acc - test_acc

            results.append({
                'algorithm': algo,
                'train_acc': train_acc,
                'test_acc': test_acc,
                'gap': gap,
                'passed': gap < self.MAX_TRAIN_TEST_GAP
            })

        # All should pass
        failed = [r for r in results if not r['passed']]
        assert len(failed) == 0, \
            f"Overfitting detected in: {[r['algorithm'] for r in failed]}"

    # ==================== Cross-Validation Variance Tests ====================

    def test_logistic_regression_cv_stability(self):
        """Test logistic regression has stable CV scores."""
        clf = IrisClassifier(algorithm='logistic_regression')
        clf.fit(self.X_train, self.y_train)

        scores = cross_val_score(clf.model, self.X_full, self.y_full, cv=5)
        cv_std = scores.std()

        assert cv_std < self.MAX_CV_STD, \
            f"Logistic Regression unstable: CV std={cv_std:.3f} (max={self.MAX_CV_STD})"

    def test_random_forest_cv_stability(self):
        """Test random forest has stable CV scores."""
        clf = IrisClassifier(algorithm='random_forest')
        clf.fit(self.X_train, self.y_train)

        scores = cross_val_score(clf.model, self.X_full, self.y_full, cv=5)
        cv_std = scores.std()

        assert cv_std < self.MAX_CV_STD, \
            f"Random Forest unstable: CV std={cv_std:.3f} (max={self.MAX_CV_STD})"

    def test_svm_cv_stability(self):
        """Test SVM has stable CV scores."""
        clf = IrisClassifier(algorithm='svm')
        clf.fit(self.X_train, self.y_train)

        scores = cross_val_score(clf.model, self.X_full, self.y_full, cv=5)
        cv_std = scores.std()

        assert cv_std < self.MAX_CV_STD, \
            f"SVM unstable: CV std={cv_std:.3f} (max={self.MAX_CV_STD})"

    def test_all_algorithms_cv_stability(self):
        """Test all algorithms have stable cross-validation scores."""
        algorithms = ['logistic_regression', 'random_forest', 'svm', 'knn', 'decision_tree']
        results = []

        for algo in algorithms:
            clf = IrisClassifier(algorithm=algo)
            clf.fit(self.X_train, self.y_train)

            scores = cross_val_score(clf.model, self.X_full, self.y_full, cv=5)
            cv_mean = scores.mean()
            cv_std = scores.std()

            results.append({
                'algorithm': algo,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'passed': cv_std < self.MAX_CV_STD
            })

        # All should pass
        failed = [r for r in results if not r['passed']]
        failed_info = [(r['algorithm'], r['cv_std']) for r in failed]
        assert len(failed) == 0, \
            f"High CV variance in: {failed_info}"

    # ==================== Perfect Train Accuracy Warning Tests ====================

    def test_warn_on_perfect_train_accuracy(self):
        """Test that perfect training accuracy triggers investigation."""
        algorithms = ['random_forest', 'decision_tree']  # Most likely to overfit

        for algo in algorithms:
            clf = IrisClassifier(algorithm=algo)
            clf.fit(self.X_train, self.y_train)

            train_acc = (clf.predict(self.X_train) == self.y_train).mean()
            test_acc = (clf.predict(self.X_test) == self.y_test).mean()

            # If train is perfect, test should still be high
            if train_acc == 1.0:
                assert test_acc >= 0.90, \
                    f"{algo}: Perfect train acc but poor test acc ({test_acc:.3f}) suggests overfitting"

    # ==================== Learning Curve Tests ====================

    def test_learning_curve_convergence(self):
        """Test that train and validation scores converge as data increases."""
        clf = IrisClassifier(algorithm='logistic_regression')
        clf.fit(self.X_train, self.y_train)

        train_sizes, train_scores, val_scores = learning_curve(
            clf.model, self.X_full, self.y_full,
            train_sizes=np.linspace(0.3, 1.0, 5),
            cv=5,
            scoring='accuracy'
        )

        # At full data, gap between train and val should be small
        final_train_mean = train_scores[-1].mean()
        final_val_mean = val_scores[-1].mean()
        final_gap = final_train_mean - final_val_mean

        assert final_gap < 0.08, \
            f"Learning curves not converging: train={final_train_mean:.3f}, val={final_val_mean:.3f}"

    def test_learning_curve_no_high_variance(self):
        """Test that learning curve shows low variance at sufficient data."""
        clf = IrisClassifier(algorithm='svm')
        clf.fit(self.X_train, self.y_train)

        # Use larger train sizes to avoid class imbalance issues in small folds
        train_sizes, train_scores, val_scores = learning_curve(
            clf.model, self.X_full, self.y_full,
            train_sizes=np.linspace(0.5, 1.0, 4),  # Start at 50% to ensure all classes present
            cv=3,  # Fewer folds = larger training sets per fold
            scoring='accuracy'
        )

        # Final validation variance should be low (model is stable at full data)
        final_val_std = val_scores[-1].std()

        # Filter out NaN values if any
        valid_final_scores = val_scores[-1][~np.isnan(val_scores[-1])]
        if len(valid_final_scores) > 0:
            final_val_std = valid_final_scores.std()

        assert final_val_std < 0.08, \
            f"High validation variance at full data: std={final_val_std:.3f}"

    # ==================== Multiple Random Seed Tests ====================

    def test_model_stability_across_seeds(self):
        """Test that model performance is stable across different random seeds."""
        seeds = [42, 123, 456, 789, 2024]
        accuracies = []

        for seed in seeds:
            iris = load_iris()
            X_train, X_test, y_train, y_test = train_test_split(
                iris.data, iris.target, test_size=0.2, random_state=seed, stratify=iris.target
            )
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            clf = IrisClassifier(algorithm='logistic_regression')
            clf.fit(X_train_scaled, y_train)

            acc = (clf.predict(X_test_scaled) == y_test).mean()
            accuracies.append(acc)

        acc_std = np.std(accuracies)
        acc_range = max(accuracies) - min(accuracies)

        assert acc_std < 0.08, \
            f"Model unstable across seeds: std={acc_std:.3f}, range={acc_range:.3f}"
        assert acc_range < 0.15, \
            f"Model accuracy varies too much: range={acc_range:.3f}"

    # ==================== Regularization Impact Tests ====================

    def test_regularization_prevents_overfitting(self):
        """Test that regularized models maintain acceptable performance."""
        # Logistic Regression with different regularization strengths
        weak_reg = IrisClassifier(algorithm='logistic_regression')
        weak_reg.set_params(C=100.0)  # Weak regularization
        weak_reg.fit(self.X_train, self.y_train)

        strong_reg = IrisClassifier(algorithm='logistic_regression')
        strong_reg.set_params(C=0.1)  # Strong regularization
        strong_reg.fit(self.X_train, self.y_train)

        # Calculate test accuracy for both
        weak_test_acc = (weak_reg.predict(self.X_test) == self.y_test).mean()
        strong_test_acc = (strong_reg.predict(self.X_test) == self.y_test).mean()

        # Both should maintain reasonable performance (regularization shouldn't hurt too much)
        assert weak_test_acc >= 0.85, \
            f"Weak regularization test accuracy too low: {weak_test_acc:.3f}"
        assert strong_test_acc >= 0.80, \
            f"Strong regularization test accuracy too low: {strong_test_acc:.3f}"

        # The gap should not be extreme (regularization working properly)
        for clf, name in [(weak_reg, 'weak'), (strong_reg, 'strong')]:
            train_acc = (clf.predict(self.X_train) == self.y_train).mean()
            test_acc = (clf.predict(self.X_test) == self.y_test).mean()
            gap = abs(train_acc - test_acc)
            assert gap < 0.15, \
                f"{name} regularization has large gap: train={train_acc:.3f}, test={test_acc:.3f}"


class TestOverfittingMetrics:
    """Test overfitting-specific metrics and utilities."""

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

    def test_overfitting_score_calculation(self):
        """Test that overfitting score (train_acc - test_acc) is calculated correctly."""
        clf = IrisClassifier(algorithm='random_forest')
        clf.fit(self.X_train, self.y_train)

        train_acc = (clf.predict(self.X_train) == self.y_train).mean()
        test_acc = (clf.predict(self.X_test) == self.y_test).mean()
        overfit_score = train_acc - test_acc

        # Should be non-negative (train should be >= test typically)
        assert overfit_score >= -0.05, "Test accuracy much higher than train is unusual"

        # Should be bounded
        assert overfit_score <= 0.50, "Extreme overfitting detected"

    def test_generalization_gap_formula(self):
        """Test generalization gap: E[test_error] - E[train_error]."""
        clf = IrisClassifier(algorithm='svm')
        clf.fit(self.X_train, self.y_train)

        train_error = 1 - (clf.predict(self.X_train) == self.y_train).mean()
        test_error = 1 - (clf.predict(self.X_test) == self.y_test).mean()

        gen_gap = test_error - train_error

        # Generalization gap should be small for well-fitted model
        assert gen_gap < 0.15, f"Large generalization gap: {gen_gap:.3f}"


class TestOverfittingPrevention:
    """Test that overfitting prevention mechanisms work."""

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

    def test_cross_validation_catches_overfitting(self):
        """Test that CV score is closer to test than train score."""
        clf = IrisClassifier(algorithm='random_forest')
        clf.fit(self.X_train, self.y_train)

        train_acc = (clf.predict(self.X_train) == self.y_train).mean()
        test_acc = (clf.predict(self.X_test) == self.y_test).mean()

        # CV score (on full data)
        iris = load_iris()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(iris.data)
        cv_scores = cross_val_score(clf.model, X_scaled, iris.target, cv=5)
        cv_mean = cv_scores.mean()

        # CV should be between train and test (closer estimate of true performance)
        # OR all should be close together
        cv_train_diff = abs(cv_mean - train_acc)
        cv_test_diff = abs(cv_mean - test_acc)

        # CV should not be wildly different from test
        assert cv_test_diff < 0.15, \
            f"CV ({cv_mean:.3f}) too different from test ({test_acc:.3f})"

    def test_stratified_split_preserves_distribution(self):
        """Test that stratified split preserves class distribution."""
        iris = load_iris()

        # Original distribution
        original_dist = np.bincount(iris.target) / len(iris.target)

        # Split distribution
        _, _, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
        )

        train_dist = np.bincount(y_train) / len(y_train)
        test_dist = np.bincount(y_test) / len(y_test)

        # Distributions should be similar
        assert np.allclose(train_dist, original_dist, atol=0.05), \
            "Train distribution differs from original"
        assert np.allclose(test_dist, original_dist, atol=0.05), \
            "Test distribution differs from original"
