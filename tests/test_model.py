"""
Test Model Module
=================
TDD tests for the Iris classification models.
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

from model import IrisClassifier


class TestIrisClassifier:
    """Test suite for IrisClassifier class."""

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
        self.classifier = IrisClassifier()

    # ==================== Model Training Tests ====================

    def test_fit_returns_self(self):
        """Test that fit returns the classifier instance."""
        result = self.classifier.fit(self.X_train, self.y_train)
        assert result is self.classifier, "fit should return self"

    def test_fit_creates_model(self):
        """Test that fit creates a trained model."""
        self.classifier.fit(self.X_train, self.y_train)
        assert self.classifier.model is not None, "Model should be created after fit"

    def test_fit_with_different_algorithms(self):
        """Test that different algorithms can be specified."""
        algorithms = ['logistic_regression', 'random_forest', 'svm', 'knn', 'decision_tree']
        for algo in algorithms:
            clf = IrisClassifier(algorithm=algo)
            clf.fit(self.X_train, self.y_train)
            assert clf.model is not None, f"{algo} should create a model"

    def test_fit_invalid_algorithm_raises_error(self):
        """Test that invalid algorithm raises ValueError."""
        with pytest.raises(ValueError):
            clf = IrisClassifier(algorithm='invalid_algo')

    # ==================== Prediction Tests ====================

    def test_predict_returns_array(self):
        """Test that predict returns a numpy array."""
        self.classifier.fit(self.X_train, self.y_train)
        predictions = self.classifier.predict(self.X_test)
        assert isinstance(predictions, np.ndarray), "predict should return numpy array"

    def test_predict_correct_shape(self):
        """Test that predictions have correct shape."""
        self.classifier.fit(self.X_train, self.y_train)
        predictions = self.classifier.predict(self.X_test)
        assert predictions.shape == (len(self.X_test),), "Predictions should match test size"

    def test_predict_valid_classes(self):
        """Test that predictions are valid class labels (0, 1, or 2)."""
        self.classifier.fit(self.X_train, self.y_train)
        predictions = self.classifier.predict(self.X_test)
        assert all(p in [0, 1, 2] for p in predictions), "Predictions should be 0, 1, or 2"

    def test_predict_without_fit_raises_error(self):
        """Test that predict without fit raises an error."""
        with pytest.raises(Exception):
            self.classifier.predict(self.X_test)

    def test_predict_single_sample(self):
        """Test prediction on a single sample."""
        self.classifier.fit(self.X_train, self.y_train)
        single_sample = self.X_test[0:1]
        prediction = self.classifier.predict(single_sample)
        assert len(prediction) == 1, "Should predict single sample"

    # ==================== Probability Prediction Tests ====================

    def test_predict_proba_returns_array(self):
        """Test that predict_proba returns a numpy array."""
        self.classifier.fit(self.X_train, self.y_train)
        probas = self.classifier.predict_proba(self.X_test)
        assert isinstance(probas, np.ndarray), "predict_proba should return numpy array"

    def test_predict_proba_correct_shape(self):
        """Test that probabilities have shape (n_samples, n_classes)."""
        self.classifier.fit(self.X_train, self.y_train)
        probas = self.classifier.predict_proba(self.X_test)
        assert probas.shape == (len(self.X_test), 3), "Should have probas for 3 classes"

    def test_predict_proba_sums_to_one(self):
        """Test that probabilities sum to 1 for each sample."""
        self.classifier.fit(self.X_train, self.y_train)
        probas = self.classifier.predict_proba(self.X_test)
        row_sums = probas.sum(axis=1)
        np.testing.assert_array_almost_equal(
            row_sums, np.ones(len(self.X_test)),
            err_msg="Probabilities should sum to 1"
        )

    def test_predict_proba_in_valid_range(self):
        """Test that all probabilities are between 0 and 1."""
        self.classifier.fit(self.X_train, self.y_train)
        probas = self.classifier.predict_proba(self.X_test)
        assert np.all(probas >= 0), "Probabilities should be >= 0"
        assert np.all(probas <= 1), "Probabilities should be <= 1"

    # ==================== Model Performance Tests ====================

    def test_accuracy_above_threshold(self):
        """Test that model achieves minimum accuracy threshold."""
        self.classifier.fit(self.X_train, self.y_train)
        predictions = self.classifier.predict(self.X_test)
        accuracy = (predictions == self.y_test).mean()
        assert accuracy >= 0.85, f"Accuracy {accuracy:.2f} should be >= 0.85"

    def test_all_algorithms_achieve_minimum_accuracy(self):
        """Test that all supported algorithms achieve minimum accuracy."""
        algorithms = ['logistic_regression', 'random_forest', 'svm', 'knn', 'decision_tree']
        min_accuracy = 0.80  # Minimum threshold

        for algo in algorithms:
            clf = IrisClassifier(algorithm=algo)
            clf.fit(self.X_train, self.y_train)
            predictions = clf.predict(self.X_test)
            accuracy = (predictions == self.y_test).mean()
            assert accuracy >= min_accuracy, \
                f"{algo} accuracy {accuracy:.2f} should be >= {min_accuracy}"

    def test_model_not_overfitting(self):
        """Test that train accuracy and test accuracy are similar (not overfitting)."""
        self.classifier.fit(self.X_train, self.y_train)

        train_pred = self.classifier.predict(self.X_train)
        test_pred = self.classifier.predict(self.X_test)

        train_acc = (train_pred == self.y_train).mean()
        test_acc = (test_pred == self.y_test).mean()

        # Gap should not be too large
        assert train_acc - test_acc < 0.15, \
            f"Overfitting detected: train={train_acc:.2f}, test={test_acc:.2f}"


class TestModelHyperparameters:
    """Test suite for model hyperparameter handling."""

    def setup_method(self):
        """Setup test fixtures."""
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42
        )
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(X_train)
        self.X_test = scaler.transform(X_test)
        self.y_train = y_train
        self.y_test = y_test

    def test_custom_hyperparameters_accepted(self):
        """Test that custom hyperparameters are accepted."""
        params = {'n_estimators': 50, 'max_depth': 5}
        clf = IrisClassifier(algorithm='random_forest', **params)
        clf.fit(self.X_train, self.y_train)
        # Should not raise an error
        assert clf.model is not None

    def test_get_params_returns_dict(self):
        """Test that get_params returns model parameters."""
        clf = IrisClassifier(algorithm='random_forest')
        clf.fit(self.X_train, self.y_train)
        params = clf.get_params()
        assert isinstance(params, dict), "get_params should return dict"

    def test_set_params_updates_model(self):
        """Test that set_params updates hyperparameters."""
        clf = IrisClassifier(algorithm='random_forest')
        clf.set_params(n_estimators=200)
        clf.fit(self.X_train, self.y_train)
        # Verify the model was created with new params
        assert clf.model is not None


class TestModelPersistence:
    """Test suite for model save/load functionality."""

    def setup_method(self):
        """Setup test fixtures."""
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42
        )
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(X_train)
        self.X_test = scaler.transform(X_test)
        self.y_train = y_train
        self.y_test = y_test

    def test_save_model_creates_file(self, tmp_path):
        """Test that save_model creates a file."""
        clf = IrisClassifier()
        clf.fit(self.X_train, self.y_train)

        filepath = tmp_path / "model.pkl"
        clf.save_model(str(filepath))

        assert filepath.exists(), "Model file should be created"

    def test_load_model_restores_predictions(self, tmp_path):
        """Test that loaded model produces same predictions."""
        clf = IrisClassifier()
        clf.fit(self.X_train, self.y_train)
        original_preds = clf.predict(self.X_test)

        # Save and load
        filepath = tmp_path / "model.pkl"
        clf.save_model(str(filepath))

        new_clf = IrisClassifier()
        new_clf.load_model(str(filepath))
        loaded_preds = new_clf.predict(self.X_test)

        np.testing.assert_array_equal(
            original_preds, loaded_preds,
            err_msg="Loaded model should produce same predictions"
        )
