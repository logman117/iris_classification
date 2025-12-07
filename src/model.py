"""
Model Module
============
Implements various classification models for Iris dataset.

Supports multiple algorithms with a unified interface for training,
prediction, and model persistence.
"""

import numpy as np
import joblib
from typing import Optional, Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


# Supported algorithms and their default configurations
SUPPORTED_ALGORITHMS = {
    'logistic_regression': LogisticRegression,
    'decision_tree': DecisionTreeClassifier,
    'knn': KNeighborsClassifier,
    'random_forest': RandomForestClassifier,
    'svm': SVC
}

DEFAULT_PARAMS = {
    'logistic_regression': {'max_iter': 1000, 'random_state': 42},
    'decision_tree': {'random_state': 42},
    'knn': {'n_neighbors': 5},
    'random_forest': {'n_estimators': 100, 'random_state': 42},
    'svm': {'kernel': 'rbf', 'probability': True, 'random_state': 42}
}


class IrisClassifier:
    """
    Unified classifier for Iris dataset supporting multiple algorithms.

    Attributes:
        algorithm: Name of the classification algorithm
        model: The underlying sklearn model instance
        params: Hyperparameters for the model
    """

    def __init__(self, algorithm: str = 'random_forest', **kwargs):
        """
        Initialize the classifier.

        Args:
            algorithm: One of 'logistic_regression', 'decision_tree', 'knn',
                      'random_forest', or 'svm'
            **kwargs: Additional hyperparameters to pass to the model

        Raises:
            ValueError: If algorithm is not supported
        """
        if algorithm not in SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"Algorithm '{algorithm}' not supported. "
                f"Choose from: {list(SUPPORTED_ALGORITHMS.keys())}"
            )

        self.algorithm = algorithm
        self.model = None
        self._is_fitted = False

        # Merge default params with user-provided params
        self.params = DEFAULT_PARAMS.get(algorithm, {}).copy()
        self.params.update(kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'IrisClassifier':
        """
        Train the classifier on the provided data.

        Args:
            X: Training feature matrix of shape (n_samples, n_features)
            y: Target vector of shape (n_samples,)

        Returns:
            self: Returns the classifier instance
        """
        # Create model instance with parameters
        model_class = SUPPORTED_ALGORITHMS[self.algorithm]
        self.model = model_class(**self.params)

        # Fit the model
        self.model.fit(X, y)
        self._is_fitted = True

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples.

        Args:
            X: Feature matrix of shape (n_samples, n_features)

        Returns:
            np.ndarray: Predicted class labels

        Raises:
            RuntimeError: If model has not been fitted
        """
        self._check_is_fitted()
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for samples.

        Args:
            X: Feature matrix of shape (n_samples, n_features)

        Returns:
            np.ndarray: Class probabilities of shape (n_samples, n_classes)

        Raises:
            RuntimeError: If model has not been fitted
        """
        self._check_is_fitted()
        return self.model.predict_proba(X)

    def get_params(self) -> Dict[str, Any]:
        """
        Get the model's hyperparameters.

        Returns:
            dict: Dictionary of hyperparameters
        """
        if self.model is not None:
            return self.model.get_params()
        return self.params

    def set_params(self, **params) -> 'IrisClassifier':
        """
        Set hyperparameters for the model.

        Args:
            **params: Hyperparameters to set

        Returns:
            self: Returns the classifier instance
        """
        self.params.update(params)
        return self

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.

        Args:
            filepath: Path to save the model

        Raises:
            RuntimeError: If model has not been fitted
        """
        self._check_is_fitted()
        joblib.dump({
            'model': self.model,
            'algorithm': self.algorithm,
            'params': self.params
        }, filepath)

    def load_model(self, filepath: str) -> 'IrisClassifier':
        """
        Load a trained model from disk.

        Args:
            filepath: Path to the saved model

        Returns:
            self: Returns the classifier instance
        """
        data = joblib.load(filepath)
        self.model = data['model']
        self.algorithm = data['algorithm']
        self.params = data['params']
        self._is_fitted = True
        return self

    def _check_is_fitted(self) -> None:
        """
        Check if the model has been fitted.

        Raises:
            RuntimeError: If model has not been fitted
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError(
                "Model has not been fitted. Call fit() first."
            )

    @property
    def is_fitted(self) -> bool:
        """Check if the model has been fitted."""
        return self._is_fitted

    def __repr__(self) -> str:
        """String representation of the classifier."""
        status = "fitted" if self._is_fitted else "not fitted"
        return f"IrisClassifier(algorithm='{self.algorithm}', status='{status}')"
