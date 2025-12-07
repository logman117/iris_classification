"""
Preprocessing Module
====================
Handles data preprocessing including train/test splitting and feature scaling.

This module provides utilities for preparing data for machine learning models,
following best practices to prevent data leakage.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional


class IrisPreprocessor:
    """
    Preprocessor for Iris dataset with scaling and splitting utilities.

    Attributes:
        scaler: StandardScaler instance for feature normalization
        _is_fitted: Flag indicating if scaler has been fitted
    """

    def __init__(self):
        """Initialize the preprocessor with a StandardScaler."""
        self.scaler = StandardScaler()
        self._is_fitted = False

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        random_state: Optional[int] = 42,
        stratify: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into training and test sets.

        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Target vector of shape (n_samples,)
            test_size: Proportion of data for test set (default: 0.2)
            random_state: Random seed for reproducibility (default: 42)
            stratify: Whether to maintain class proportions (default: True)

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        stratify_param = y if stratify else None

        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_param
        )

    def fit(self, X: np.ndarray) -> 'IrisPreprocessor':
        """
        Fit the scaler on training data.

        Args:
            X: Training feature matrix

        Returns:
            self: Returns the preprocessor instance
        """
        self.scaler.fit(X)
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform features using the fitted scaler.

        Args:
            X: Feature matrix to transform

        Returns:
            np.ndarray: Scaled feature matrix

        Raises:
            RuntimeError: If scaler has not been fitted
        """
        if not self._is_fitted:
            raise RuntimeError(
                "Preprocessor has not been fitted. Call fit() or fit_transform() first."
            )
        return self.scaler.transform(X)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the scaler and transform features in one step.

        Args:
            X: Feature matrix to fit and transform

        Returns:
            np.ndarray: Scaled feature matrix
        """
        self._is_fitted = True
        return self.scaler.fit_transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Reverse the scaling transformation.

        Args:
            X_scaled: Scaled feature matrix

        Returns:
            np.ndarray: Original scale feature matrix

        Raises:
            RuntimeError: If scaler has not been fitted
        """
        if not self._is_fitted:
            raise RuntimeError(
                "Preprocessor has not been fitted. Call fit() or fit_transform() first."
            )
        return self.scaler.inverse_transform(X_scaled)

    def get_scaler_params(self) -> dict:
        """
        Get the fitted scaler parameters.

        Returns:
            dict: Dictionary with 'mean' and 'scale' arrays

        Raises:
            RuntimeError: If scaler has not been fitted
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor has not been fitted.")

        return {
            'mean': self.scaler.mean_,
            'scale': self.scaler.scale_,
            'var': self.scaler.var_
        }

    @property
    def is_fitted(self) -> bool:
        """Check if the preprocessor has been fitted."""
        return self._is_fitted
