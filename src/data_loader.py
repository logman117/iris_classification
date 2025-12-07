"""
Data Loader Module
==================
Handles loading and initial processing of the Iris dataset.

This module provides a clean interface for loading the Iris dataset
with consistent column naming and easy access to features/targets.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from typing import Tuple, List


class IrisDataLoader:
    """
    Loads and provides access to the Iris dataset.

    Attributes:
        _data: Cached DataFrame of the loaded data
        _iris: Raw sklearn Iris dataset object
    """

    def __init__(self):
        """Initialize the data loader."""
        self._data = None
        self._iris = None

    def load_data(self) -> pd.DataFrame:
        """
        Load the Iris dataset into a pandas DataFrame.

        Returns:
            pd.DataFrame: DataFrame with features and species columns.
                Columns: sepal_length, sepal_width, petal_length, petal_width, species, target
        """
        if self._data is None:
            self._iris = load_iris()

            # Create DataFrame with clean column names
            self._data = pd.DataFrame(
                data=self._iris.data,
                columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
            )

            # Add species names and numeric target
            self._data['species'] = pd.Categorical.from_codes(
                self._iris.target,
                self._iris.target_names
            )
            self._data['target'] = self._iris.target

        return self._data.copy()

    def get_features(self) -> np.ndarray:
        """
        Get feature matrix (X).

        Returns:
            np.ndarray: Feature matrix of shape (150, 4)
        """
        if self._iris is None:
            self.load_data()
        return self._iris.data.copy()

    def get_target(self) -> np.ndarray:
        """
        Get target vector (y).

        Returns:
            np.ndarray: Target vector of shape (150,) with values 0, 1, or 2
        """
        if self._iris is None:
            self.load_data()
        return self._iris.target.copy()

    def get_class_names(self) -> List[str]:
        """
        Get the names of the three Iris species.

        Returns:
            List[str]: ['setosa', 'versicolor', 'virginica']
        """
        if self._iris is None:
            self.load_data()
        return list(self._iris.target_names)

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the four features.

        Returns:
            List[str]: Feature names
        """
        return ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

    def get_data_summary(self) -> dict:
        """
        Get a summary of the dataset.

        Returns:
            dict: Summary statistics and metadata
        """
        df = self.load_data()
        return {
            'n_samples': len(df),
            'n_features': 4,
            'n_classes': 3,
            'class_names': self.get_class_names(),
            'feature_names': self.get_feature_names(),
            'class_distribution': df['species'].value_counts().to_dict(),
            'missing_values': df.isnull().sum().sum()
        }
