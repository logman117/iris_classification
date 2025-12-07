"""
Test Data Loading Module
========================
TDD tests for the Iris data loading functionality.
Tests written FIRST to define expected behavior.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import IrisDataLoader


class TestIrisDataLoader:
    """Test suite for IrisDataLoader class."""

    def setup_method(self):
        """Setup test fixtures."""
        self.loader = IrisDataLoader()

    # ==================== Data Loading Tests ====================

    def test_load_data_returns_dataframe(self):
        """Test that load_data returns a pandas DataFrame."""
        df = self.loader.load_data()
        assert isinstance(df, pd.DataFrame), "load_data should return a DataFrame"

    def test_load_data_has_correct_shape(self):
        """Test that loaded data has 150 samples and correct columns."""
        df = self.loader.load_data()
        assert df.shape[0] == 150, "Iris dataset should have 150 samples"
        assert df.shape[1] >= 5, "Should have at least 5 columns (4 features + target)"

    def test_load_data_has_required_columns(self):
        """Test that DataFrame has all required feature columns."""
        df = self.loader.load_data()
        required_columns = [
            'sepal_length', 'sepal_width',
            'petal_length', 'petal_width',
            'species'
        ]
        for col in required_columns:
            assert col in df.columns, f"Missing required column: {col}"

    def test_load_data_no_missing_values(self):
        """Test that loaded data has no missing values."""
        df = self.loader.load_data()
        assert df.isnull().sum().sum() == 0, "Data should have no missing values"

    def test_load_data_correct_dtypes(self):
        """Test that numeric columns have correct data types."""
        df = self.loader.load_data()
        numeric_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
        for col in numeric_cols:
            assert np.issubdtype(df[col].dtype, np.number), f"{col} should be numeric"

    # ==================== Feature/Target Split Tests ====================

    def test_get_features_returns_numpy_array(self):
        """Test that get_features returns a numpy array."""
        X = self.loader.get_features()
        assert isinstance(X, np.ndarray), "get_features should return numpy array"

    def test_get_features_correct_shape(self):
        """Test that features have shape (150, 4)."""
        X = self.loader.get_features()
        assert X.shape == (150, 4), "Features should be shape (150, 4)"

    def test_get_target_returns_numpy_array(self):
        """Test that get_target returns a numpy array."""
        y = self.loader.get_target()
        assert isinstance(y, np.ndarray), "get_target should return numpy array"

    def test_get_target_correct_shape(self):
        """Test that target has 150 samples."""
        y = self.loader.get_target()
        assert y.shape == (150,), "Target should have 150 samples"

    def test_get_target_has_three_classes(self):
        """Test that target has exactly 3 unique classes."""
        y = self.loader.get_target()
        unique_classes = np.unique(y)
        assert len(unique_classes) == 3, "Should have exactly 3 classes"

    def test_get_target_balanced_classes(self):
        """Test that each class has 50 samples (balanced dataset)."""
        y = self.loader.get_target()
        unique, counts = np.unique(y, return_counts=True)
        for count in counts:
            assert count == 50, "Each class should have exactly 50 samples"

    # ==================== Class Names Tests ====================

    def test_get_class_names_returns_list(self):
        """Test that get_class_names returns a list."""
        names = self.loader.get_class_names()
        assert isinstance(names, (list, np.ndarray)), "Should return list or array"

    def test_get_class_names_has_three_names(self):
        """Test that there are exactly 3 class names."""
        names = self.loader.get_class_names()
        assert len(names) == 3, "Should have 3 class names"

    def test_get_class_names_correct_species(self):
        """Test that class names are the correct Iris species."""
        names = self.loader.get_class_names()
        expected = {'setosa', 'versicolor', 'virginica'}
        actual = set(names)
        assert actual == expected, f"Expected {expected}, got {actual}"

    # ==================== Feature Names Tests ====================

    def test_get_feature_names_returns_list(self):
        """Test that get_feature_names returns a list."""
        names = self.loader.get_feature_names()
        assert isinstance(names, (list, np.ndarray)), "Should return list or array"

    def test_get_feature_names_has_four_names(self):
        """Test that there are exactly 4 feature names."""
        names = self.loader.get_feature_names()
        assert len(names) == 4, "Should have 4 feature names"

    # ==================== Edge Cases ====================

    def test_multiple_loads_return_same_data(self):
        """Test that multiple calls return consistent data."""
        df1 = self.loader.load_data()
        df2 = self.loader.load_data()
        pd.testing.assert_frame_equal(df1, df2)

    def test_features_and_target_align(self):
        """Test that features and target have same number of samples."""
        X = self.loader.get_features()
        y = self.loader.get_target()
        assert X.shape[0] == y.shape[0], "Features and target must have same samples"


class TestDataStatistics:
    """Test suite for data statistics and validation."""

    def setup_method(self):
        """Setup test fixtures."""
        self.loader = IrisDataLoader()
        self.df = self.loader.load_data()

    def test_sepal_length_range(self):
        """Test that sepal length values are in expected range."""
        assert self.df['sepal_length'].min() >= 4.0, "Min sepal length should be >= 4.0"
        assert self.df['sepal_length'].max() <= 8.0, "Max sepal length should be <= 8.0"

    def test_sepal_width_range(self):
        """Test that sepal width values are in expected range."""
        assert self.df['sepal_width'].min() >= 2.0, "Min sepal width should be >= 2.0"
        assert self.df['sepal_width'].max() <= 4.5, "Max sepal width should be <= 4.5"

    def test_petal_length_range(self):
        """Test that petal length values are in expected range."""
        assert self.df['petal_length'].min() >= 1.0, "Min petal length should be >= 1.0"
        assert self.df['petal_length'].max() <= 7.0, "Max petal length should be <= 7.0"

    def test_petal_width_range(self):
        """Test that petal width values are in expected range."""
        assert self.df['petal_width'].min() >= 0.1, "Min petal width should be >= 0.1"
        assert self.df['petal_width'].max() <= 2.6, "Max petal width should be <= 2.6"

    def test_no_duplicate_rows(self):
        """Test that there are no completely duplicate rows."""
        # Note: Iris has a few near-duplicates but checking for exact duplicates
        duplicates = self.df.duplicated().sum()
        # Allow up to 3 duplicates (known in iris dataset)
        assert duplicates <= 3, f"Too many duplicate rows: {duplicates}"
