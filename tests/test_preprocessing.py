"""
Test Preprocessing Module
=========================
TDD tests for the Iris data preprocessing functionality.
Tests written FIRST to define expected behavior.
"""

import pytest
import numpy as np
from sklearn.datasets import load_iris
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import IrisPreprocessor


class TestIrisPreprocessor:
    """Test suite for IrisPreprocessor class."""

    def setup_method(self):
        """Setup test fixtures."""
        iris = load_iris()
        self.X = iris.data
        self.y = iris.target
        self.preprocessor = IrisPreprocessor()

    # ==================== Train/Test Split Tests ====================

    def test_split_data_returns_four_arrays(self):
        """Test that split_data returns X_train, X_test, y_train, y_test."""
        result = self.preprocessor.split_data(self.X, self.y)
        assert len(result) == 4, "split_data should return 4 arrays"

    def test_split_data_correct_proportions(self):
        """Test that default split is 80/20."""
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(self.X, self.y)
        total = len(self.X)
        assert len(X_train) == int(total * 0.8), "Training set should be 80%"
        assert len(X_test) == int(total * 0.2), "Test set should be 20%"

    def test_split_data_custom_ratio(self):
        """Test that custom test_size works correctly."""
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(
            self.X, self.y, test_size=0.3
        )
        total = len(self.X)
        expected_test = int(total * 0.3)
        assert abs(len(X_test) - expected_test) <= 1, "Test set should be ~30%"

    def test_split_data_stratified(self):
        """Test that split maintains class distribution (stratified)."""
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(
            self.X, self.y, stratify=True
        )
        # Check class proportions are similar in train and test
        train_proportions = np.bincount(y_train) / len(y_train)
        test_proportions = np.bincount(y_test) / len(y_test)
        np.testing.assert_array_almost_equal(
            train_proportions, test_proportions, decimal=1,
            err_msg="Stratified split should maintain class proportions"
        )

    def test_split_data_reproducible(self):
        """Test that random_state produces reproducible splits."""
        split1 = self.preprocessor.split_data(self.X, self.y, random_state=42)
        split2 = self.preprocessor.split_data(self.X, self.y, random_state=42)
        np.testing.assert_array_equal(split1[0], split2[0], "Same seed should give same split")

    def test_split_data_different_seeds_different_splits(self):
        """Test that different seeds produce different splits."""
        split1 = self.preprocessor.split_data(self.X, self.y, random_state=42)
        split2 = self.preprocessor.split_data(self.X, self.y, random_state=123)
        assert not np.array_equal(split1[0], split2[0]), "Different seeds should give different splits"

    # ==================== Scaling Tests ====================

    def test_scale_features_returns_array(self):
        """Test that scale_features returns a numpy array."""
        X_scaled = self.preprocessor.fit_transform(self.X)
        assert isinstance(X_scaled, np.ndarray), "Should return numpy array"

    def test_scale_features_same_shape(self):
        """Test that scaling preserves shape."""
        X_scaled = self.preprocessor.fit_transform(self.X)
        assert X_scaled.shape == self.X.shape, "Scaling should preserve shape"

    def test_scale_features_zero_mean(self):
        """Test that scaled features have approximately zero mean."""
        X_scaled = self.preprocessor.fit_transform(self.X)
        means = X_scaled.mean(axis=0)
        np.testing.assert_array_almost_equal(
            means, np.zeros(4), decimal=10,
            err_msg="Scaled features should have zero mean"
        )

    def test_scale_features_unit_variance(self):
        """Test that scaled features have approximately unit variance."""
        X_scaled = self.preprocessor.fit_transform(self.X)
        stds = X_scaled.std(axis=0)
        np.testing.assert_array_almost_equal(
            stds, np.ones(4), decimal=10,
            err_msg="Scaled features should have unit variance"
        )

    def test_transform_uses_fitted_params(self):
        """Test that transform uses parameters from fit."""
        X_train, X_test, _, _ = self.preprocessor.split_data(self.X, self.y)

        # Fit on training data
        X_train_scaled = self.preprocessor.fit_transform(X_train)

        # Transform test data using fitted params
        X_test_scaled = self.preprocessor.transform(X_test)

        # Test data should NOT have exactly zero mean (uses train params)
        test_means = X_test_scaled.mean(axis=0)
        # Means should be close to zero but not exactly zero
        assert not np.allclose(test_means, 0, atol=1e-10), \
            "Test transform should use train parameters, not refit"

    def test_transform_without_fit_raises_error(self):
        """Test that transform without fit raises an error."""
        fresh_preprocessor = IrisPreprocessor()
        with pytest.raises(Exception):  # Could be ValueError, RuntimeError, etc.
            fresh_preprocessor.transform(self.X)

    # ==================== Edge Cases ====================

    def test_scale_single_sample(self):
        """Test scaling works with single sample (for prediction)."""
        self.preprocessor.fit_transform(self.X)
        single_sample = self.X[0:1]  # Shape (1, 4)
        scaled = self.preprocessor.transform(single_sample)
        assert scaled.shape == (1, 4), "Single sample scaling should preserve shape"

    def test_scale_handles_zero_variance_gracefully(self):
        """Test that scaler handles constant features gracefully."""
        # Create data with one constant column
        X_constant = self.X.copy()
        X_constant[:, 0] = 5.0  # Make first column constant

        # Should not raise an error
        preprocessor = IrisPreprocessor()
        X_scaled = preprocessor.fit_transform(X_constant)

        # Constant column should be all zeros after scaling
        assert np.allclose(X_scaled[:, 0], 0) or np.all(np.isfinite(X_scaled[:, 0])), \
            "Should handle constant columns gracefully"


class TestPreprocessorPipeline:
    """Test suite for full preprocessing pipeline."""

    def setup_method(self):
        """Setup test fixtures."""
        iris = load_iris()
        self.X = iris.data
        self.y = iris.target
        self.preprocessor = IrisPreprocessor()

    def test_full_pipeline_split_then_scale(self):
        """Test complete pipeline: split then scale."""
        # Split
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(
            self.X, self.y, test_size=0.2, random_state=42
        )

        # Scale
        X_train_scaled = self.preprocessor.fit_transform(X_train)
        X_test_scaled = self.preprocessor.transform(X_test)

        # Verify shapes
        assert X_train_scaled.shape[0] == len(y_train)
        assert X_test_scaled.shape[0] == len(y_test)

        # Verify scaling on train
        np.testing.assert_array_almost_equal(
            X_train_scaled.mean(axis=0), np.zeros(4), decimal=10
        )

    def test_no_data_leakage(self):
        """Test that there's no data leakage from test to train."""
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(
            self.X, self.y, test_size=0.2, random_state=42
        )

        # Get indices
        train_rows = set(map(tuple, X_train.tolist()))
        test_rows = set(map(tuple, X_test.tolist()))

        # Check no overlap (accounting for potential duplicates in original)
        overlap = train_rows.intersection(test_rows)
        # Iris has some duplicate/near-duplicate rows
        assert len(overlap) <= 3, "Train and test should have minimal overlap"
