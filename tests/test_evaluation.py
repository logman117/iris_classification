"""
Test Evaluation Module
======================
TDD tests for model evaluation metrics and utilities.
Tests written FIRST to define expected behavior.
"""

import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from evaluation import ModelEvaluator


class TestModelEvaluator:
    """Test suite for ModelEvaluator class."""

    def setup_method(self):
        """Setup test fixtures with sample predictions."""
        # Perfect predictions
        self.y_true_perfect = np.array([0, 0, 1, 1, 2, 2])
        self.y_pred_perfect = np.array([0, 0, 1, 1, 2, 2])

        # Imperfect predictions (2 errors)
        self.y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2])
        self.y_pred = np.array([0, 0, 1, 2, 2, 1, 0, 1, 2])  # 2 wrong

        # Class names
        self.class_names = ['setosa', 'versicolor', 'virginica']

        self.evaluator = ModelEvaluator(class_names=self.class_names)

    # ==================== Accuracy Tests ====================

    def test_accuracy_perfect_predictions(self):
        """Test accuracy is 1.0 for perfect predictions."""
        accuracy = self.evaluator.accuracy(self.y_true_perfect, self.y_pred_perfect)
        assert accuracy == 1.0, "Perfect predictions should have accuracy 1.0"

    def test_accuracy_imperfect_predictions(self):
        """Test accuracy calculation for imperfect predictions."""
        accuracy = self.evaluator.accuracy(self.y_true, self.y_pred)
        expected = 7 / 9  # 7 correct out of 9
        assert abs(accuracy - expected) < 0.01, f"Expected {expected:.4f}, got {accuracy:.4f}"

    def test_accuracy_returns_float(self):
        """Test that accuracy returns a float."""
        accuracy = self.evaluator.accuracy(self.y_true, self.y_pred)
        assert isinstance(accuracy, float), "Accuracy should be a float"

    def test_accuracy_in_valid_range(self):
        """Test that accuracy is between 0 and 1."""
        accuracy = self.evaluator.accuracy(self.y_true, self.y_pred)
        assert 0 <= accuracy <= 1, "Accuracy should be between 0 and 1"

    # ==================== Precision/Recall/F1 Tests ====================

    def test_precision_returns_array(self):
        """Test that precision returns an array (one per class)."""
        precision = self.evaluator.precision(self.y_true, self.y_pred)
        assert isinstance(precision, np.ndarray), "Precision should return array"
        assert len(precision) == 3, "Should have precision for 3 classes"

    def test_recall_returns_array(self):
        """Test that recall returns an array (one per class)."""
        recall = self.evaluator.recall(self.y_true, self.y_pred)
        assert isinstance(recall, np.ndarray), "Recall should return array"
        assert len(recall) == 3, "Should have recall for 3 classes"

    def test_f1_score_returns_array(self):
        """Test that F1 score returns an array (one per class)."""
        f1 = self.evaluator.f1_score(self.y_true, self.y_pred)
        assert isinstance(f1, np.ndarray), "F1 should return array"
        assert len(f1) == 3, "Should have F1 for 3 classes"

    def test_precision_perfect_predictions(self):
        """Test precision is 1.0 for all classes with perfect predictions."""
        precision = self.evaluator.precision(self.y_true_perfect, self.y_pred_perfect)
        np.testing.assert_array_equal(
            precision, np.ones(3),
            err_msg="Perfect predictions should have precision 1.0"
        )

    def test_recall_perfect_predictions(self):
        """Test recall is 1.0 for all classes with perfect predictions."""
        recall = self.evaluator.recall(self.y_true_perfect, self.y_pred_perfect)
        np.testing.assert_array_equal(
            recall, np.ones(3),
            err_msg="Perfect predictions should have recall 1.0"
        )

    def test_f1_perfect_predictions(self):
        """Test F1 is 1.0 for all classes with perfect predictions."""
        f1 = self.evaluator.f1_score(self.y_true_perfect, self.y_pred_perfect)
        np.testing.assert_array_equal(
            f1, np.ones(3),
            err_msg="Perfect predictions should have F1 1.0"
        )

    def test_metrics_in_valid_range(self):
        """Test that all metrics are between 0 and 1."""
        precision = self.evaluator.precision(self.y_true, self.y_pred)
        recall = self.evaluator.recall(self.y_true, self.y_pred)
        f1 = self.evaluator.f1_score(self.y_true, self.y_pred)

        for metric_name, metric in [('precision', precision), ('recall', recall), ('f1', f1)]:
            assert np.all(metric >= 0), f"{metric_name} should be >= 0"
            assert np.all(metric <= 1), f"{metric_name} should be <= 1"

    # ==================== Confusion Matrix Tests ====================

    def test_confusion_matrix_returns_2d_array(self):
        """Test that confusion_matrix returns a 2D array."""
        cm = self.evaluator.confusion_matrix(self.y_true, self.y_pred)
        assert isinstance(cm, np.ndarray), "Should return numpy array"
        assert cm.ndim == 2, "Should be 2D array"

    def test_confusion_matrix_correct_shape(self):
        """Test that confusion matrix is (n_classes x n_classes)."""
        cm = self.evaluator.confusion_matrix(self.y_true, self.y_pred)
        assert cm.shape == (3, 3), "Should be 3x3 for 3 classes"

    def test_confusion_matrix_diagonal_perfect(self):
        """Test that perfect predictions have all values on diagonal."""
        cm = self.evaluator.confusion_matrix(self.y_true_perfect, self.y_pred_perfect)
        # Off-diagonal should be zero
        off_diagonal = cm.sum() - np.trace(cm)
        assert off_diagonal == 0, "Perfect predictions should have zero off-diagonal"

    def test_confusion_matrix_sums_to_total(self):
        """Test that confusion matrix sums to total samples."""
        cm = self.evaluator.confusion_matrix(self.y_true, self.y_pred)
        assert cm.sum() == len(self.y_true), "CM should sum to total samples"

    def test_confusion_matrix_row_sums(self):
        """Test that each row sums to actual class count."""
        cm = self.evaluator.confusion_matrix(self.y_true, self.y_pred)
        for i in range(3):
            actual_count = (self.y_true == i).sum()
            assert cm[i].sum() == actual_count, f"Row {i} should sum to {actual_count}"

    # ==================== Classification Report Tests ====================

    def test_classification_report_returns_dict(self):
        """Test that classification_report returns a dictionary."""
        report = self.evaluator.classification_report(self.y_true, self.y_pred)
        assert isinstance(report, dict), "Report should be a dictionary"

    def test_classification_report_has_all_classes(self):
        """Test that report has entry for each class."""
        report = self.evaluator.classification_report(self.y_true, self.y_pred)
        for class_name in self.class_names:
            assert class_name in report, f"Report should have {class_name}"

    def test_classification_report_has_metrics(self):
        """Test that each class has precision, recall, f1-score."""
        report = self.evaluator.classification_report(self.y_true, self.y_pred)
        for class_name in self.class_names:
            assert 'precision' in report[class_name], f"{class_name} should have precision"
            assert 'recall' in report[class_name], f"{class_name} should have recall"
            assert 'f1-score' in report[class_name], f"{class_name} should have f1-score"

    def test_classification_report_has_accuracy(self):
        """Test that report includes overall accuracy."""
        report = self.evaluator.classification_report(self.y_true, self.y_pred)
        assert 'accuracy' in report, "Report should include accuracy"


class TestCrossValidation:
    """Test suite for cross-validation evaluation."""

    def setup_method(self):
        """Setup test fixtures."""
        from sklearn.datasets import load_iris
        iris = load_iris()
        self.X = iris.data
        self.y = iris.target
        self.evaluator = ModelEvaluator()

    def test_cross_val_score_returns_array(self):
        """Test that cross_val_score returns an array of scores."""
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=1000)
        scores = self.evaluator.cross_val_score(model, self.X, self.y, cv=5)
        assert isinstance(scores, np.ndarray), "Should return numpy array"
        assert len(scores) == 5, "Should have 5 scores for cv=5"

    def test_cross_val_score_reasonable_values(self):
        """Test that CV scores are reasonable for iris dataset."""
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=1000)
        scores = self.evaluator.cross_val_score(model, self.X, self.y, cv=5)
        assert np.mean(scores) >= 0.90, "Iris should achieve >= 90% CV accuracy"

    def test_cross_val_score_low_variance(self):
        """Test that CV scores have low variance (stable model)."""
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=1000)
        scores = self.evaluator.cross_val_score(model, self.X, self.y, cv=5)
        assert np.std(scores) < 0.10, "CV scores should be stable (std < 0.10)"


class TestEvaluatorEdgeCases:
    """Test edge cases for evaluation functions."""

    def setup_method(self):
        """Setup evaluator."""
        self.evaluator = ModelEvaluator()

    def test_empty_arrays_handled(self):
        """Test that empty arrays raise appropriate error."""
        with pytest.raises(Exception):
            self.evaluator.accuracy(np.array([]), np.array([]))

    def test_mismatched_lengths_handled(self):
        """Test that mismatched array lengths raise error."""
        with pytest.raises(Exception):
            self.evaluator.accuracy(np.array([0, 1, 2]), np.array([0, 1]))

    def test_binary_classification_works(self):
        """Test that evaluator works with binary classification."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1])
        evaluator = ModelEvaluator(class_names=['class_0', 'class_1'])

        accuracy = evaluator.accuracy(y_true, y_pred)
        assert accuracy == 0.75, "Should handle binary classification"
