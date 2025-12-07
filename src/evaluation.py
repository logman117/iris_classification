"""
Evaluation Module
=================
Provides comprehensive model evaluation metrics and utilities.

Includes accuracy, precision, recall, F1 score, confusion matrix,
and cross-validation functionality.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix as sklearn_confusion_matrix,
    classification_report as sklearn_classification_report
)
from sklearn.model_selection import cross_val_score as sklearn_cross_val_score


class ModelEvaluator:
    """
    Comprehensive model evaluation with multiple metrics.

    Attributes:
        class_names: Names of the classes for reporting
    """

    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Initialize the evaluator.

        Args:
            class_names: Optional list of class names for reports
        """
        self.class_names = class_names or ['class_0', 'class_1', 'class_2']

    def accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate classification accuracy.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            float: Accuracy score between 0 and 1
        """
        self._validate_inputs(y_true, y_pred)
        return float(accuracy_score(y_true, y_pred))

    def precision(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        average: Optional[str] = None
    ) -> np.ndarray:
        """
        Calculate precision for each class.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            average: Averaging strategy (None returns per-class scores)

        Returns:
            np.ndarray: Precision scores for each class
        """
        self._validate_inputs(y_true, y_pred)
        return precision_score(y_true, y_pred, average=average, zero_division=0)

    def recall(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        average: Optional[str] = None
    ) -> np.ndarray:
        """
        Calculate recall for each class.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            average: Averaging strategy (None returns per-class scores)

        Returns:
            np.ndarray: Recall scores for each class
        """
        self._validate_inputs(y_true, y_pred)
        return recall_score(y_true, y_pred, average=average, zero_division=0)

    def f1_score(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        average: Optional[str] = None
    ) -> np.ndarray:
        """
        Calculate F1 score for each class.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            average: Averaging strategy (None returns per-class scores)

        Returns:
            np.ndarray: F1 scores for each class
        """
        self._validate_inputs(y_true, y_pred)
        return f1_score(y_true, y_pred, average=average, zero_division=0)

    def confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> np.ndarray:
        """
        Generate confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            np.ndarray: Confusion matrix of shape (n_classes, n_classes)
        """
        self._validate_inputs(y_true, y_pred)
        return sklearn_confusion_matrix(y_true, y_pred)

    def classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        as_dict: bool = True
    ) -> Union[Dict, str]:
        """
        Generate comprehensive classification report.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            as_dict: Return as dictionary (True) or string (False)

        Returns:
            Classification report as dict or formatted string
        """
        self._validate_inputs(y_true, y_pred)

        report = sklearn_classification_report(
            y_true, y_pred,
            target_names=self.class_names[:len(np.unique(y_true))],
            output_dict=as_dict,
            zero_division=0
        )

        return report

    def cross_val_score(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
        scoring: str = 'accuracy',
        n_jobs: int = -1
    ) -> np.ndarray:
        """
        Perform cross-validation and return scores.

        Args:
            model: Sklearn-compatible model
            X: Feature matrix
            y: Target vector
            cv: Number of cross-validation folds
            scoring: Scoring metric
            n_jobs: Number of parallel jobs (-1 for all cores)

        Returns:
            np.ndarray: Array of scores for each fold
        """
        return sklearn_cross_val_score(
            model, X, y,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs
        )

    def get_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """
        Calculate all evaluation metrics at once.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            dict: Dictionary containing all metrics
        """
        return {
            'accuracy': self.accuracy(y_true, y_pred),
            'precision': self.precision(y_true, y_pred),
            'recall': self.recall(y_true, y_pred),
            'f1': self.f1_score(y_true, y_pred),
            'confusion_matrix': self.confusion_matrix(y_true, y_pred),
            'classification_report': self.classification_report(y_true, y_pred)
        }

    def _validate_inputs(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> None:
        """
        Validate input arrays.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Raises:
            ValueError: If inputs are invalid
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if len(y_true) == 0 or len(y_pred) == 0:
            raise ValueError("Input arrays cannot be empty")

        if len(y_true) != len(y_pred):
            raise ValueError(
                f"Length mismatch: y_true has {len(y_true)} samples, "
                f"y_pred has {len(y_pred)} samples"
            )

    def format_results(
        self,
        metrics: Dict[str, Any],
        include_confusion_matrix: bool = True
    ) -> str:
        """
        Format metrics as a readable string.

        Args:
            metrics: Dictionary of metrics from get_all_metrics
            include_confusion_matrix: Whether to include confusion matrix

        Returns:
            str: Formatted metrics string
        """
        lines = [
            "=" * 50,
            "MODEL EVALUATION RESULTS",
            "=" * 50,
            f"\nAccuracy: {metrics['accuracy']:.4f}",
            f"\nPer-class Precision: {metrics['precision']}",
            f"Per-class Recall: {metrics['recall']}",
            f"Per-class F1: {metrics['f1']}",
        ]

        if include_confusion_matrix:
            lines.append(f"\nConfusion Matrix:\n{metrics['confusion_matrix']}")

        lines.append("=" * 50)
        return "\n".join(lines)
