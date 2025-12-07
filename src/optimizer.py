"""
Bayesian Optimizer Module
=========================
Implements Bayesian hyperparameter optimization using Optuna.

This module provides intelligent hyperparameter search that is more
efficient than grid search by using probabilistic models to guide
the search process.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any, Optional, Callable
import optuna
from optuna.visualization import plot_optimization_history, plot_param_importances
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import warnings

# Suppress Optuna's verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


# Search spaces for each algorithm
SEARCH_SPACES = {
    'logistic_regression': {
        'C': ('log_uniform', 0.001, 100),
        'solver': ('categorical', ['lbfgs', 'liblinear', 'saga']),
        'max_iter': ('int', 100, 2000)
    },
    'decision_tree': {
        'max_depth': ('int', 1, 20),
        'min_samples_split': ('int', 2, 20),
        'min_samples_leaf': ('int', 1, 10),
        'criterion': ('categorical', ['gini', 'entropy'])
    },
    'knn': {
        'n_neighbors': ('int', 1, 30),
        'weights': ('categorical', ['uniform', 'distance']),
        'metric': ('categorical', ['euclidean', 'manhattan', 'minkowski'])
    },
    'random_forest': {
        'n_estimators': ('int', 10, 500),
        'max_depth': ('int', 2, 30),
        'min_samples_split': ('int', 2, 20),
        'min_samples_leaf': ('int', 1, 10),
        'max_features': ('categorical', ['sqrt', 'log2', None])
    },
    'svm': {
        'C': ('log_uniform', 0.001, 100),
        'gamma': ('log_uniform', 0.0001, 10),
        'kernel': ('categorical', ['rbf', 'poly', 'sigmoid'])
    }
}

MODEL_CLASSES = {
    'logistic_regression': LogisticRegression,
    'decision_tree': DecisionTreeClassifier,
    'knn': KNeighborsClassifier,
    'random_forest': RandomForestClassifier,
    'svm': SVC
}


class BayesianOptimizer:
    """
    Bayesian hyperparameter optimization using Optuna.

    Attributes:
        algorithm: Name of the ML algorithm to optimize
        study: Optuna study object containing optimization results
        best_params: Best hyperparameters found
        best_score: Best cross-validation score achieved
        n_jobs: Number of parallel jobs for cross-validation
    """

    def __init__(
        self,
        algorithm: str = 'random_forest',
        n_jobs: int = -1
    ):
        """
        Initialize the Bayesian optimizer.

        Args:
            algorithm: ML algorithm to optimize
            n_jobs: Number of parallel jobs for CV (-1 for all cores)

        Raises:
            ValueError: If algorithm is not supported
        """
        if algorithm not in SEARCH_SPACES:
            raise ValueError(
                f"Algorithm '{algorithm}' not supported. "
                f"Choose from: {list(SEARCH_SPACES.keys())}"
            )

        self.algorithm = algorithm
        self.n_jobs = n_jobs
        self.study = None
        self.best_params = None
        self.best_score = None
        self._X_train = None
        self._y_train = None

    def get_search_space(self) -> Dict[str, tuple]:
        """
        Get the hyperparameter search space for the algorithm.

        Returns:
            dict: Search space configuration
        """
        return SEARCH_SPACES[self.algorithm].copy()

    def _create_objective(self, cv: int = 5) -> Callable:
        """
        Create the objective function for Optuna.

        Args:
            cv: Number of cross-validation folds

        Returns:
            Callable: Objective function for optimization
        """
        def objective(trial: optuna.Trial) -> float:
            # Sample hyperparameters based on search space
            params = self._sample_params(trial)

            # Add fixed params
            if self.algorithm in ['logistic_regression', 'random_forest', 'decision_tree']:
                params['random_state'] = 42
            if self.algorithm == 'svm':
                params['probability'] = True
                params['random_state'] = 42

            # Create and evaluate model
            model_class = MODEL_CLASSES[self.algorithm]
            model = model_class(**params)

            # Cross-validation score
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(
                    model, self._X_train, self._y_train,
                    cv=cv, scoring='accuracy', n_jobs=self.n_jobs
                )

            return scores.mean()

        return objective

    def _sample_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """
        Sample hyperparameters from the search space.

        Args:
            trial: Optuna trial object

        Returns:
            dict: Sampled hyperparameters
        """
        params = {}
        search_space = SEARCH_SPACES[self.algorithm]

        for param_name, config in search_space.items():
            param_type = config[0]

            if param_type == 'int':
                params[param_name] = trial.suggest_int(
                    param_name, config[1], config[2]
                )
            elif param_type == 'log_uniform':
                params[param_name] = trial.suggest_float(
                    param_name, config[1], config[2], log=True
                )
            elif param_type == 'uniform':
                params[param_name] = trial.suggest_float(
                    param_name, config[1], config[2]
                )
            elif param_type == 'categorical':
                params[param_name] = trial.suggest_categorical(
                    param_name, config[1]
                )

        return params

    def optimize(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_trials: int = 100,
        cv: int = 5,
        timeout: Optional[int] = None,
        show_progress: bool = False
    ) -> Dict[str, Any]:
        """
        Run Bayesian optimization to find best hyperparameters.

        Args:
            X_train: Training features
            y_train: Training targets
            n_trials: Number of optimization trials
            cv: Number of cross-validation folds
            timeout: Optional timeout in seconds
            show_progress: Whether to show progress bar

        Returns:
            dict: Best hyperparameters found
        """
        self._X_train = X_train
        self._y_train = y_train

        # Create study
        self.study = optuna.create_study(
            direction='maximize',
            study_name=f'{self.algorithm}_optimization'
        )

        # Run optimization
        self.study.optimize(
            self._create_objective(cv=cv),
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=show_progress
        )

        # Store results
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

        return self.best_params

    def get_optimization_history(self) -> pd.DataFrame:
        """
        Get the optimization history as a DataFrame.

        Returns:
            pd.DataFrame: Trial history with parameters and scores
        """
        if self.study is None:
            raise RuntimeError("No optimization has been run yet.")

        trials_data = []
        for trial in self.study.trials:
            data = {'trial': trial.number, 'value': trial.value}
            data.update(trial.params)
            trials_data.append(data)

        return pd.DataFrame(trials_data)

    def get_best_model(self) -> Any:
        """
        Get a fitted model with the best hyperparameters.

        Returns:
            Fitted sklearn model

        Raises:
            RuntimeError: If optimization hasn't been run
        """
        if self.best_params is None:
            raise RuntimeError("No optimization has been run yet.")

        params = self.best_params.copy()

        # Add fixed params
        if self.algorithm in ['logistic_regression', 'random_forest', 'decision_tree']:
            params['random_state'] = 42
        if self.algorithm == 'svm':
            params['probability'] = True
            params['random_state'] = 42

        model_class = MODEL_CLASSES[self.algorithm]
        model = model_class(**params)
        model.fit(self._X_train, self._y_train)

        return model

    def plot_optimization_history(self) -> plt.Figure:
        """
        Plot the optimization history.

        Returns:
            matplotlib.Figure: Optimization history plot
        """
        if self.study is None:
            raise RuntimeError("No optimization has been run yet.")

        fig, ax = plt.subplots(figsize=(10, 6))

        # Get trial data
        trials = self.study.trials
        trial_numbers = [t.number for t in trials]
        values = [t.value for t in trials]

        # Plot all trials
        ax.scatter(trial_numbers, values, alpha=0.6, label='Trials')

        # Plot best value line
        best_values = [max(values[:i+1]) for i in range(len(values))]
        ax.plot(trial_numbers, best_values, 'r-', linewidth=2, label='Best so far')

        ax.set_xlabel('Trial')
        ax.set_ylabel('CV Accuracy')
        ax.set_title(f'Bayesian Optimization History - {self.algorithm}')
        ax.legend()
        ax.grid(True, alpha=0.3)

        return fig

    def plot_param_importances(self) -> plt.Figure:
        """
        Plot hyperparameter importance.

        Returns:
            matplotlib.Figure: Parameter importance plot
        """
        if self.study is None:
            raise RuntimeError("No optimization has been run yet.")

        try:
            # Use Optuna's built-in importance calculation
            importances = optuna.importance.get_param_importances(self.study)

            fig, ax = plt.subplots(figsize=(10, 6))
            params = list(importances.keys())
            values = list(importances.values())

            ax.barh(params, values, color='steelblue')
            ax.set_xlabel('Importance')
            ax.set_title(f'Hyperparameter Importance - {self.algorithm}')
            ax.grid(True, alpha=0.3, axis='x')

            return fig
        except Exception:
            # Fallback if importance calculation fails
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'Insufficient data for importance analysis',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'Hyperparameter Importance - {self.algorithm}')
            return fig

    def save_plots(
        self,
        history_path: str = 'optimization_history.png',
        importance_path: str = 'param_importance.png'
    ) -> None:
        """
        Save optimization plots to files.

        Args:
            history_path: Path for optimization history plot
            importance_path: Path for parameter importance plot
        """
        # Save history plot
        fig_history = self.plot_optimization_history()
        fig_history.savefig(history_path, dpi=150, bbox_inches='tight')
        plt.close(fig_history)

        # Save importance plot
        fig_importance = self.plot_param_importances()
        fig_importance.savefig(importance_path, dpi=150, bbox_inches='tight')
        plt.close(fig_importance)

    def __repr__(self) -> str:
        """String representation."""
        status = "optimized" if self.best_params else "not optimized"
        return f"BayesianOptimizer(algorithm='{self.algorithm}', status='{status}')"
