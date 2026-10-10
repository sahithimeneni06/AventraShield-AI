import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional

try:
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, balanced_accuracy_score
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
except ImportError:
    pass

from .models import TargetSpecification, MLUtilityScore

logger = logging.getLogger(__name__)

class MLUtilityEvaluator:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def _build_preprocessor(self, df: pd.DataFrame, target_col: str):
        numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.drop(target_col, errors='ignore').tolist()
        categorical_features = df.select_dtypes(include=['object', 'category', 'bool']).columns.drop(target_col, errors='ignore').tolist()

        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        return preprocessor, numeric_features + categorical_features

    def evaluate_tstr(self, real_df: pd.DataFrame, synthetic_df: pd.DataFrame, target_spec: TargetSpecification) -> Dict[str, Any]:
        """Train on Synthetic, Test on Real (and Train on Real, Test on Real for baseline)"""
        try:
            target_col = target_spec.target_column
            task_type = target_spec.task_type
            
            if target_col not in real_df.columns or target_col not in synthetic_df.columns:
                return {"status": "NOT_APPLICABLE", "reason": "Target column missing in data"}

            # Ensure valid targets
            real_df = real_df.dropna(subset=[target_col])
            synthetic_df = synthetic_df.dropna(subset=[target_col])
            
            if task_type == "classification" and real_df[target_col].nunique() < 2:
                return {"status": "INVALID", "reason": "Target contains only one class in real data"}

            # Use lightweight deterministic models
            if task_type == "classification":
                model_real = RandomForestClassifier(n_estimators=50, random_state=self.random_state, n_jobs=-1)
                model_syn = RandomForestClassifier(n_estimators=50, random_state=self.random_state, n_jobs=-1)
            else:
                model_real = RandomForestRegressor(n_estimators=50, random_state=self.random_state, n_jobs=-1)
                model_syn = RandomForestRegressor(n_estimators=50, random_state=self.random_state, n_jobs=-1)

            # Build INDEPENDENT preprocessors to guarantee zero data leakage or shared state
            preprocessor_real, features_real = self._build_preprocessor(real_df, target_col)
            preprocessor_syn, features_syn = self._build_preprocessor(synthetic_df, target_col)

            # Prepare data
            X_real = real_df.drop(columns=[target_col])
            y_real = real_df[target_col]
            X_syn = synthetic_df.drop(columns=[target_col])
            y_syn = synthetic_df[target_col]
            
            # Split real for baseline and holdout evaluation
            X_r_train, X_r_test, y_r_train, y_r_test = train_test_split(
                X_real, y_real, test_size=0.2, random_state=self.random_state
            )

            pipeline_real = Pipeline(steps=[('preprocessor', preprocessor_real), ('model', model_real)])
            pipeline_syn = Pipeline(steps=[('preprocessor', preprocessor_syn), ('model', model_syn)])

            # Train Real Baseline (Real Train -> Real Test)
            pipeline_real.fit(X_r_train, y_r_train)
            
            # Train Synthetic TSTR (Synthetic Train -> Real Test)
            pipeline_syn.fit(X_syn, y_syn)

            # Predict on Real Test
            preds_real = pipeline_real.predict(X_r_test)
            preds_syn = pipeline_syn.predict(X_r_test)

            metrics_real = self._calculate_metrics(y_r_test, preds_real, task_type)
            metrics_syn = self._calculate_metrics(y_r_test, preds_syn, task_type)
            
            gap = {}
            ratio = {}
            for k in metrics_real:
                r_val = metrics_real[k]
                s_val = metrics_syn[k]
                gap[k] = round(r_val - s_val, 4)
                ratio[k] = round(s_val / max(r_val, 1e-6), 4) if r_val != 0 else 1.0

            overall_real = self._compute_overall_score(metrics_real, task_type)
            overall_syn = self._compute_overall_score(metrics_syn, task_type)
            norm_score = float(np.clip(overall_syn / max(overall_real, 1e-6), 0.0, 1.0)) if overall_real > 0 else overall_syn

            return {
                "status": "PASS",
                "target_column": target_col,
                "task_type": task_type,
                "real_baseline": metrics_real,
                "synthetic_tstr": metrics_syn,
                "gap": gap,
                "ratio": ratio,
                "real_overall": round(overall_real, 4),
                "synthetic_overall": round(overall_syn, 4),
                "ml_utility_score": round(norm_score, 4)
            }
        except Exception as e:
            logger.warning(f"ML Utility Evaluation failed: {e}", exc_info=True)
            return {"status": "FAIL", "reason": str(e)}

    def evaluate_specification_baseline(self, synthetic_df: pd.DataFrame, target_spec: TargetSpecification) -> Dict[str, Any]:
        """For Text-Only mode where no reference data exists. Performs simple Train on Synthetic, Test on Synthetic split to verify models can learn intended signals."""
        try:
            target_col = target_spec.target_column
            task_type = target_spec.task_type
            
            if target_col not in synthetic_df.columns:
                return {"status": "NOT_APPLICABLE", "reason": "Target missing"}
                
            synthetic_df = synthetic_df.dropna(subset=[target_col])
            
            if task_type == "classification" and synthetic_df[target_col].nunique() < 2:
                return {"status": "INVALID", "reason": "Target contains only one class in synthetic data"}

            if task_type == "classification":
                model = LogisticRegression(random_state=self.random_state, max_iter=200)
            else:
                model = LinearRegression()

            preprocessor, features = self._build_preprocessor(synthetic_df, target_col)
            X = synthetic_df.drop(columns=[target_col])
            y = synthetic_df[target_col]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=self.random_state)
            
            pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            
            metrics = self._calculate_metrics(y_test, preds, task_type)
            
            return {
                "status": "PASS",
                "label": "SPECIFICATION_BASELINE",
                "synthetic_metrics": metrics,
                "ml_utility_score": self._compute_overall_score(metrics, task_type)
            }
        except Exception as e:
            return {"status": "FAIL", "reason": str(e)}

    def _calculate_metrics(self, y_true, y_pred, task_type: str) -> Dict[str, float]:
        if task_type == "classification":
            return {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "f1": float(f1_score(y_true, y_pred, average='weighted'))
            }
        else:
            return {
                "r2": float(r2_score(y_true, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                "mae": float(mean_absolute_error(y_true, y_pred))
            }

    def _compute_overall_score(self, metrics: Dict[str, float], task_type: str) -> float:
        if task_type == "classification":
            return 0.4 * metrics.get("f1", 0) + 0.3 * metrics.get("balanced_accuracy", 0) + 0.3 * metrics.get("accuracy", 0)
        else:
            r2 = max(0.0, metrics.get("r2", 0))
            return float(r2) # Simplified for regression; ideally incorporates normalized RMSE
