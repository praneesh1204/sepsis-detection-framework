"""
LightGBM ensemble model for laboratory values analysis
Detects organ dysfunction patterns from biomarkers
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import warnings
warnings.filterwarnings('ignore')


@dataclass
class LabConfig:
    """Configuration for laboratory values model"""
    # LightGBM parameters
    num_trees: int = 500
    max_depth: int = 8
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    
    # Training parameters
    early_stopping_rounds: int = 50
    n_folds: int = 5
    verbose: int = 0
    
    # Temporal parameters
    temporal_windows: List[int] = None  # Default: [2, 4, 6, 12, 24] hours
    decay_half_life: float = 6.0  # Hours for exponential decay weighting
    
    # Critical lab thresholds
    critical_thresholds: Dict = None
    
    def __post_init__(self):
        if self.temporal_windows is None:
            self.temporal_windows = [2, 4, 6, 12, 24]
        
        if self.critical_thresholds is None:
            self.critical_thresholds = {
                'lactate': 2.0,
                'creatinine': 1.5,
                'bilirubin': 2.0,
                'platelet': 100,
                'wbc': (4, 12),
                'procalcitonin': 0.5
            }


class LaboratoryValuesModel:
    """
    LightGBM ensemble for analyzing laboratory values
    Detects complex patterns indicating organ dysfunction
    """
    
    def __init__(self, config: Optional[LabConfig] = None):
        self.config = config or LabConfig()
        self.models = []
        self.feature_names = None
        self.lab_features = [
            'wbc', 'hemoglobin', 'hematocrit', 'platelet',
            'sodium', 'potassium', 'chloride', 'bicarbonate',
            'bun', 'creatinine', 'glucose', 'calcium',
            'lactate', 'bilirubin', 'alt', 'ast',
            'procalcitonin', 'crp', 'bnp', 'troponin'
        ]
        self.feature_importance = None
    
    def fit(self, X: Union[pd.DataFrame, np.ndarray], 
            y: np.ndarray, 
            eval_set: Optional[Tuple] = None) -> 'LaboratoryValuesModel':
        """
        Train ensemble of LightGBM models using cross-validation
        
        Args:
            X: Laboratory values features
            y: Sepsis labels
            eval_set: Optional validation set
            
        Returns:
            Trained model
        """
        # Convert to DataFrame if needed
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Create ensemble through cross-validation
        skf = StratifiedKFold(n_splits=self.config.n_folds, shuffle=True, random_state=42)
        
        self.models = []
        feature_importances = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"Training fold {fold + 1}/{self.config.n_folds}")
            
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Apply temporal weighting
            sample_weights = self._calculate_sample_weights(X_train, y_train)
            
            # Create LightGBM datasets
            train_data = lgb.Dataset(X_train, label=y_train, weight=sample_weights)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            # Train model
            params = self._get_lgb_params()
            model = lgb.train(
                params,
                train_data,
                num_boost_round=self.config.num_trees,
                valid_sets=[val_data],
                callbacks=[
                    lgb.early_stopping(self.config.early_stopping_rounds),
                    lgb.log_evaluation(0)
                ] if self.config.verbose == 0 else None
            )
            
            self.models.append(model)
            feature_importances.append(model.feature_importance())
            
            # Evaluate on validation set
            val_pred = model.predict(X_val, num_iteration=model.best_iteration)
            val_auc = roc_auc_score(y_val, val_pred)
            print(f"Fold {fold + 1} - Validation AUC: {val_auc:.4f}")
        
        # Average feature importances
        self.feature_importance = np.mean(feature_importances, axis=0)
        
        return self
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Generate predictions using model ensemble
        
        Args:
            X: Laboratory values features
            
        Returns:
            Sepsis risk probabilities
        """
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names)
        
        # Get predictions from all models
        predictions = []
        for model in self.models:
            pred = model.predict(X, num_iteration=model.best_iteration)
            predictions.append(pred)
        
        # Average predictions
        return np.mean(predictions, axis=0)
    
    def detect_organ_dysfunction(self, labs: pd.DataFrame) -> Dict[str, float]:
        """
        Detect specific organ dysfunction patterns
        Example: lactate 2.8 + creatinine rise 0.3 + platelet drop 50k
        
        Args:
            labs: Laboratory values DataFrame
            
        Returns:
            Dictionary of organ dysfunction probabilities
        """
        dysfunction = {}
        
        # Renal dysfunction (KDIGO criteria)
        if 'creatinine' in labs.columns:
            creatinine_change = labs['creatinine'].diff()
            dysfunction['renal'] = float(
                (labs['creatinine'] > 1.5) | 
                (creatinine_change > 0.3)
            ).any()
        
        # Hepatic dysfunction
        if 'bilirubin' in labs.columns:
            dysfunction['hepatic'] = float(labs['bilirubin'] > 2.0).any()
        
        # Hematologic dysfunction
        if 'platelet' in labs.columns:
            platelet_drop = labs['platelet'].iloc[0] - labs['platelet'].iloc[-1] if len(labs) > 1 else 0
            dysfunction['hematologic'] = float(
                (labs['platelet'] < 100) | 
                (platelet_drop > 50)
            ).any()
        
        # Metabolic dysfunction
        if 'lactate' in labs.columns:
            dysfunction['metabolic'] = float(labs['lactate'] > 2.0).any()
        
        # Inflammatory response
        if 'wbc' in labs.columns and 'procalcitonin' in labs.columns:
            dysfunction['inflammatory'] = float(
                ((labs['wbc'] < 4) | (labs['wbc'] > 12)) &
                (labs['procalcitonin'] > 0.5)
            ).any()
        
        # Calculate composite organ dysfunction score
        if dysfunction:
            dysfunction['composite_score'] = np.mean(list(dysfunction.values()))
        
        return dysfunction
    
    def _get_lgb_params(self) -> Dict:
        """Get LightGBM parameters"""
        return {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': self.config.num_leaves,
            'max_depth': self.config.max_depth,
            'learning_rate': self.config.learning_rate,
            'subsample': self.config.subsample,
            'colsample_bytree': self.config.colsample_bytree,
            'min_child_samples': self.config.min_child_samples,
            'verbosity': -1,
            'random_state': 42
        }
    
    def _calculate_sample_weights(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        """
        Calculate sample weights with exponential decay for recency
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Sample weights
        """
        n_samples = len(X)
        
        # Base weights (can be adjusted for class imbalance)
        base_weights = np.ones(n_samples)
        
        # Apply exponential decay based on recency (more recent = higher weight)
        time_weights = np.exp(-np.arange(n_samples)[::-1] / (self.config.decay_half_life * 60))
        
        # Combine weights
        weights = base_weights * time_weights
        
        # Normalize
        weights = weights / weights.sum() * n_samples
        
        return weights
    
    def get_feature_importance_df(self) -> pd.DataFrame:
        """
        Get feature importance as a DataFrame
        
        Returns:
            DataFrame with features and their importance scores
        """
        if self.feature_importance is None:
            return pd.DataFrame()
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.feature_importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def interpret_predictions(self, X: pd.DataFrame, threshold: float = 0.5) -> List[Dict]:
        """
        Generate interpretable explanations for predictions
        
        Args:
            X: Input features
            threshold: Prediction threshold
            
        Returns:
            List of interpretation dictionaries
        """
        predictions = self.predict(X)
        interpretations = []
        
        feature_importance_df = self.get_feature_importance_df()
        top_features = feature_importance_df.head(10)['feature'].tolist()
        
        for i, pred in enumerate(predictions):
            interpretation = {
                'risk_score': pred,
                'risk_level': 'HIGH' if pred > threshold else 'LOW',
                'key_factors': []
            }
            
            # Identify key contributing factors
            sample = X.iloc[i]
            for feature in top_features:
                if feature in sample.index:
                    value = sample[feature]
                    
                    # Check if value is abnormal
                    if self._is_abnormal(feature, value):
                        interpretation['key_factors'].append({
                            'feature': feature,
                            'value': value,
                            'status': self._get_status(feature, value)
                        })
            
            interpretations.append(interpretation)
        
        return interpretations
    
    def _is_abnormal(self, feature: str, value: float) -> bool:
        """Check if a lab value is abnormal"""
        if feature not in self.config.critical_thresholds:
            return False
        
        threshold = self.config.critical_thresholds[feature]
        
        if isinstance(threshold, tuple):
            return value < threshold[0] or value > threshold[1]
        else:
            return value > threshold
    
    def _get_status(self, feature: str, value: float) -> str:
        """Get status description for a lab value"""
        if feature not in self.config.critical_thresholds:
            return 'NORMAL'
        
        threshold = self.config.critical_thresholds[feature]
        
        if isinstance(threshold, tuple):
            if value < threshold[0]:
                return 'LOW'
            elif value > threshold[1]:
                return 'HIGH'
            else:
                return 'NORMAL'
        else:
            return 'HIGH' if value > threshold else 'NORMAL'
    
    def save_model(self, filepath: str):
        """Save trained model to disk"""
        model_data = {
            'models': self.models,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'config': self.config
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'LaboratoryValuesModel':
        """Load model from disk"""
        model_data = joblib.load(filepath)
        
        model = cls(config=model_data['config'])
        model.models = model_data['models']
        model.feature_names = model_data['feature_names']
        model.feature_importance = model_data['feature_importance']
        
        return model


class LabEnsemble:
    """
    Ensemble of multiple LightGBM models with different configurations
    Provides more robust predictions through diversity
    """
    
    def __init__(self, n_models: int = 3):
        self.n_models = n_models
        self.models = []
        
        # Create models with different configurations
        configs = [
            LabConfig(num_trees=500, max_depth=8),
            LabConfig(num_trees=300, max_depth=10),
            LabConfig(num_trees=400, max_depth=6)
        ]
        
        for i in range(n_models):
            config = configs[i % len(configs)]
            self.models.append(LaboratoryValuesModel(config))
    
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'LabEnsemble':
        """Train all models in the ensemble"""
        for i, model in enumerate(self.models):
            print(f"Training ensemble model {i+1}/{self.n_models}")
            model.fit(X, y)
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Get ensemble predictions"""
        predictions = []
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Weighted average (can be optimized)
        return np.mean(predictions, axis=0)
    
    def get_uncertainty(self, X: pd.DataFrame) -> np.ndarray:
        """Calculate prediction uncertainty"""
        predictions = []
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Standard deviation as uncertainty measure
        return np.std(predictions, axis=0)