"""
Temporal feature engineering for laboratory values
Creates rolling statistics and trend features over multiple time windows
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple, Union
from scipy import stats
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class LabFeatureEngineer:
    """
    Feature engineering for laboratory values
    Creates temporal features capturing trends and changes
    """
    
    def __init__(self, 
                 time_windows: List[int] = [2, 4, 6, 12, 24],
                 lab_columns: Optional[List[str]] = None):
        """
        Initialize feature engineer
        
        Args:
            time_windows: Time windows in hours for rolling features
            lab_columns: List of laboratory value columns
        """
        self.time_windows = time_windows
        self.lab_columns = lab_columns or [
            'wbc', 'hemoglobin', 'hematocrit', 'platelet',
            'sodium', 'potassium', 'chloride', 'bicarbonate',
            'bun', 'creatinine', 'glucose', 'calcium',
            'lactate', 'bilirubin', 'alt', 'ast',
            'procalcitonin', 'crp', 'bnp', 'troponin'
        ]
        self.scaler = StandardScaler()
        self.reference_ranges = self._get_reference_ranges()
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create comprehensive feature set from laboratory values
        
        Args:
            df: DataFrame with laboratory values
            
        Returns:
            DataFrame with engineered features
        """
        features = df.copy()
        
        # 1. Create abnormality indicators
        features = self._create_abnormality_features(features)
        
        # 2. Create temporal features
        features = self._create_temporal_features(features)
        
        # 3. Create ratio features
        features = self._create_ratio_features(features)
        
        # 4. Create organ-specific scores
        features = self._create_organ_scores(features)
        
        # 5. Create interaction features
        features = self._create_interaction_features(features)
        
        # 6. Create missing value indicators
        features = self._create_missing_indicators(features)
        
        return features
    
    def _create_abnormality_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create binary features indicating abnormal values
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with abnormality features
        """
        for lab, ranges in self.reference_ranges.items():
            if lab not in df.columns:
                continue
            
            if isinstance(ranges, tuple):
                # Normal range with lower and upper bounds
                low, high = ranges
                df[f'{lab}_low'] = (df[lab] < low).astype(float)
                df[f'{lab}_high'] = (df[lab] > high).astype(float)
                df[f'{lab}_abnormal'] = df[f'{lab}_low'] | df[f'{lab}_high']
            else:
                # Single threshold (usually upper limit)
                df[f'{lab}_elevated'] = (df[lab] > ranges).astype(float)
        
        return df
    
    def _create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create rolling window features
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with temporal features
        """
        for window in self.time_windows:
            window_samples = window * 60  # Convert hours to minutes
            
            for col in self.lab_columns:
                if col not in df.columns:
                    continue
                
                # Rolling statistics
                df[f'{col}_mean_{window}h'] = df[col].rolling(
                    window=window_samples, min_periods=1
                ).mean()
                
                df[f'{col}_std_{window}h'] = df[col].rolling(
                    window=window_samples, min_periods=1
                ).std()
                
                df[f'{col}_min_{window}h'] = df[col].rolling(
                    window=window_samples, min_periods=1
                ).min()
                
                df[f'{col}_max_{window}h'] = df[col].rolling(
                    window=window_samples, min_periods=1
                ).max()
                
                # Rate of change
                df[f'{col}_delta_{window}h'] = df[col] - df[col].shift(window_samples)
                df[f'{col}_pct_change_{window}h'] = df[col].pct_change(periods=window_samples)
                
                # Trend (slope of linear regression)
                df[f'{col}_trend_{window}h'] = df[col].rolling(
                    window=window_samples, min_periods=2
                ).apply(self._calculate_trend)
                
                # Time since last measurement
                df[f'{col}_time_since_last'] = df[col].notna().astype(int).groupby(
                    (df[col].isna()).cumsum()
                ).cumsum()
        
        return df
    
    def _create_ratio_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create clinically relevant ratio features
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with ratio features
        """
        # BUN/Creatinine ratio (kidney function)
        if 'bun' in df.columns and 'creatinine' in df.columns:
            df['bun_creatinine_ratio'] = df['bun'] / (df['creatinine'] + 0.001)
        
        # AST/ALT ratio (liver function)
        if 'ast' in df.columns and 'alt' in df.columns:
            df['ast_alt_ratio'] = df['ast'] / (df['alt'] + 0.001)
        
        # Neutrophil/Lymphocyte ratio (inflammation)
        if 'neutrophil' in df.columns and 'lymphocyte' in df.columns:
            df['nlr'] = df['neutrophil'] / (df['lymphocyte'] + 0.001)
        
        # Anion gap
        if all(col in df.columns for col in ['sodium', 'chloride', 'bicarbonate']):
            df['anion_gap'] = df['sodium'] - (df['chloride'] + df['bicarbonate'])
        
        # Corrected calcium for albumin
        if 'calcium' in df.columns and 'albumin' in df.columns:
            df['corrected_calcium'] = df['calcium'] + 0.8 * (4.0 - df['albumin'])
        
        return df
    
    def _create_organ_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create organ-specific dysfunction scores
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with organ scores
        """
        # SOFA-like scores for different organ systems
        
        # Renal score (based on creatinine)
        if 'creatinine' in df.columns:
            df['renal_score'] = pd.cut(
                df['creatinine'],
                bins=[0, 1.2, 2.0, 3.5, 5.0, float('inf')],
                labels=[0, 1, 2, 3, 4],
                include_lowest=True
            ).astype(float)
        
        # Hepatic score (based on bilirubin)
        if 'bilirubin' in df.columns:
            df['hepatic_score'] = pd.cut(
                df['bilirubin'],
                bins=[0, 1.2, 2.0, 6.0, 12.0, float('inf')],
                labels=[0, 1, 2, 3, 4],
                include_lowest=True
            ).astype(float)
        
        # Coagulation score (based on platelets)
        if 'platelet' in df.columns:
            df['coag_score'] = pd.cut(
                df['platelet'],
                bins=[0, 20, 50, 100, 150, float('inf')],
                labels=[4, 3, 2, 1, 0],
                include_lowest=True,
                ordered=False
            ).astype(float)
        
        # Metabolic score (based on lactate)
        if 'lactate' in df.columns:
            df['metabolic_score'] = pd.cut(
                df['lactate'],
                bins=[0, 2, 4, 8, 12, float('inf')],
                labels=[0, 1, 2, 3, 4],
                include_lowest=True
            ).astype(float)
        
        # Composite organ dysfunction score
        organ_scores = ['renal_score', 'hepatic_score', 'coag_score', 'metabolic_score']
        available_scores = [col for col in organ_scores if col in df.columns]
        if available_scores:
            df['composite_organ_score'] = df[available_scores].sum(axis=1)
        
        return df
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between important lab values
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with interaction features
        """
        # Lactate × Creatinine (metabolic-renal interaction)
        if 'lactate' in df.columns and 'creatinine' in df.columns:
            df['lactate_creatinine_product'] = df['lactate'] * df['creatinine']
        
        # WBC × Temperature (infection severity)
        if 'wbc' in df.columns and 'temperature' in df.columns:
            df['wbc_temp_product'] = df['wbc'] * df.get('temperature', 37)
        
        # Platelet × PT/INR (coagulation status)
        if 'platelet' in df.columns and 'inr' in df.columns:
            df['platelet_inr_ratio'] = df['platelet'] / (df['inr'] + 0.001)
        
        return df
    
    def _create_missing_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create indicators for missing values (informative missingness)
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with missing value indicators
        """
        for col in self.lab_columns:
            if col in df.columns:
                df[f'{col}_missing'] = df[col].isna().astype(float)
                
                # Count of missing values in last 6 hours
                df[f'{col}_missing_count_6h'] = df[f'{col}_missing'].rolling(
                    window=360, min_periods=1
                ).sum()
        
        return df
    
    def _calculate_trend(self, values: pd.Series) -> float:
        """
        Calculate linear trend over a window
        
        Args:
            values: Series of values
            
        Returns:
            Trend coefficient
        """
        if len(values) < 2 or values.isna().any():
            return 0
        
        x = np.arange(len(values))
        try:
            slope, _ = np.polyfit(x, values, 1)
            return slope
        except:
            return 0
    
    def _get_reference_ranges(self) -> Dict[str, Union[float, Tuple[float, float]]]:
        """
        Get clinical reference ranges for lab values
        
        Returns:
            Dictionary of reference ranges
        """
        return {
            'wbc': (4.0, 11.0),  # 10^9/L
            'hemoglobin': (12.0, 16.0),  # g/dL
            'hematocrit': (36.0, 46.0),  # %
            'platelet': (150.0, 400.0),  # 10^9/L
            'sodium': (136.0, 145.0),  # mmol/L
            'potassium': (3.5, 5.1),  # mmol/L
            'chloride': (98.0, 107.0),  # mmol/L
            'bicarbonate': (22.0, 29.0),  # mmol/L
            'bun': (7.0, 20.0),  # mg/dL
            'creatinine': (0.6, 1.2),  # mg/dL
            'glucose': (70.0, 110.0),  # mg/dL
            'calcium': (8.5, 10.5),  # mg/dL
            'lactate': 2.0,  # mmol/L (upper limit)
            'bilirubin': 1.2,  # mg/dL (upper limit)
            'alt': 40.0,  # U/L (upper limit)
            'ast': 40.0,  # U/L (upper limit)
            'procalcitonin': 0.5,  # ng/mL (upper limit)
            'crp': 10.0,  # mg/L (upper limit)
            'bnp': 100.0,  # pg/mL (upper limit)
            'troponin': 0.04  # ng/mL (upper limit)
        }
    
    def detect_critical_patterns(self, df: pd.DataFrame) -> Dict[str, bool]:
        """
        Detect critical laboratory patterns
        Example: lactate 2.8 + creatinine rise 0.3 + platelet drop 50k
        
        Args:
            df: Laboratory values DataFrame
            
        Returns:
            Dictionary of detected patterns
        """
        patterns = {}
        
        # Pattern 1: Metabolic acidosis with organ dysfunction
        if 'lactate' in df.columns and 'bicarbonate' in df.columns:
            patterns['metabolic_acidosis'] = (
                (df['lactate'] > 2.0) & 
                (df['bicarbonate'] < 22)
            ).any()
        
        # Pattern 2: Acute kidney injury
        if 'creatinine' in df.columns:
            creat_change = df['creatinine'].diff()
            patterns['aki'] = (
                (df['creatinine'] > 1.5) | 
                (creat_change > 0.3)
            ).any()
        
        # Pattern 3: DIC pattern
        if all(col in df.columns for col in ['platelet', 'inr', 'fibrinogen']):
            patterns['dic_pattern'] = (
                (df['platelet'] < 100) & 
                (df.get('inr', 1) > 1.5) &
                (df.get('fibrinogen', 400) < 200)
            ).any()
        
        # Pattern 4: Severe inflammation
        if 'wbc' in df.columns and 'procalcitonin' in df.columns:
            patterns['severe_inflammation'] = (
                ((df['wbc'] < 4) | (df['wbc'] > 12)) &
                (df['procalcitonin'] > 2.0)
            ).any()
        
        # Pattern 5: Multi-organ dysfunction
        organ_count = 0
        if 'lactate' in df.columns and (df['lactate'] > 2.0).any():
            organ_count += 1
        if 'creatinine' in df.columns and (df['creatinine'] > 1.5).any():
            organ_count += 1
        if 'bilirubin' in df.columns and (df['bilirubin'] > 2.0).any():
            organ_count += 1
        if 'platelet' in df.columns and (df['platelet'] < 100).any():
            organ_count += 1
        
        patterns['multi_organ_dysfunction'] = organ_count >= 2
        
        return patterns


def create_synthetic_labs(n_samples: int = 24, 
                         sepsis: bool = False, 
                         seed: int = 42) -> pd.DataFrame:
    """
    Create synthetic laboratory data for testing
    
    Args:
        n_samples: Number of hourly samples
        sepsis: Whether to simulate sepsis progression
        seed: Random seed
        
    Returns:
        Synthetic laboratory values DataFrame
    """
    np.random.seed(seed)
    
    time = pd.date_range('2024-01-01', periods=n_samples, freq='1H')
    
    if sepsis:
        # Simulate sepsis progression
        wbc = np.concatenate([
            np.random.normal(8, 2, n_samples//3),
            np.random.normal(15, 3, n_samples//3),
            np.random.normal(20, 4, n_samples - 2*(n_samples//3))
        ])
        lactate = np.concatenate([
            np.random.normal(1.0, 0.3, n_samples//3),
            np.random.normal(2.5, 0.5, n_samples//3),
            np.random.normal(4.0, 1.0, n_samples - 2*(n_samples//3))
        ])
        creatinine = np.concatenate([
            np.random.normal(1.0, 0.2, n_samples//3),
            np.random.normal(1.5, 0.3, n_samples//3),
            np.random.normal(2.2, 0.5, n_samples - 2*(n_samples//3))
        ])
        platelet = np.concatenate([
            np.random.normal(250, 50, n_samples//3),
            np.random.normal(180, 30, n_samples//3),
            np.random.normal(90, 20, n_samples - 2*(n_samples//3))
        ])
        procalcitonin = np.concatenate([
            np.random.normal(0.1, 0.05, n_samples//3),
            np.random.normal(1.0, 0.3, n_samples//3),
            np.random.normal(5.0, 2.0, n_samples - 2*(n_samples//3))
        ])
    else:
        # Normal values
        wbc = np.random.normal(7, 2, n_samples)
        lactate = np.random.normal(1.0, 0.3, n_samples)
        creatinine = np.random.normal(1.0, 0.2, n_samples)
        platelet = np.random.normal(250, 50, n_samples)
        procalcitonin = np.random.normal(0.05, 0.02, n_samples)
    
    # Add some missing values
    missing_mask = np.random.random(n_samples) < 0.1
    lactate[missing_mask] = np.nan
    
    df = pd.DataFrame({
        'timestamp': time,
        'wbc': wbc,
        'lactate': lactate,
        'creatinine': creatinine,
        'platelet': platelet,
        'procalcitonin': procalcitonin,
        'hemoglobin': np.random.normal(13, 2, n_samples),
        'sodium': np.random.normal(140, 3, n_samples),
        'potassium': np.random.normal(4.0, 0.5, n_samples),
        'glucose': np.random.normal(100, 20, n_samples)
    })
    
    return df