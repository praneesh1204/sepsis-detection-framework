"""
Vital signs preprocessing and normalization
Handles missing values, outliers, and physiological constraints
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List, Union
from dataclasses import dataclass
from scipy import interpolate, signal
from sklearn.preprocessing import StandardScaler, RobustScaler
import warnings


@dataclass
class VitalSignsConfig:
    """Configuration for vital signs preprocessing"""
    # Physiological bounds for each vital sign
    hr_range: Tuple[float, float] = (30, 200)  # Heart rate
    sbp_range: Tuple[float, float] = (60, 250)  # Systolic BP
    dbp_range: Tuple[float, float] = (30, 150)  # Diastolic BP
    rr_range: Tuple[float, float] = (8, 40)  # Respiratory rate
    temp_range: Tuple[float, float] = (35, 42)  # Temperature (Celsius)
    spo2_range: Tuple[float, float] = (70, 100)  # Oxygen saturation
    map_range: Tuple[float, float] = (40, 160)  # Mean arterial pressure
    
    # Imputation strategies
    imputation_method: str = 'forward_fill_decay'  # Options: 'forward_fill', 'interpolate', 'forward_fill_decay'
    decay_factor: float = 0.95
    max_gap_minutes: int = 120  # Maximum gap to impute
    
    # Normalization
    normalization_method: str = 'robust'  # Options: 'standard', 'robust', 'minmax'
    
    # Outlier handling
    outlier_method: str = 'clip'  # Options: 'clip', 'remove', 'smooth'
    outlier_threshold: float = 4.0  # Standard deviations for outlier detection


class VitalSignsPreprocessor:
    """
    Comprehensive preprocessing pipeline for vital signs data
    Handles missing values, outliers, and ensures physiological validity
    """
    
    def __init__(self, config: Optional[VitalSignsConfig] = None):
        self.config = config or VitalSignsConfig()
        self.scalers = {}
        self.feature_names = [
            'heart_rate', 'sbp', 'dbp', 'respiratory_rate',
            'temperature', 'spo2', 'map', 'shock_index'
        ]
        self.physiological_bounds = {
            'heart_rate': self.config.hr_range,
            'sbp': self.config.sbp_range,
            'dbp': self.config.dbp_range,
            'respiratory_rate': self.config.rr_range,
            'temperature': self.config.temp_range,
            'spo2': self.config.spo2_range,
            'map': self.config.map_range,
            'shock_index': (0.3, 1.5)
        }
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> 'VitalSignsPreprocessor':
        """
        Fit preprocessing parameters on training data
        
        Args:
            data: Training data for fitting scalers
            
        Returns:
            Self for chaining
        """
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data, columns=self.feature_names[:data.shape[1]])
        
        # Fit scalers for each vital sign
        for col in data.columns:
            if col in self.feature_names:
                if self.config.normalization_method == 'standard':
                    scaler = StandardScaler()
                elif self.config.normalization_method == 'robust':
                    scaler = RobustScaler()
                else:
                    raise ValueError(f"Unknown normalization method: {self.config.normalization_method}")
                
                # Fit on non-missing values
                valid_data = data[col].dropna().values.reshape(-1, 1)
                if len(valid_data) > 0:
                    scaler.fit(valid_data)
                    self.scalers[col] = scaler
        
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Apply preprocessing transformations
        
        Args:
            data: Input vital signs data
            
        Returns:
            Preprocessed numpy array
        """
        if isinstance(data, np.ndarray):
            df = pd.DataFrame(data, columns=self.feature_names[:data.shape[1]])
        else:
            df = data.copy()
        
        # Step 1: Apply physiological constraints
        df = self._apply_physiological_constraints(df)
        
        # Step 2: Calculate derived features
        df = self._calculate_derived_features(df)
        
        # Step 3: Handle missing values
        df = self._handle_missing_values(df)
        
        # Step 4: Detect and handle outliers
        df = self._handle_outliers(df)
        
        # Step 5: Apply normalization
        df = self._normalize_features(df)
        
        # Convert to numpy array
        return df[self.feature_names].values
    
    def _apply_physiological_constraints(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clip values to physiologically valid ranges
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with values within physiological bounds
        """
        for col, bounds in self.physiological_bounds.items():
            if col in df.columns:
                df[col] = df[col].clip(lower=bounds[0], upper=bounds[1])
        
        # Ensure DBP < SBP
        if 'sbp' in df.columns and 'dbp' in df.columns:
            mask = df['dbp'] >= df['sbp']
            df.loc[mask, 'dbp'] = df.loc[mask, 'sbp'] * 0.6
        
        return df
    
    def _calculate_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate clinically relevant derived features
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with additional derived features
        """
        # Mean Arterial Pressure (MAP) if not present
        if 'map' not in df.columns and 'sbp' in df.columns and 'dbp' in df.columns:
            df['map'] = df['dbp'] + (df['sbp'] - df['dbp']) / 3
        
        # Shock Index (HR / SBP)
        if 'shock_index' not in df.columns and 'heart_rate' in df.columns and 'sbp' in df.columns:
            df['shock_index'] = df['heart_rate'] / (df['sbp'] + 1e-6)  # Avoid division by zero
        
        # Pulse Pressure
        if 'pulse_pressure' not in df.columns and 'sbp' in df.columns and 'dbp' in df.columns:
            df['pulse_pressure'] = df['sbp'] - df['dbp']
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values with sophisticated imputation
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with imputed values
        """
        if self.config.imputation_method == 'forward_fill':
            df = df.fillna(method='ffill', limit=self.config.max_gap_minutes)
        
        elif self.config.imputation_method == 'interpolate':
            for col in df.columns:
                if col in self.feature_names:
                    df[col] = df[col].interpolate(method='linear', limit=self.config.max_gap_minutes)
        
        elif self.config.imputation_method == 'forward_fill_decay':
            df = self._forward_fill_with_decay(df)
        
        # Create missingness indicators
        for col in df.columns:
            if col in self.feature_names:
                df[f'{col}_missing'] = df[col].isna().astype(float)
        
        # Final forward fill for any remaining NaNs
        df = df.fillna(method='ffill')
        df = df.fillna(method='bfill')
        
        # If still NaN, use population means
        for col in self.feature_names:
            if col in df.columns:
                df[col].fillna(self._get_population_mean(col), inplace=True)
        
        return df
    
    def _forward_fill_with_decay(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Forward fill with exponential decay for missing values
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with decay-adjusted forward filled values
        """
        for col in df.columns:
            if col not in self.feature_names:
                continue
            
            mask = df[col].isna()
            if not mask.any():
                continue
            
            # Forward fill
            filled = df[col].fillna(method='ffill')
            
            # Apply decay based on time since last observation
            last_valid_idx = -1
            for idx in range(len(df)):
                if not mask.iloc[idx]:
                    last_valid_idx = idx
                elif last_valid_idx >= 0:
                    time_gap = idx - last_valid_idx
                    if time_gap <= self.config.max_gap_minutes:
                        decay = self.config.decay_factor ** time_gap
                        filled.iloc[idx] = filled.iloc[idx] * decay
                    else:
                        filled.iloc[idx] = np.nan
            
            df[col] = filled
        
        return df
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect and handle outliers in vital signs
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with handled outliers
        """
        if self.config.outlier_method == 'clip':
            for col in self.feature_names:
                if col not in df.columns:
                    continue
                
                # Calculate rolling statistics for dynamic thresholds
                rolling_mean = df[col].rolling(window=60, min_periods=1).mean()
                rolling_std = df[col].rolling(window=60, min_periods=1).std()
                
                upper_bound = rolling_mean + self.config.outlier_threshold * rolling_std
                lower_bound = rolling_mean - self.config.outlier_threshold * rolling_std
                
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        
        elif self.config.outlier_method == 'smooth':
            for col in self.feature_names:
                if col not in df.columns:
                    continue
                
                # Apply median filter for smoothing
                if len(df) > 5:
                    df[col] = signal.medfilt(df[col], kernel_size=5)
        
        return df
    
    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply normalization to features
        
        Args:
            df: Input dataframe
            
        Returns:
            Normalized dataframe
        """
        for col in self.feature_names:
            if col not in df.columns or col not in self.scalers:
                continue
            
            values = df[col].values.reshape(-1, 1)
            df[col] = self.scalers[col].transform(values).flatten()
        
        return df
    
    def _get_population_mean(self, feature: str) -> float:
        """
        Get population mean for a vital sign
        
        Args:
            feature: Feature name
            
        Returns:
            Population mean value
        """
        population_means = {
            'heart_rate': 75,
            'sbp': 120,
            'dbp': 80,
            'respiratory_rate': 16,
            'temperature': 37,
            'spo2': 97,
            'map': 93,
            'shock_index': 0.6
        }
        return population_means.get(feature, 0)
    
    def create_temporal_features(self, df: pd.DataFrame, window_sizes: List[int] = [60, 120, 360, 720, 1440]) -> pd.DataFrame:
        """
        Create temporal features over multiple time windows
        
        Args:
            df: Input dataframe
            window_sizes: List of window sizes in minutes
            
        Returns:
            DataFrame with additional temporal features
        """
        temporal_features = df.copy()
        
        for window in window_sizes:
            for col in self.feature_names:
                if col not in df.columns:
                    continue
                
                # Rolling statistics
                temporal_features[f'{col}_mean_{window}'] = df[col].rolling(window=window, min_periods=1).mean()
                temporal_features[f'{col}_std_{window}'] = df[col].rolling(window=window, min_periods=1).std()
                temporal_features[f'{col}_min_{window}'] = df[col].rolling(window=window, min_periods=1).min()
                temporal_features[f'{col}_max_{window}'] = df[col].rolling(window=window, min_periods=1).max()
                
                # Rate of change
                temporal_features[f'{col}_slope_{window}'] = df[col].diff(window) / window
                
                # Trend detection
                if window > 1:
                    temporal_features[f'{col}_trend_{window}'] = self._calculate_trend(df[col], window)
        
        return temporal_features
    
    def _calculate_trend(self, series: pd.Series, window: int) -> pd.Series:
        """
        Calculate trend using linear regression over window
        
        Args:
            series: Input time series
            window: Window size
            
        Returns:
            Trend values
        """
        def trend_calc(values):
            if len(values) < 2 or values.isna().any():
                return 0
            x = np.arange(len(values))
            try:
                trend = np.polyfit(x, values, 1)[0]
                return trend
            except:
                return 0
        
        return series.rolling(window=window, min_periods=2).apply(trend_calc)
    
    def detect_critical_patterns(self, df: pd.DataFrame) -> Dict[str, bool]:
        """
        Detect critical clinical patterns in vital signs
        
        Args:
            df: Preprocessed vital signs dataframe
            
        Returns:
            Dictionary of detected patterns
        """
        patterns = {}
        
        # Compensatory shock pattern: BP falling, HR rising
        if 'heart_rate' in df.columns and 'map' in df.columns:
            hr_trend = df['heart_rate'].diff().rolling(60).mean()
            map_trend = df['map'].diff().rolling(60).mean()
            patterns['compensatory_shock'] = ((hr_trend > 0.5) & (map_trend < -0.5)).any()
        
        # Septic shock pattern: Low BP, high HR, abnormal temperature
        if all(col in df.columns for col in ['heart_rate', 'map', 'temperature']):
            patterns['septic_shock'] = (
                (df['heart_rate'] > 100) & 
                (df['map'] < 65) & 
                ((df['temperature'] < 36) | (df['temperature'] > 38))
            ).any()
        
        # Respiratory distress: High RR, low SpO2
        if 'respiratory_rate' in df.columns and 'spo2' in df.columns:
            patterns['respiratory_distress'] = (
                (df['respiratory_rate'] > 22) & 
                (df['spo2'] < 92)
            ).any()
        
        # High shock index
        if 'shock_index' in df.columns:
            patterns['high_shock_index'] = (df['shock_index'] > 0.9).any()
        
        return patterns


class RealTimeVitalsProcessor:
    """
    Process vital signs in real-time streaming scenarios
    Maintains state for continuous processing
    """
    
    def __init__(self, preprocessor: VitalSignsPreprocessor, buffer_size: int = 1440):
        self.preprocessor = preprocessor
        self.buffer_size = buffer_size
        self.buffer = []
        self.processed_count = 0
    
    def process_sample(self, vital_signs: Dict[str, float]) -> Optional[np.ndarray]:
        """
        Process a single sample of vital signs
        
        Args:
            vital_signs: Dictionary of vital sign values
            
        Returns:
            Processed array if buffer is ready, None otherwise
        """
        # Add to buffer
        self.buffer.append(vital_signs)
        self.processed_count += 1
        
        # Maintain buffer size
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)
        
        # Process when we have enough data
        if len(self.buffer) >= 60:  # Minimum 1 hour of data
            df = pd.DataFrame(self.buffer)
            processed = self.preprocessor.transform(df)
            
            # Return the most recent window
            if len(processed) >= self.buffer_size:
                return processed[-self.buffer_size:]
            else:
                return processed
        
        return None
    
    def reset(self):
        """Reset the buffer"""
        self.buffer = []
        self.processed_count = 0


def create_synthetic_vitals(n_samples: int = 1440, sepsis: bool = False, seed: int = 42) -> pd.DataFrame:
    """
    Create synthetic vital signs data for testing
    
    Args:
        n_samples: Number of samples (minutes)
        sepsis: Whether to simulate sepsis patterns
        seed: Random seed
        
    Returns:
        Synthetic vital signs dataframe
    """
    np.random.seed(seed)
    
    # Base vital signs
    time = pd.date_range('2024-01-01', periods=n_samples, freq='1min')
    
    if sepsis:
        # Simulate sepsis progression
        hr = np.linspace(80, 120, n_samples) + np.random.normal(0, 5, n_samples)
        sbp = np.linspace(120, 85, n_samples) + np.random.normal(0, 5, n_samples)
        dbp = np.linspace(80, 55, n_samples) + np.random.normal(0, 3, n_samples)
        rr = np.linspace(16, 26, n_samples) + np.random.normal(0, 2, n_samples)
        temp = np.linspace(37, 38.5, n_samples) + np.random.normal(0, 0.2, n_samples)
        spo2 = np.linspace(98, 91, n_samples) + np.random.normal(0, 1, n_samples)
    else:
        # Normal vital signs with some variation
        hr = 75 + np.random.normal(0, 10, n_samples)
        sbp = 120 + np.random.normal(0, 10, n_samples)
        dbp = 80 + np.random.normal(0, 5, n_samples)
        rr = 16 + np.random.normal(0, 2, n_samples)
        temp = 37 + np.random.normal(0, 0.3, n_samples)
        spo2 = 97 + np.random.normal(0, 2, n_samples)
    
    # Add some missing values
    missing_mask = np.random.random(n_samples) < 0.05
    hr[missing_mask] = np.nan
    
    df = pd.DataFrame({
        'timestamp': time,
        'heart_rate': hr,
        'sbp': sbp,
        'dbp': dbp,
        'respiratory_rate': rr,
        'temperature': temp,
        'spo2': spo2
    })
    
    return df