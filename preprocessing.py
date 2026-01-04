import numpy as np
import pandas as pd
from typing import Dict
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATA PREPROCESSING
# ============================================================================

class DataPreprocessor:
    """Handles loading and preprocessing of timestamped communication data"""
    
    def __init__(self):
        self.user_data = {}
    
    def load_enron_data(self, filepath: str) -> pd.DataFrame:
        """Load Enron email dataset"""
        df = pd.read_csv(filepath, usecols=['From', 'Date'])
        df['From'] = df['From'].str.lower().str.strip()
        # Remove timezone text like "(PDT)" but keep numeric offset
        df['Date_clean'] = df['Date'].str.replace(r"\s*\(.*?\)", "", regex=True)
        df['timestamp'] = pd.to_datetime(
            df['Date_clean'],
            errors='coerce',
            utc=True
        )
        df = df.dropna(subset=['timestamp'])
        # Calculate user activity statistics
        user_email_counts = df['From'].value_counts()
        
        # Most active user
        most_active_user = user_email_counts.index[0]
        most_active_count = user_email_counts.iloc[0]
        
        # Least active user
        least_active_user = user_email_counts.index[-1]
        least_active_count = user_email_counts.iloc[-1]
        
        total_users = len(user_email_counts) 
        # Print statistics
        print("\n" + "="*60)
        print("USER ACTIVITY STATISTICS")
        print("="*60)
        print(f"Total users: {total_users:,}")
        print(f"Total emails: {len(df):,}")
        print()
        print(f"Most Active User:")
        print(f"  Email: {most_active_user}")
        print(f"  Emails sent: {most_active_count:,}")
        print()
        print(f"Least Active User:")
        print(f"  Email: {least_active_user}")
        print(f"  Emails sent: {least_active_count:,}")
        print("="*60 + "\n")
        return df
    
    def extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract hour, day, and other temporal features from timestamps"""
        df = df.copy()
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['date'] = df['timestamp'].dt.date
        df['hour_continuous'] = df['hour'] + df['minute'] / 60.0
        
        # Compute inter-event times
        df = df.sort_values('timestamp')
        df['time_since_last'] = df['timestamp'].diff().dt.total_seconds() / 3600.0
        
        return df

    def create_user_profiles(self, df: pd.DataFrame, target_user: str = 'GLOBAL') -> Dict:
        """
        Aggregate all emails into a single global activity stream.
        """
        if target_user != 'GLOBAL':
            df = df[df['From'] == target_user.lower().strip()]

        df = df.sort_values('timestamp')
        self.user_data[target_user] = {
            'timestamps': df['timestamp'].values,
            'hours': df['hour_continuous'].values,
            'dates': df['date'].values,
            'df': df
        }

        return self.user_data

    
    def create_daily_vectors(self, user: str, bins: int = 24) -> np.ndarray:
        """
        Create daily activity vectors (24-dimensional or custom bins)
        Returns: array of shape (n_days, bins)
        """
        if user not in self.user_data:
            raise ValueError(f"User {user} not found")
        
        df = self.user_data[user]['df']
        dates = np.sort(df['date'].unique())
        
        daily_vectors = []
        for date in dates:
            day_data = df[df['date'] == date]
            hist, _ = np.histogram(day_data['hour_continuous'], bins=bins, range=(0, 24))
            daily_vectors.append(hist)
        
        return np.array(daily_vectors)