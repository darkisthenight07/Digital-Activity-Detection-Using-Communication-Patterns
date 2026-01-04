import numpy as np
from sklearn.mixture import GaussianMixture
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 2. ACTIVITY PROFILING MODELS
# ============================================================================

class ActivityProfiler:
    """Main class for learning activity patterns using GMM"""
    
    def __init__(self, n_components: int = 3, random_state: int = 42):
        """
        Initialize with number of activity modes (morning, afternoon, evening)
        
        Mathematical formulation:
        P(t) = Σ πₖ N(t | μₖ, σₖ²)
        where πₖ are mixture weights, μₖ means, σₖ² variances
        """
        self.n_components = n_components
        self.gmm = GaussianMixture(
            n_components=n_components,
            covariance_type='full',
            random_state=random_state,
            max_iter=200
        )
        self.fitted = False
    
    def fit(self, hours: np.ndarray):
        """
        Fit GMM to activity timestamps
        
        Args:
            hours: Array of activity hours (0-24 continuous)
        
        Loss function (negative log-likelihood):
        L = -Σᵢ log(Σₖ πₖ N(tᵢ | μₖ, σₖ²))
        
        Optimized via EM algorithm:
        E-step: Compute posterior P(k|t)
        M-step: Update πₖ, μₖ, σₖ²
        """
        # Handle circular nature of time (optional: wrap around midnight)
        X = hours.reshape(-1, 1)
        self.gmm.fit(X)
        self.fitted = True
        return self
    
    def get_activity_modes(self) -> List[Tuple[float, float, float]]:
        """
        Extract activity modes (peaks) from fitted GMM
        Returns: List of (mean_hour, std, weight) tuples
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        means = self.gmm.means_.flatten()
        stds = np.sqrt(self.gmm.covariances_.flatten())
        weights = self.gmm.weights_
        
        # Sort by mean time
        modes = sorted(zip(means, stds, weights))
        return modes
    
    def predict_activity_probability(self, hours: np.ndarray) -> np.ndarray:
        """
        Predict P(activity | hour) for given hours
        
        Returns: Probability density for each hour
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        X = hours.reshape(-1, 1)
        # Use score_samples to get log-likelihood, then exponentiate
        log_prob = self.gmm.score_samples(X)
        return np.exp(log_prob)
    
    def detect_activity_boundaries(self, threshold: float = 0.25) -> Tuple[float, float]:
        """
        Detect daily activity start and end times
        
        Method: Find first and last hours where P(activity) > threshold
        
        Returns: (start_hour, end_hour)
        """
        hours = np.linspace(0, 24, 1000)
        probs = self.predict_activity_probability(hours)
        
        # Normalize
        probs = probs / probs.max()
        
        active_hours = hours[probs > threshold]
        if len(active_hours) == 0:
            return None, None
        
        return active_hours[0], active_hours[-1]
    
    def detect_sleep_period(self, hours: np.ndarray) -> Tuple[float, float]:
        """
        Detect sleep/inactive period as longest gap between activities
        
        Returns: (sleep_start, sleep_end)
        """
        sorted_hours = np.sort(hours)
        
        # Compute gaps (handle wrap-around at midnight)
        gaps = np.diff(sorted_hours)
        gaps = np.append(gaps, 24 + sorted_hours[0] - sorted_hours[-1])
        
        max_gap_idx = np.argmax(gaps)
        sleep_start = sorted_hours[(max_gap_idx + 1) % len(sorted_hours)]
        sleep_end = sorted_hours[max_gap_idx]
        
        return sleep_start, sleep_end