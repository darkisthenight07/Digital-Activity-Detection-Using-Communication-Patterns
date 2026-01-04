import numpy as np
from typing import List
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 3. CHANGE POINT DETECTION
# ============================================================================

class ChangePointDetector:
    """Detect temporal changes in activity patterns"""
    
    def __init__(self, window_size: int = 7):
        """
        Args:
            window_size: Size of sliding window in days
        """
        self.window_size = window_size
    
    def kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """
        Compute Kullback-Leibler divergence:
        KL(P||Q) = Σ P(x) log(P(x)/Q(x))
        
        Symmetric version: D = KL(P||Q) + KL(Q||P)
        """
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        p = p + epsilon
        q = q + epsilon
        
        # Normalize
        p = p / p.sum()
        q = q / q.sum()
        
        kl_pq = np.sum(p * np.log(p / q))
        kl_qp = np.sum(q * np.log(q / p))
        
        return kl_pq + kl_qp
    
    def detect_changes(self, daily_vectors: np.ndarray, 
                      threshold: float = 0.5) -> List[int]:
        """
        Detect change points in daily activity patterns
        
        Args:
            daily_vectors: Array of shape (n_days, n_features)
            threshold: KL divergence threshold for change detection
        
        Returns: List of change point indices
        """
        n_days = len(daily_vectors)
        changes = []
        
        for i in range(self.window_size, n_days - self.window_size):
            # Compare windows before and after potential change point
            window_before = daily_vectors[i-self.window_size:i]
            window_after = daily_vectors[i:i+self.window_size]
            
            # Compute average distributions
            dist_before = window_before.mean(axis=0)
            dist_after = window_after.mean(axis=0)
            
            # Compute KL divergence
            kl_div = self.kl_divergence(dist_before, dist_after)
            kl_div /= len(dist_before)  # normalize by dimensionality
            
            if kl_div > threshold:
                changes.append(i)
        
        return changes