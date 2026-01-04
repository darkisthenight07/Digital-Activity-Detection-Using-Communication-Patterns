import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple
import warnings
from profiling import ActivityProfiler
warnings.filterwarnings('ignore')

# ============================================================================
# 4. VISUALIZATION
# ============================================================================

class ActivityVisualizer:
    """Create visualizations of activity patterns"""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 6)):
        self.figsize = figsize
        plt.style.use('seaborn-v0_8-darkgrid')
    
    def plot_activity_heatmap(self, daily_vectors: np.ndarray, 
                             dates: np.ndarray, 
                             title: str = "Daily Activity Heatmap"):
        """
        Create heatmap of activity intensity over time
        Rows: days, Columns: hours
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        sns.heatmap(daily_vectors, 
                   cmap='YlOrRd', 
                   xticklabels=range(24),
                   yticklabels=[str(d) for d in dates[::7]],  # Show every 7th date
                   cbar_kws={'label': 'Activity Count'},
                   ax=ax)
        
        ax.set_xlabel('Hour of Day')
        ax.set_ylabel('Date')
        ax.set_title(title)
        plt.tight_layout()
        return fig
    
    def plot_activity_profile(self, profiler: ActivityProfiler):
        """Plot fitted activity distribution with detected modes"""
        hours = np.linspace(0, 24, 1000)
        probs = profiler.predict_activity_probability(hours)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot density
        ax.plot(hours, probs, 'b-', linewidth=2, label='Activity Probability')
        ax.fill_between(hours, probs, alpha=0.3)
        
        # Mark activity modes
        modes = profiler.get_activity_modes()
        for mean, std, weight in modes:
            ax.axvline(mean, color='r', linestyle='--', alpha=0.5)
            ax.text(mean, ax.get_ylim()[1]*0.9, 
                   f'{mean:.1f}h\n±{std:.1f}', 
                   ha='center', fontsize=9)
        
        # Mark boundaries
        start, end = profiler.detect_activity_boundaries()
        if start and end:
            ax.axvline(start, color='g', linestyle=':', linewidth=2, 
                      label=f'Activity Start: {start:.1f}h')
            ax.axvline(end, color='orange', linestyle=':', linewidth=2,
                      label=f'Activity End: {end:.1f}h')
        
        ax.set_xlabel('Hour of Day')
        ax.set_ylabel('Activity Probability Density')
        ax.set_title('Daily Activity Profile')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    
    def plot_change_points(self, metric_series: np.ndarray, 
                          change_points: List[int],
                          dates: np.ndarray):
        """Visualize detected change points in activity patterns"""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.plot(dates, metric_series, 'b-', linewidth=1.5, label='Activity Metric')
        
        # Mark change points
        for cp in change_points:
            ax.axvline(dates[cp], color='r', linestyle='--', alpha=0.7)
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Activity Metric')
        ax.set_title('Activity Pattern Changes Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
