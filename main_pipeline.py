import numpy as np
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
from preprocessing import DataPreprocessor
from change_detection import ChangePointDetector
from profiling import ActivityProfiler
from visualization import ActivityVisualizer
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 5. EVALUATION METRICS
# ============================================================================

class Evaluator:
    """Evaluation metrics for unsupervised activity detection"""
    
    @staticmethod
    def bic_score(model: GaussianMixture, X: np.ndarray) -> float:
        """
        Bayesian Information Criterion:
        BIC = -2 * log(L) + k * log(n)
        where L is likelihood, k is # parameters, n is # samples
        
        Lower BIC indicates better model
        """
        return model.bic(X)
    
# ============================================================================
# 6. MAIN PIPELINE
# ============================================================================

class ActivityDetectionPipeline:
    """End-to-end pipeline for activity detection"""
    
    def __init__(self, n_components: int = 3):
        self.preprocessor = DataPreprocessor()
        self.profiler = ActivityProfiler(n_components=n_components)
        self.detector = ChangePointDetector()
        self.visualizer = ActivityVisualizer()
        self.evaluator = Evaluator()
    
    def run(self, filepath: str, user: str = 'GLOBAL', 
            output_dir: Path = Path('./results')) -> dict:
        """
        Execute full pipeline for a given user
        
        Steps:
        1. Load and preprocess data
        2. Fit activity profiler
        3. Extract daily patterns
        4. Detect changes over time
        5. Generate visualizations
        6. Compute evaluation metrics
        """
        # 1. Preprocessing
        print("Loading and preprocessing data...")
        df = self.preprocessor.load_enron_data(filepath)
        df = self.preprocessor.extract_temporal_features(df)
        user_data = self.preprocessor.create_user_profiles(df, target_user=user)
        
        # 2. Fit profiler
        print("Fitting activity profiler...")
        hours = user_data[user]['hours']

        # ---- BIC-based model selection for number of activity modes ----
        X = hours.reshape(-1, 1)
        bic_scores = {}

        for k in [2, 3, 4]:
            temp_profiler = ActivityProfiler(n_components=k)
            temp_profiler.fit(hours)
            bic_scores[k] = self.evaluator.bic_score(temp_profiler.gmm, X)

        # Select best k (lowest BIC)
        best_k = min(bic_scores, key=bic_scores.get)

        print("BIC scores by number of components:")
        for k, v in bic_scores.items():
            print(f"  k={k}: BIC={v:.2f}")

        print(f"Selected number of components (lowest BIC): k={best_k}")

        self.profiler = ActivityProfiler(n_components=best_k)
        self.profiler.fit(hours)

        # 3. Extract patterns
        print("Extracting daily activity patterns...")
        daily_vectors = self.preprocessor.create_daily_vectors(user)
        daily_vectors = daily_vectors / (daily_vectors.sum(axis=1, keepdims=True) + 1e-9)  # Normalize
        dates = user_data[user]['df']['date'].unique()
        
        # 4. Detect changes
        print("Detecting temporal changes...")
        changes = self.detector.detect_changes(daily_vectors)
        
        # 5. Visualizations
        print("Generating visualizations...")
        imgpath = output_dir / user
        imgpath.mkdir(parents=True, exist_ok=True)
        fig1 = self.visualizer.plot_activity_heatmap(daily_vectors, dates)
        plt.savefig(imgpath/f'activity_heatmap_{user}.png')
        fig2 = self.visualizer.plot_activity_profile(self.profiler)
        plt.savefig(imgpath/f'activity_profile_{user}.png')
        fig3 = self.visualizer.plot_change_points(
            metric_series=daily_vectors.sum(axis=1),
            change_points=changes,
            dates=dates
        )
        plt.savefig(imgpath/f'change_points_{user}.png')

        # 6. Evaluation
        print("Computing metrics...")
        modes = self.profiler.get_activity_modes()
        start, end = self.profiler.detect_activity_boundaries(threshold=0.25)
        sleep_start, sleep_end = self.profiler.detect_sleep_period(hours)

        results = {
            'user': user,
            'activity_modes': modes,
            'activity_start': start,
            'activity_end': end,
            'sleep_period': (sleep_start, sleep_end),
            'change_points': changes,
            'n_days': len(daily_vectors),
            'bic_scores': bic_scores,
            'selected_components': best_k,
        }

        print(f"\n=== Activity Profile Summary: User: {user} ===")
        print(f"Activity Modes: {len(modes)}")
        for i, (mean, std, weight) in enumerate(modes):
            print(f"  Mode {i+1}: {mean:.1f}h ± {std:.1f}h (weight: {weight:.2f})")
        print(f"Activity Period: {start:.1f}h - {end:.1f}h")
        print(f"Sleep Period: {sleep_start:.1f}h - {sleep_end:.1f}h")
        print(f"Detected Changes: {len(changes)}")
        
        return results

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def setup_data():
    """
    Ensures the dataset exists. 
    If not, provides instructions or handles the download.
    """
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)
    
    csv_path = data_dir / "enron_mails.csv"
    if not csv_path.exists():
        print(f"Dataset not found at {csv_path}")
        print("Please download it from: https://www.kaggle.com/datasets/acsariyildiz/the-enron-email-dataset-parsed")
        print("And place it in the './data' folder.")
        return None
    return str(csv_path)

if __name__ == "__main__":
    # Initialize pipeline
    dataset_path = setup_data()
    if dataset_path:
        pipeline = ActivityDetectionPipeline()
        user = input("Enter user email (or 'GLOBAL' for all users): ").strip().lower()
        results = pipeline.run(dataset_path, user=user)
        print("Activity Detection System initialized successfully!")