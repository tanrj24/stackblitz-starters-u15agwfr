// run `node index.js` in the terminal
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from collections import deque
import warnings
warnings.filterwarnings('ignore')

class NetworkAnomalyDetector:
    """Advanced network traffic anomaly detection system"""
    
    def __init__(self, contamination=0.1, window_size=100):
        self.contamination = contamination
        self.window_size = window_size
        self.scaler = StandardScaler()
        
        # Multiple detection models
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        self.one_class_svm = OneClassSVM(
            kernel='rbf',
            gamma='scale',
            nu=contamination
        )
        self.dbscan = DBSCAN(eps=0.5, min_samples=5)
        
        # Model states
        self.is_trained = False
        self.feature_columns = None
        
        # Historical data for baseline
        self.baseline_data = deque(maxlen=window_size)
        self.anomaly_history = deque(maxlen=1000)
        
        # Thresholds for rule-based detection
        self.traffic_spike_threshold = 3.0  # 3x standard deviation
        self.packet_ratio_threshold = 0.1   # Unusual packet size ratio
        self.connection_burst_threshold = 50 # Sudden connection burst
        
    def extract_features(self, traffic_data):
        """Extract comprehensive features for anomaly detection"""
        features = pd.DataFrame()
        
        # Basic traffic metrics
        features['traffic_volume'] = traffic_data['traffic_volume']
        features['packet_count'] = traffic_data['packet_count']
        features['avg_packet_size'] = traffic_data['traffic_volume'] / (traffic_data['packet_count'] + 1)
        
        # Time-based features
        features['hour'] = traffic_data['timestamp'].dt.hour
        features['day_of_week'] = traffic_data['timestamp'].dt.dayofweek
        features['is_weekend'] = (traffic_data['timestamp'].dt.dayofweek >= 5).astype(int)
        
        # Statistical features (rolling windows)
        windows = [5, 10, 20]
        for window in windows:
            features[f'traffic_mean_{window}'] = traffic_data['traffic_volume'].rolling(window=window).mean()
            features[f'traffic_std_{window}'] = traffic_data['traffic_volume'].rolling(window=window).std()
            features[f'traffic_max_{window}'] = traffic_data['traffic_volume'].rolling(window=window).max()
            features[f'traffic_min_{window}'] = traffic_data['traffic_volume'].rolling(window=window).min()
        
        # Rate of change features
        features['traffic_diff'] = traffic_data['traffic_volume'].diff()
        features['traffic_diff_pct'] = traffic_data['traffic_volume'].pct_change()
        features['packet_diff'] = traffic_data['packet_count'].diff()
        
        # Entropy-like features (distribution measures)
        features['traffic_cv'] = features['traffic_std_10'] / (features['traffic_mean_10'] + 1e-8)
        features['packet_cv'] = (traffic_data['packet_count'].rolling(window=10).std() / 
                                (traffic_data['packet_count'].rolling(window=10).mean() + 1e-8))
        
        # Peak detection features
        features['is_morning_peak'] = ((features['hour'] >= 7) & (features['hour'] <= 9)).astype(int)
        features['is_evening_peak'] = ((features['hour'] >= 17) & (features['hour'] <= 19)).astype(int)
        features['is_night'] = ((features['hour'] >= 22) | (features['hour'] <= 6)).astype(int)
        
        # Deviation from expected patterns
        features['hourly_deviation'] = self._calculate_hourly_deviation(traffic_data)
        features['daily_deviation'] = self._calculate_daily_deviation(traffic_data)
        
        # Fill NaN values
        features = features.fillna(method='bfill').fillna(0)
        
        return features
    
    def _calculate_hourly_deviation(self, traffic_data):
        """Calculate deviation from typical hourly patterns"""
        hourly_means = traffic_data.groupby(traffic_data['timestamp'].dt.hour)['traffic_volume'].mean()
        deviations = []
        
        for idx, row in traffic_data.iterrows():
            hour = row['timestamp'].hour
            expected = hourly_means.get(hour, traffic_data['traffic_volume'].mean())
            deviation = (row['traffic_volume'] - expected) / (expected + 1e-8)
            deviations.append(deviation)
        
        return pd.Series(deviations, index=traffic_data.index)
    
    def _calculate_daily_deviation(self, traffic_data):
        """Calculate deviation from typical daily patterns"""
        daily_means = traffic_data.groupby(traffic_data['timestamp'].dt.date)['traffic_volume'].mean()
        deviations = []
        
        for idx, row in traffic_data.iterrows():
            date = row['timestamp'].date()
            expected = daily_means.get(date, traffic_data['traffic_volume'].mean())
            deviation = (row['traffic_volume'] - expected) / (expected + 1e-8)
            deviations.append(deviation)
        
        return pd.Series(deviations, index=traffic_data.index)
    
    def train(self, traffic_data, labels=None):
        """Train the anomaly detection models"""
        print("Training Anomaly Detection Models...")
        
        # Extract features
        features = self.extract_features(traffic_data)
        self.feature_columns = features.columns.tolist()
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Train Isolation Forest
        self.isolation_forest.fit(features_scaled)
        
        # Train One-Class SVM
        self.one_class_svm.fit(features_scaled)
        
        # Store baseline data
        self.baseline_data.extend(features_scaled.tolist())
        
        self.is_trained = True
        print("Models trained successfully!")
        
        # If labels are provided, evaluate performance
        if labels is not None:
            self._evaluate_models(features_scaled, labels)
    
    def _evaluate_models(self, features, labels):
        """Evaluate model performance with labeled data"""
        print("\nModel Performance Evaluation:")
        
        # Isolation Forest
        if_pred = self.isolation_forest.predict(features)
        if_pred = [1 if x == 1 else -1 for x in if_pred]
        
        # One-Class SVM
        svm_pred = self.one_class_svm.predict(features)
        svm_pred = [1 if x == 1 else -1 for x in svm_pred]
        
        # Convert labels to same format (-1 for anomaly, 1 for normal)
        y_true = [1 if x == 0 else -1 for x in labels]
        
        print("\nIsolation Forest:")
        print(classification_report(y_true, if_pred, target_names=['Anomaly', 'Normal']))
        
        print("\nOne-Class SVM:")
        print(classification_report(y_true, svm_pred, target_names=['Anomaly', 'Normal']))
    
    def detect_anomalies(self, traffic_data, method='ensemble'):
        """Detect anomalies in traffic data"""
        if not self.is_trained:
            raise ValueError("Models must be trained before detection")
        
        # Extract features
        features = self.extract_features(traffic_data)
        
        # Ensure feature columns match training
        for col in self.feature_columns:
            if col not in features.columns:
                features[col] = 0
        
        features = features[self.feature_columns]
        features_scaled = self.scaler.transform(features)
        
        # Detect anomalies using different methods
        if method == 'isolation_forest':
            return self._detect_isolation_forest(features_scaled)
        elif method == 'one_class_svm':
            return self._detect_svm(features_scaled)
        elif method == 'dbscan':
            return self._detect_dbscan(features_scaled)
        elif method == 'rule_based':
            return self._detect_rule_based(traffic_data, features)
        elif method == 'ensemble':
            return self._detect_ensemble(traffic_data, features_scaled)
        else:
            raise ValueError(f"Unknown detection method: {method}")
    
    def _detect_isolation_forest(self, features):
        """Detect anomalies using Isolation Forest"""
        predictions = self.isolation_forest.predict(features)
        scores = self.isolation_forest.decision_function(features)
        
        # Convert to anomaly labels (1 for anomaly, 0 for normal)
        anomalies = [1 if pred == -1 else 0 for pred in predictions]
        
        return pd.DataFrame({
            'anomaly': anomalies,
            'anomaly_score': scores,
            'method': 'isolation_forest'
        })
    
    def _detect_svm(self, features):
        """Detect anomalies using One-Class SVM"""
        predictions = self.one_class_svm.predict(features)
        scores = self.one_class_svm.decision_function(features)
        
        anomalies = [1 if pred == -1 else 0 for pred in predictions]
        
        return pd.DataFrame({
            'anomaly': anomalies,
            'anomaly_score': scores,
            'method': 'one_class_svm'
        })
    
    def _detect_dbscan(self, features):
        """Detect anomalies using DBSCAN clustering"""
        cluster_labels = self.dbscan.fit_predict(features)
        
        # Points labeled as -1 are anomalies
        anomalies = [1 if label == -1 else 0 for label in cluster_labels]
        
        return pd.DataFrame({
            'anomaly': anomalies,
            'anomaly_score': cluster_labels,
            'method': 'dbscan'
        })
    
    def _detect_rule_based(self, traffic_data, features):
        """Detect anomalies using rule-based methods"""
        anomalies = []
        scores = []
        
        for i in range(len(traffic_data)):
            anomaly_score = 0
            is_anomaly = False
            
            # Rule 1: Traffic spike detection
            if len(features['traffic_mean_10']) > 10:
                traffic_mean = features['traffic_mean_10'].iloc[i]
                traffic_std = features['traffic_std_10'].iloc[i]
                current_traffic = traffic_data['traffic_volume'].iloc[i]
                
                if traffic_std > 0:
                    z_score = abs(current_traffic - traffic_mean) / traffic_std
                    if z_score > self.traffic_spike_threshold:
                        is_anomaly = True
                        anomaly_score += z_score
            
            # Rule 2: Unusual packet size ratio
            avg_packet_size = features['avg_packet_size'].iloc[i]
            if avg_packet_size < self.packet_ratio_threshold or avg_packet_size > 10000:
                is_anomaly = True
                anomaly_score += 2
            
            # Rule 3: Sudden traffic change
            if not pd.isna(features['traffic_diff_pct'].iloc[i]):
                change_pct = abs(features['traffic_diff_pct'].iloc[i])
                if change_pct > 0.5:  # 50% change
                    is_anomaly = True
                    anomaly_score += change_pct * 2
            
            # Rule 4: Unusual time pattern
            hour = traffic_data['timestamp'].iloc[i].hour
            if 2 <= hour <= 5:  # Unusual activity at 2-5 AM
                current_traffic = traffic_data['traffic_volume'].iloc[i]
                if current_traffic > features['traffic_mean_20'].iloc[i] * 1.5:
                    is_anomaly = True
                    anomaly_score += 1.5
            
            anomalies.append(1 if is_anomaly else 0)
            scores.append(anomaly_score)
        
        return pd.DataFrame({
            'anomaly': anomalies,
            'anomaly_score': scores,
            'method': 'rule_based'
        })
    
    def _detect_ensemble(self, traffic_data, features):
        """Ensemble anomaly detection combining multiple methods"""
        # Get predictions from all methods
        if_results = self._detect_isolation_forest(features)
        svm_results = self._detect_svm(features)
        rule_results = self._detect_rule_based(traffic_data, self.extract_features(traffic_data))
        
        # Combine results using weighted voting
        ensemble_anomalies = []
        ensemble_scores = []
        
        for i in range(len(if_results)):
            # Weighted voting (Isolation Forest: 0.4, SVM: 0.3, Rule-based: 0.3)
            vote_weight = (
                if_results['anomaly'].iloc[i] * 0.4 +
                svm_results['anomaly'].iloc[i] * 0.3 +
                rule_results['anomaly'].iloc[i] * 0.3
            )
            
            # Normalize scores
            normalized_score = (
                abs(if_results['anomaly_score'].iloc[i]) * 0.4 +
                abs(svm_results['anomaly_score'].iloc[i]) * 0.3 +
                rule_results['anomaly_score'].iloc[i] * 0.3
            )
            
            ensemble_anomalies.append(1 if vote_weight >= 0.5 else 0)
            ensemble_scores.append(normalized_score)
        
        return pd.DataFrame({
            'anomaly': ensemble_anomalies,
            'anomaly_score': ensemble_scores,
            'method': 'ensemble'
        })
    
    def get_anomaly_summary(self, results):
        """Get summary of detected anomalies"""
        total_points = len(results)
        anomaly_count = results['anomaly'].sum()
        anomaly_rate = anomaly_count / total_points * 100
        
        summary = {
            'total_points': total_points,
            'anomaly_count': anomaly_count,
            'anomaly_rate': anomaly_rate,
            'method': results['method'].iloc[0],
            'avg_anomaly_score': results[results['anomaly'] == 1]['anomaly_score'].mean() if anomaly_count > 0 else 0
        }
        
        return summary
    
    def plot_anomalies(self, traffic_data, results, title="Anomaly Detection Results"):
        """Plot traffic data with detected anomalies"""
        plt.figure(figsize=(15, 8))
        
        # Plot traffic
        plt.subplot(2, 1, 1)
        plt.plot(traffic_data['timestamp'], traffic_data['traffic_volume'], 
                label='Traffic Volume', alpha=0.7)
        
        # Highlight anomalies
        anomaly_indices = results[results['anomaly'] == 1].index
        if len(anomaly_indices) > 0:
            plt.scatter(traffic_data.loc[anomaly_indices, 'timestamp'],
                       traffic_data.loc[anomaly_indices, 'traffic_volume'],
                       color='red', s=50, label='Anomalies', zorder=5)
        
        plt.xlabel('Time')
        plt.ylabel('Traffic Volume')
        plt.title(f'{title} - Traffic Volume')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot anomaly scores
        plt.subplot(2, 1, 2)
        plt.plot(traffic_data['timestamp'], results['anomaly_score'], 
                label='Anomaly Score', alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        plt.xlabel('Time')
        plt.ylabel('Anomaly Score')
        plt.title(f'{title} - Anomaly Scores')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def real_time_detection(self, new_traffic_data):
        """Real-time anomaly detection for streaming data"""
        if not self.is_trained:
            raise ValueError("Models must be trained before real-time detection")
        
        # Extract features
        features = self.extract_features(new_traffic_data)
        
        # Ensure feature columns match training
        for col in self.feature_columns:
            if col not in features.columns:
                features[col] = 0
        
        features = features[self.feature_columns]
        features_scaled = self.scaler.transform(features)
        
        # Detect anomalies
        results = self._detect_ensemble(new_traffic_data, features_scaled)
        
        # Store in history
        for idx, row in results.iterrows():
            self.anomaly_history.append({
                'timestamp': new_traffic_data.iloc[idx]['timestamp'],
                'anomaly': row['anomaly'],
                'score': row['anomaly_score']
            })
        
        return results

def generate_sample_anomaly_data(days=7, base_traffic=1000, anomaly_rate=0.05):
    """Generate sample traffic data with anomalies"""
    np.random.seed(42)
    
    timestamps = pd.date_range(
        start=datetime.now() - timedelta(days=days),
        end=datetime.now(),
        freq='H'
    )
    
    data = []
    labels = []
    
    for ts in timestamps:
        # Normal traffic pattern
        hour_factor = 1.0
        if 7 <= ts.hour <= 9:
            hour_factor = 1.8
        elif 17 <= ts.hour <= 19:
            hour_factor = 2.0
        elif 22 <= ts.hour or ts.hour <= 6:
            hour_factor = 0.3
        
        weekend_factor = 0.7 if ts.weekday() >= 5 else 1.0
        noise = np.random.normal(0, 0.1)
        
        traffic_volume = base_traffic * hour_factor * weekend_factor * (1 + noise)
        packet_count = traffic_volume * np.random.uniform(0.8, 1.2)
        
        # Determine if this should be an anomaly
        is_anomaly = np.random.random() < anomaly_rate
        
        if is_anomaly:
            # Generate different types of anomalies
            anomaly_type = np.random.choice(['spike', 'drop', 'unusual_time'])
            
            if anomaly_type == 'spike':
                traffic_volume *= np.random.uniform(3, 10)  # Traffic spike
                packet_count *= np.random.uniform(3, 10)
            elif anomaly_type == 'drop':
                traffic_volume *= np.random.uniform(0.1, 0.3)  # Traffic drop
                packet_count *= np.random.uniform(0.1, 0.3)
            elif anomaly_type == 'unusual_time':
                # Unusual activity at night
                if 2 <= ts.hour <= 5:
                    traffic_volume *= np.random.uniform(2, 5)
                    packet_count *= np.random.uniform(2, 5)
        
        data.append({
            'timestamp': ts,
            'traffic_volume': max(0, traffic_volume),
            'packet_count': max(0, packet_count)
        })
        
        labels.append(1 if is_anomaly else 0)
    
    return pd.DataFrame(data), labels

if __name__ == "__main__":
    # Generate sample data with anomalies
    print("Generating sample traffic data with anomalies...")
    traffic_data, true_labels = generate_sample_anomaly_data(days=14, anomaly_rate=0.1)
    
    # Create and train anomaly detector
    detector = NetworkAnomalyDetector(contamination=0.1)
    detector.train(traffic_data, true_labels)
    
    # Test different detection methods
    methods = ['isolation_forest', 'one_class_svm', 'rule_based', 'ensemble']
    
    for method in methods:
        print(f"\n{'='*50}")
        print(f"Testing {method.upper()} Method")
        print(f"{'='*50}")
        
        # Detect anomalies
        results = detector.detect_anomalies(traffic_data, method=method)
        
        # Get summary
        summary = detector.get_anomaly_summary(results)
        print(f"Method: {summary['method']}")
        print(f"Total points: {summary['total_points']}")
        print(f"Anomalies detected: {summary['anomaly_count']}")
        print(f"Anomaly rate: {summary['anomaly_rate']:.2f}%")
        print(f"Average anomaly score: {summary['avg_anomaly_score']:.3f}")
        
        # Calculate accuracy if we have true labels
        if true_labels:
            predicted = results['anomaly'].values
            actual = true_labels
            
            accuracy = np.mean(predicted == actual)
            precision = np.sum((predicted == 1) & (actual == 1)) / (np.sum(predicted == 1) + 1e-8)
            recall = np.sum((predicted == 1) & (actual == 1)) / (np.sum(actual == 1) + 1e-8)
            
            print(f"Accuracy: {accuracy:.3f}")
            print(f"Precision: {precision:.3f}")
            print(f"Recall: {recall:.3f}")
        
        # Plot results
        detector.plot_anomalies(traffic_data, results, f"{method.upper()} Anomaly Detection")
    
    # Test real-time detection
    print(f"\n{'='*50}")
    print("Testing Real-time Detection")
    print(f"{'='*50}")
    
    # Generate new data
    new_data, _ = generate_sample_anomaly_data(days=1, anomaly_rate=0.15)
    real_time_results = detector.real_time_detection(new_data)
    
    summary = detector.get_anomaly_summary(real_time_results)
    print(f"Real-time detection results:")
    print(f"Anomalies detected: {summary['anomaly_count']}")
    print(f"Anomaly rate: {summary['anomaly_rate']:.2f}%")

    