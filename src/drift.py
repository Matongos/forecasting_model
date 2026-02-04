from river import drift
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. ADWIN DRIFT DETECTOR
# ==========================================

class DriftDetector:
    """
    Implements ADWIN (Adaptive Windowing) for concept drift detection.
    Monitors forecasting error stream.
    """
    def __init__(self, delta=0.002):
        self.adwin = drift.ADWIN(delta=delta)
        self.drift_points = []
        self.errors = []
        
    def update(self, y_true, y_pred, index):
        """
        Update the detector with a new prediction error
        """
        error = abs(y_true - y_pred)
        self.errors.append(error)
        
        # Add to ADWIN
        self.adwin.update(error)
        
        # Check for drift
        if self.adwin.drift_detected:
            print(f"Drift detected at index {index}! Error mean changed.")
            self.drift_points.append(index)
            return True
        return False
    
    def plot_drift(self):
        """
        Visualizes error stream and drift points
        """
        plt.figure(figsize=(12, 6))
        plt.plot(self.errors, label='Forecasting Error', alpha=0.5)
        
        # Mark drift points
        for point in self.drift_points:
            plt.axvline(x=point, color='red', linestyle='--', label='Drift Detected')
            
        plt.title("Concept Drift Detection using ADWIN")
        plt.xlabel("Time Step")
        plt.ylabel("Absolute Error")
        plt.legend()
        plt.show()

# ==========================================
# 2. ADAPTIVE LEARNING SIMULATION
# ==========================================

class AdaptiveLearner:
    """
    Simulates adaptive retraining when drift is detected
    """
    def __init__(self, model, detector):
        self.model = model
        self.detector = detector
        
    def stream_predict_and_adapt(self, X_stream, y_stream):
        """
        Simulates streaming data flow
        """
        predictions = []
        
        for i in range(len(y_stream)):
            # 1. Predict
            # (Reshape if necessary for LSTM/XGB)
            x_curr = X_stream[i:i+1]
            pred = self.model.predict(x_curr)[0]
            predictions.append(pred)
            
            # 2. Check Drift
            drift_detected = self.detector.update(y_stream[i], pred, i)
            
            # 3. Adapt (Retrain) if drift detected
            if drift_detected:
                print("Adapting model to new concept...")
                # In a real system, we would retrain on recent window
                # For simulation, we can assume weights update or simple re-fit
                pass 
                
        return np.array(predictions)
