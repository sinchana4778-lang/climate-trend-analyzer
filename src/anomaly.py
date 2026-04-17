import numpy as np

def detect_anomalies(df):
    mean = df['temperature'].mean()
    std = df['temperature'].std()
    
    df['z_score'] = (df['temperature'] - mean) / std
    
    df['anomaly'] = np.where(abs(df['z_score']) > 2, 1, 0)
    
    return df