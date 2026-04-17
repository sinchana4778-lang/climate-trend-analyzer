import matplotlib.pyplot as plt

def plot_trends(df):
    anomalies = df[df['anomaly'] == 1]
    
    plt.figure(figsize=(10,5))
    plt.plot(df['date'], df['temperature'])
    plt.scatter(anomalies['date'], anomalies['temperature'], color='red')
    plt.title("Anomaly Detection")
    plt.show()