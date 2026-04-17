import matplotlib.pyplot as plt

def analyze_trends(df):
    df['temp_rolling'] = df['temperature'].rolling(window=30).mean()
    
    plt.plot(df['date'], df['temperature'], label='Original')
    plt.plot(df['date'], df['temp_rolling'], label='Trend')
    plt.legend()
    plt.title("Temperature Trend")
    plt.show()
    