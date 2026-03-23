import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import os

ROLL_NUMBER = 65

def print_header(script_name):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Output from {script_name} - Roll Number: {ROLL_NUMBER}")

def generate_synthetic_data(n_samples=1000):
    print_header("data_prep.py - generate_synthetic_data")
    np.random.seed(ROLL_NUMBER)
    
    # Generate dates
    start_date = datetime(2023, 1, 1)
    order_dates = [start_date + timedelta(days=np.random.randint(0, 365)) for _ in range(n_samples)]
    # Shipping date is 1 to 5 days after order date
    shipping_dates = [od + timedelta(days=np.random.randint(1, 6)) for od in order_dates]
    
    data = {
        'Order Date': order_dates,
        'Shipping Date': shipping_dates,
        'Distance': np.random.uniform(50, 2000, n_samples),
        'Carrier Type': np.random.choice(['Standard', 'Express', 'Overnight'], n_samples),
        'Weather Condition': np.random.choice(['Clear', 'Rain', 'Snow', 'Fog'], n_samples),
        'Traffic Level': np.random.choice(['Low', 'Moderate', 'High', 'Severe'], n_samples),
        'Warehouse Processing Time': np.random.uniform(0.5, 48.0, n_samples)
    }
    df = pd.DataFrame(data)
    
    # Generate Target: Delay (0 = On Time, 1 = Delayed)
    # Delay is more likely if Distance is high, Weather is bad, Traffic is high, or Processing Time is high
    delay_prob = (
        (df['Distance'] > 1000).astype(int) * 0.2 +
        (df['Weather Condition'].isin(['Snow', 'Fog'])).astype(int) * 0.3 +
        (df['Traffic Level'].isin(['High', 'Severe'])).astype(int) * 0.3 +
        (df['Warehouse Processing Time'] > 24).astype(int) * 0.2
    )
    # Add some randomness
    delay_prob += np.random.uniform(-0.1, 0.1, n_samples)
    
    df['Delay'] = (delay_prob > 0.5).astype(int)
    
    # Save raw data
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    raw_path = os.path.join(data_dir, 'supply_chain_raw.csv')
    df.to_csv(raw_path, index=False)
    print(f"Synthetic dataset generated and saved to {raw_path}")
    return df

def preprocess_data(df):
    print_header("data_prep.py - preprocess_data")
    
    # Convert dates to days difference
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Shipping Date'] = pd.to_datetime(df['Shipping Date'])
    df['Days to Ship'] = (df['Shipping Date'] - df['Order Date']).dt.days
    
    # Drop original date columns as they are no longer needed
    df = df.drop(['Order Date', 'Shipping Date'], axis=1)
    
    # One-hot encoding for categorical variables
    categorical_cols = ['Carrier Type', 'Weather Condition', 'Traffic Level']
    df_processed = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Save processed data
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    processed_path = os.path.join(data_dir, 'supply_chain_processed.csv')
    df_processed.to_csv(processed_path, index=False)
    print(f"Data preprocessed and saved to {processed_path}")
    
    return df_processed

def perform_eda(df):
    print_header("data_prep.py - perform_eda")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plots_dir = os.path.join(base_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Delay vs On-Time count plot
    plt.figure(figsize=(8, 6))
    sns.countplot(x='Delay', data=df)
    plt.title('Delay vs On-Time (0: On-Time, 1: Delayed)')
    plt.savefig(os.path.join(plots_dir, 'delay_count_plot.png'))
    plt.close()
    
    # 2. Distance vs Delay
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Delay', y='Distance', data=df)
    plt.title('Distance vs Delay')
    plt.savefig(os.path.join(plots_dir, 'distance_vs_delay.png'))
    plt.close()
    
    # 3. Correlation heatmap
    plt.figure(figsize=(12, 8))
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig(os.path.join(plots_dir, 'correlation_heatmap.png'))
    plt.close()
    
    print(f"EDA plots generated and saved to {plots_dir}")

if __name__ == "__main__":
    df_raw = generate_synthetic_data(1500)
    perform_eda(df_raw)
    df_processed = preprocess_data(df_raw)
