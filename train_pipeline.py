import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime

ROLL_NUMBER = 65

def print_header(script_name):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Output from {script_name} - Roll Number: {ROLL_NUMBER}")

def get_data():
    print_header("train_pipeline.py - get_data")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'supply_chain_processed.csv')
    
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Processed data not found at {data_path}. Please run data_prep.py first.")
        return None, None, None, None
        
    X = df.drop('Delay', axis=1)
    y = df['Delay']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=ROLL_NUMBER)
    return X_train, X_test, y_train, y_test

def get_model(model_name, params):
    print_header("train_pipeline.py - get_model")
    if model_name == "LogisticRegression":
        return LogisticRegression(**params)
    elif model_name == "RandomForest":
        return RandomForestClassifier(**params)
    else:
        raise ValueError(f"Model {model_name} not supported.")

def train_model(model, X_train, y_train):
    print_header("train_pipeline.py - train_model")
    import time
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    return model, training_time
