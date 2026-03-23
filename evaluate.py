import os
import pickle
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from datetime import datetime

ROLL_NUMBER = 65

def print_header(script_name):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Output from {script_name} - Roll Number: {ROLL_NUMBER}")

def evaluate_model(model, X_test, y_test):
    print_header("evaluate.py - evaluate_model")
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
    
    metrics = {
        'F1 Score': f1_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
    }
    
    return metrics

def save_model(model, model_name="best_model.pkl"):
    print_header("evaluate.py - save_model")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    path = os.path.join(models_dir, model_name)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    
    model_size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Model saved to {path}. Size: {model_size_mb:.2f} MB")
    return model_size_mb

def load_model(model_name="best_model.pkl"):
    print_header("evaluate.py - load_model")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base_dir, 'models', model_name)
    
    with open(path, 'rb') as f:
        return pickle.load(f)
