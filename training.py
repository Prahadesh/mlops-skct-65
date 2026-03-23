import mlflow
import mlflow.sklearn
import random
import os
import time
from data_prep import generate_synthetic_data, preprocess_data, perform_eda
from train_pipeline import get_data, get_model, train_model
from evaluate import evaluate_model, save_model
from datetime import datetime

ROLL_NUMBER = 65
STUDENT_NAME = "Divye" # Provided a default based on username

def print_header(script_name):
    print(f"\n=======================================================")
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Output from {script_name} - Roll Number: {ROLL_NUMBER}")
    print(f"=======================================================")

def run_experiments():
    print_header("training.py")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 1. Prepare Data
    processed_data_path = os.path.join(base_dir, 'data', 'supply_chain_processed.csv')
    if not os.path.exists(processed_data_path):
        print("Data not found. Generating and preprocessing data...")
        df_raw = generate_synthetic_data()
        perform_eda(df_raw)
        preprocess_data(df_raw)
    
    X_train, X_test, y_train, y_test = get_data()
    if X_train is None:
        return
        
    n_features = X_train.shape[1]
    
    # Set MLflow experiment
    experiment_name = f"SKCT_{ROLL_NUMBER}_SupplyChain"
    mlflow.set_experiment(experiment_name)
    
    # Define experiment configurations
    experiment_configs = []
    
    # Logistic Regression random configs (6 runs)
    for i in range(6):
        seed = random.randint(1, 1000)
        config = {
            'model_name': 'LogisticRegression',
            'params': {
                'C': random.uniform(0.1, 10.0),
                'max_iter': random.choice([100, 200, 500, 1000]),
                'random_state': seed
            },
            'seed': seed
        }
        experiment_configs.append(config)
        
    # Random Forest random configs (6 runs)
    for i in range(6):
        seed = random.randint(1, 1000)
        config = {
            'model_name': 'RandomForest',
            'params': {
                'n_estimators': random.choice([50, 100, 200, 300]),
                'max_depth': random.choice([None, 5, 10, 15, 20]),
                'min_samples_split': random.choice([2, 5, 10]),
                'random_state': seed
            },
            'seed': seed
        }
        experiment_configs.append(config)
        
    best_f1 = 0
    best_model = None
    
    print(f"Starting {len(experiment_configs)} MLflow experiments...")
    
    for idx, config in enumerate(experiment_configs):
        with mlflow.start_run(run_name=f"Run_{idx+1}_{config['model_name']}"):
            print(f"\n--- Running Experiment {idx+1}/{len(experiment_configs)}: {config['model_name']} ---")
            
            # Log tags
            mlflow.set_tag("student_name", STUDENT_NAME)
            mlflow.set_tag("roll_number", str(ROLL_NUMBER))
            mlflow.set_tag("dataset", "Supply Chain")
            
            # Log params
            mlflow.log_params(config['params'])
            mlflow.log_param("model_type", config['model_name'])
            
            # Additional metrics
            mlflow.log_metric("random_seed", config['seed'])
            mlflow.log_metric("n_features", n_features)
            
            # Train
            model = get_model(config['model_name'], config['params'])
            model, training_time = train_model(model, X_train, y_train)
            
            # Log training time
            mlflow.log_metric("training_time_seconds", training_time)
            
            # Evaluate Model
            metrics = evaluate_model(model, X_test, y_test)
            for metric_name, value in metrics.items():
                mlflow.log_metric(metric_name.replace(" ", "_").replace("-", "_"), value)
                print(f"{metric_name}: {value:.4f}")
            
            # Temporarily save model to get size
            temp_model_size = save_model(model, "temp_model.pkl")
            mlflow.log_metric("model_size_mb", temp_model_size)
            
            # Log model to MLflow
            mlflow.sklearn.log_model(model, "model")
            
            # Track best model
            if metrics['F1 Score'] >= best_f1:
                best_f1 = metrics['F1 Score']
                best_model = model
                print(f"*** New best model found! F1: {best_f1:.4f} ***")
                
    # Save the absolute best model
    if best_model:
        print("\nSaving overall best model...")
        save_model(best_model, "best_supply_chain_model.pkl")
        
    # Cleanup temp model
    temp_path = os.path.join(base_dir, 'models', 'temp_model.pkl')
    if os.path.exists(temp_path):
        os.remove(temp_path)
        
    print("\nAll experiments completed successfully! You can view results by running 'mlflow ui' in your project terminal.")

if __name__ == "__main__":
    run_experiments()
