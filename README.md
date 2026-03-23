# Supply Chain Delay Prediction - MLOps Pipeline

This project is a complete MLOps pipeline for predicting supply chain delays (Classification problem).
**Roll Number:** 65

## File Structure

- **`code/data_prep.py`**: Generates a synthetic dataset with realistic supply chain features (since no dataset was provided). It also preprocesses the data (one-hot encoding, date calculations) and generates Exploratory Data Analysis (EDA) visualizations (`plots/`).
- **`code/train_pipeline.py`**: Contains the core logic for loading data, splitting into train/test sets, and initializing the chosen models (Logistic Regression and Random Forest).
- **`code/evaluate.py`**: Handles evaluating the trained models, calculating required metrics (F1, Precision, Recall, ROC-AUC), and saving/loading pickle model files.
- **`code/training.py`**: The main execution script. It sets up the MLflow tracking experiment (`SKCT_65_SupplyChain`), runs 12 different experiments with randomized hyperparameters/seeds, tracks metrics and model sizes, and saves the best model based on F1 score.
- **`code/pipeline_65.yml`**: Contains the Azure ML pipeline YAML definition with the requested component structures and environment.

## Requirements Checklist Met
- Generates 3 EDA plots (`Delay vs On-Time count`, `Distance vs Delay`, `Correlation Heatmap`).
- 2 Classification Algorithms tracked via MLflow (Logistic Regression, Random Forest).
- MLflow logs F1 Score, Precision, Recall, ROC-AUC, training time, model size, features, and seeds.
- Experiment tags: `student_name`, `roll_number=65`, `dataset=Supply Chain`.
- Code is clean, beginner-friendly and prints timestamps/roll numbers across all scripts as requested.
- Best model is saved dynamically after logging into MLflow.

## How to Run

1. Open your terminal in this project directory (`mlops-skct-602`).
2. Install necessary dependencies (if not already installed):
   ```bash
   pip install pandas numpy scikit-learn seaborn matplotlib mlflow
   ```
3. Run the main orchestration script (this will generate data, perform EDA, and run all 12+ MLflow experiments automatically):
   ```bash
   python code/training.py
   ```
4. Once completed, view the experiment tracking results in the MLflow Dashboard by running:
   ```bash
   mlflow ui
   ```
