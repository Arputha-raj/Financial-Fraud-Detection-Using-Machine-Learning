# Financial-Fraud-Detection-Using-Machine-Learning
Detects fraudulent mobile money transactions, with a Streamlit app for predictions.

Dataset

About 6.36 million simulated transactions, of which about 0.13% are fraud. The CSV is too large for this repository. Download it from: ADD_KAGGLE_LINK and save it in the project folder as AIML Dataset.csv.

Workflow
Exploratory data analysis: transaction types, amounts, balances, fraud over time
Baseline model: Logistic Regression
Model comparison: Logistic Regression, Random Forest, XGBoost (60/20/20 stratified split)
Model selection by validation PR-AUC, threshold chosen by validation F1
Streamlit app using the saved model

Model inputs: transaction type, amount, and sender and receiver balances before and after.

Results

Model comparison (20% sample):

Model	Validation PR-AUC
Logistic Regression	0.5996
Random Forest	0.8629
XGBoost	0.9227

XGBoost on the test set (254,505 transactions, 328 frauds):

Precision	Recall	F1
96.28%	71.04%	81.75%

The notebook baseline (Logistic Regression, 30% test split of the full data) had 94% recall but 2% precision. It is not directly comparable with the table above.

Run it
bash
pip install -r requirements.txt
python train_model.py
python -m streamlit run fraud_detection.py
Files
File	Purpose
analysis_and_model.ipynb	Analysis and baseline model
train_model.py	Compares models and saves the best one
fraud_detection.py	Streamlit app
