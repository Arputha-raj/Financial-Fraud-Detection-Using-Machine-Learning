# Financial Fraud Detection Using Machine Learning

## Project Overview

Financial fraud detection is an important application of machine learning in the banking and financial industry. This project uses machine learning algorithms to identify potentially fraudulent financial transactions based on transaction details and account balance information.

The project includes Exploratory Data Analysis (EDA), data preprocessing, model comparison, fraud prediction, and an interactive Streamlit application.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit

## Machine Learning Models

Three machine learning algorithms were implemented and compared:

1. Logistic Regression
2. Random Forest
3. XGBoost

Class imbalance was addressed using class weights and XGBoost's `scale_pos_weight` parameter.

## Project Workflow

1. Loaded and explored the financial transaction dataset.
2. Performed data cleaning and exploratory data analysis.
3. Analysed fraud distribution and transaction patterns.
4. Prepared numerical and categorical features.
5. Split the data into training, validation, and testing sets.
6. Trained and compared three machine learning models.
7. Selected the best model using validation PR-AUC.
8. Optimised the classification threshold using validation data.
9. Evaluated the selected model on the test dataset.
10. Developed a Streamlit application for fraud prediction.

## Model Performance

XGBoost achieved the highest validation PR-AUC among the three models.

| Evaluation Metric | Result |
|---|---:|
| Validation PR-AUC | 0.9227 |
| Test Precision | 96.28% |
| Test Recall | 71.04% |
| Test F1-Score | 81.75% |
| Test Accuracy | 99.96% |

These results were obtained using a 20% stratified sample of the original dataset and a 60:20:20 train-validation-test split.

## Streamlit Application

The application allows users to enter transaction information, including:

- Transaction type
- Transaction amount
- Sender's old balance
- Sender's new balance
- Receiver's old balance
- Receiver's new balance

The trained model predicts whether the transaction may be fraudulent.


```

## Author

**Arputharaj S.**

B.Tech Electronics and Communication Engineering

GitHub: https://github.com/Arputha-raj
