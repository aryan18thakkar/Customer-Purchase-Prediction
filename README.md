# Customer Purchase Prediction using XGBoost

## Overview

This project predicts whether a customer is likely to make another purchase based on historical transaction data.

The solution combines:

- XGBoost Classifier
- RFM Analysis (Recency, Frequency, Monetary)
- Customer Segmentation using K-Means Clustering
- Feature Engineering
- Streamlit Web Application

## Features Used

- Total Amount
- Previous Purchases
- Lifetime Spend
- Average Spend
- Days Since Last Purchase
- Customer Tenure
- Purchase Frequency
- Previous Order Amount
- Rolling Average Spend
- Country Encoding
- Customer Cluster
- Recency
- Frequency
- Monetary

## Machine Learning Pipeline

1. Data Cleaning and Preprocessing
2. Feature Engineering
3. RFM Analysis
4. K-Means Customer Segmentation
5. Model Training
6. Hyperparameter Tuning using GridSearchCV
7. Model Evaluation
8. Streamlit Deployment

## Model Performance

| Metric | Score |
|----------|----------|
| Accuracy | 85.56% |
| Precision | 0.85 |
| Recall | 0.84 |
| F1 Score | 0.84 |
| ROC-AUC | 0.938 |
| Cross Validation Accuracy | 85.36% |

## Best XGBoost Parameters

- n_estimators = 400
- max_depth = 7
- learning_rate = 0.03
- subsample = 1.0
- colsample_bytree = 1.0

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Streamlit
- Matplotlib
- Seaborn

## Run Locally

bash pip install -r requirements.txt streamlit run app3.py 

## Project Structure

text online_app/ │ ├── app3.py ├── purchase_model.pkl ├── kmeans_model.pkl ├── requirements.txt ├── README.md └── .gitignore 

## Author

Aryan Thakkar