# Heart Disease Prediction using Machine Learning

This project predicts the risk of heart disease using machine learning techniques.  
The model is trained on the "UCI Heart Disease Dataset" and performs data preprocessing, feature encoding, and classification using Logistic Regression.

## Overview

Heart disease is one of the leading causes of death worldwide.  
This project demonstrates how machine learning can be used to analyze medical data and predict whether a patient is likely to have heart disease.

The pipeline includes:

- Data preprocessing
- Feature encoding
- Handling missing values
- Train-test split
- Model training
- Model evaluation

## Technologies Used

- Python
- Pandas
- Scikit-learn

## Dataset

The dataset used is the **UCI Heart Disease Dataset**, which contains medical attributes such as:

- Age
- Sex
- Cholesterol
- Resting blood pressure
- Chest pain type
- Maximum heart rate achieved
- Fasting blood sugar

These features are used to predict the presence of heart disease.

## Machine Learning Workflow

1. Load dataset using Pandas
2. Convert the original target into a "binary classification problem"
3. Encode categorical variables using "One-Hot Encoding"
4. Handle missing values using mean imputation
5. Split data into "training and testing sets"
6. Train a "Logistic Regression model"
7. Evaluate model performance using accuracy

