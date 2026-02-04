# Documentation

## Introduction
This document provides a detailed walkthrough of the sentiment analysis project, including code snippets, algorithmic details, and equations used in the analysis. The information is sourced from various files: `Copy_of_Sentiment_Analysis.ipynb`, `Evaluation_and_Analysis.ipynb`, `datapreprocessing&modeltraining.ipynb`, and the script `analysis_helpers.py`.

## Methodology
### Data Preprocessing
Data preprocessing is necessary for cleaning and organizing raw data for analysis. The following steps were implemented:
1. **Loading Data**: Data was imported using pandas:
    ```python
    import pandas as pd
    data = pd.read_csv('data.csv')
    ```
2. **Cleaning Text**: Text data was cleaned by removing unwanted characters and normalizing text:
    ```python
    import re
    def clean_text(text):
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        return text.lower()
    data['cleaned_text'] = data['text'].apply(clean_text)
    ```

### Model Training
The model was trained using various algorithms, including:
- **Logistic Regression**: A statistical method for analyzing datasets where there are one or more independent variables that determine an outcome.
    
    ```python
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression()
    model.fit(X_train, y_train)
    ```
- **Support Vector Machines (SVM)**: Used for classification and regression analysis.
    ```python
    from sklearn.svm import SVC
    model = SVC()
    model.fit(X_train, y_train)
    ```

### Evaluation
Evaluation metric used in this analysis includes:
- **Confusion Matrix**: A tool to visualize the performance of a classification algorithm.
    ```python
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    ```
- **Accuracy**: The proportion of true results among the total number of cases examined. 
    
    
    $$ Accuracy = \frac{TP + TN}{TP + TN + FP + FN} $$  

## Conclusion
This project demonstrated the implementation of various algorithms for sentiment analysis. The effectiveness of each algorithm has been evaluated based on the aforementioned metrics.

---

*This README.md provides a comprehensive overview of the sentiment analysis project with core computational methodologies, contributing to understanding the implementation of sentiment analysis techniques in computational linguistics.*
