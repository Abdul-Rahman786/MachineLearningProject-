# MachineLearningProject-
This is a ML project in which we predict the voyagers of Titanic based on featuers

<img width="1164" height="600" alt="Titanic Pic" src="https://github.com/user-attachments/assets/9425be54-21b0-4bf1-bd9d-e3538326da33" />

# Titanic Survival Prediction
A machine learning project that predicts passenger survival on the Titanic using multiple classification algorithms, with model comparison, evaluation, and hyperparameter tuning.

## Overview
This project applies supervised machine learning to the classic Titanic dataset to predict whether a passenger survived or not. It covers the full ML pipeline , from data cleaning and feature engineering to model training, validation, and hyperparameter optimization.


## Project Workflow
1.  Data Cleaning
      Dropped the `Cabin` column (high missing value rate)
      Filled missing `Age` values with the median age
      Filled missing `Embarked` values with `"U"` (Unknown)
2.  Feature Engineering
      One-hot encoded `Sex` and `Pclass` columns
      Binned `Age` into decade-based categories (`0–10`, `10–20`, ..., `70–80`) and one-hot encoded the bins
      Dropped `Name` and `Ticket` columns (non-informative for prediction)
      Saved preprocessed data to `preprocessed\_titanic\_data.csv`
3.  Data Splitting
      The dataset is split into three sets:
      Training set (60%)
      Validation set (20%) — used for model comparison
      Test set (20%) — used for final evaluation
4.  Model Training
      Seven classifiers are trained and compared (see Models Used).
5.  Model Evaluation
      Models are evaluated on the validation set using Accuracy and F1-Score.
6.  Final Testing
      The best-performing model (Gradient Boosting) is evaluated on the held-out test set.
7.  Hyperparameter Tuning
      Grid Search is applied to the SVM model to find the optimal `C`, `gamma`, and `kernel` parameters.

## Models Used                                             Model	Library 
                                                    
Logistic Regression	                                     `sklearn.linear\_model`
Decision Tree		                                         `sklearn.tree`
Naive Bayes (Gaussian)		                               `sklearn.naive\_bayes`
Support Vector Machine (SVM)		                         `sklearn.svm`
Random Forest		                                         `sklearn.ensemble`
Gradient Boosting		                                     `sklearn.ensemble`
AdaBoost		                                             `sklearn.ensemble`

## Evaluation Metrics
Accuracy — overall correctness of predictions
F1-Score — harmonic mean of precision and recall (useful for imbalanced classes)
Both metrics are computed on the validation set for all models, and on the test set for the final Gradient Boosting model.

Hyperparameter Tuning
Grid Search (`GridSearchCV`) is applied to the SVM model with the following search space:

{
    'kernel': \['rbf'],
    'C':     \[0.01, 0.1, 10, 100],
    'gamma': \[0.01, 0.1, 1,  10, 100]
}
The best estimator from the search is then evaluated on the validation set.


## Project Structure

titanic-survival-prediction/
│
├── Titanic\_survival\_Proj.ipynb     # Main notebook
├── titanic.csv                       # Raw dataset (not included, download from Kaggle)
├── preprocessed\_titanic\_data.csv   # Generated after running the notebook
└── README.md                         # Project documentation

 
