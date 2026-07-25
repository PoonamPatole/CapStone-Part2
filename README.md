# .... IPL Match Prediction - Predictive Modeling Pipeline
Dataset
Dataset Used:
matches_cleaned.csv

# This Part builds a Machine Learning Model to predict the winning team of an IPL Match.
1. Business question.. Can we predict the winner of IPL MAtch using matches.csv
2. Problem type- classification
    our target variable is "winner" because it contain name of IPL match team.
3. Feature columns..(X)
    city
    venue
    team1
    team2
    toss_winner
    toss_decision
    target_runs
    target_overs
    seasons
4. Target column..(y)
    winner
5. Data cleaning process. fill missing columns with mode and median.
6. Removed duplicate records.
7. converted "season" column into numeric format.
8. Train_test_split data into 70% 30% and randam state=42
9. feature engineering.... categorial feature.... encode categorial column using "onehotEncoder"
10. city
    venue
    team1
    team2
    toss_winner
    toss_decision
11. Numerical feature.... these column standardise using "StandardScaler"
    target_runs
    target_over
    season
12. Model Trained.... using Logisticregression, decision tree classifier, ramdom forest
13. Evaluation metrics
    accuracy
    precision
    recall
    macro-f1 score
    confusion matrix
14. In this problem the "Macro-f1 score" is consider the priamry evluation metric.
15. The target variable is found highly imbalance... the value is below 35% thats why we apply SMOTE to the training dataset only.
16. The Macro f1-score is improved after applying SMOTE.
17. Libraries used...
    pandas
    scikit-learn
    imbalanced-learn

# How to Run:...........

Install the required libraries:

pip install -r requirements.txt

Run the predictive modeling script:

python predictive_model.py

The script will:
Load the cleaned IPL dataset
Preprocess the data
Train multiple machine learning models
Evaluate model performance
Display confusion matrices and evaluation metrics