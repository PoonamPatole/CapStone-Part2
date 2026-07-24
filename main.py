import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from imblearn.over_sampling import SMOTE

data=pd.read_csv("matches.csv")

# Fill categorical columns with mode... city, player_of_match , and winner
data['city'] = data['city'].fillna(data['city'].mode()[0])
data['player_of_match'] = data['player_of_match'].fillna(data['player_of_match'].mode()[0])
data['winner'] = data['winner'].fillna(data['winner'].mode()[0])

# Fill numeric columns with median
data["result_margin"] = data["result_margin"].fillna(data["result_margin"].median())
data["target_runs"] = data["target_runs"].fillna(data["target_runs"].median())
data["target_overs"] = data["target_overs"].fillna(data["target_overs"].median())

data.drop_duplicates(inplace=True)

data["season"] = data["season"].astype(str).str[:4].astype(int)


# Preparing Features..........
X = data[
    [
        "city",
        "venue",
        "team1",
        "team2",
        "toss_winner",
        "toss_decision",
        "target_runs",
        "target_overs",
        "season"
    ]
]
print(data[X.columns].isnull().sum())
print("Missing values in winner:", data["winner"].isnull().sum())
y = data["winner"]

X_train, X_test, y_train, y_test= train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Categorical columns
categorical_features = [
    "city",
    "venue",
    "team1",
    "team2",
    "toss_winner",
    "toss_decision"
]

# Numerical columns
numeric_features = [
    "target_runs",
    "target_overs",
    "season"
]
# One Hot encoding
# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler(), numeric_features)])


# 3) Standardise features: fit on train only,transform test with same scaler

# Fit on training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Transform test data only
X_test_processed = preprocessor.transform(X_test)

# 4) Train logistic Regression on the scaled training set

model=LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_processed,y_train)

# 5) Predict on the scaled test set and compute accuracy

y_pred=model.predict(X_test_processed)

# Accuracy
print("Accuracy :",accuracy_score(y_test,y_pred))

# 6) Decision Tree
dt=DecisionTreeClassifier(max_depth=15, random_state=42)
dt.fit(X_train_processed,y_train)
print("Decision Tree Train Accuracy :", accuracy_score(y_train,dt.predict(X_train_processed)))

print("Decision Tree Test Accuracy :", accuracy_score(y_test,dt.predict(X_test_processed)))

# 7) Random Forest
rf=RandomForestClassifier(n_estimators=50, random_state=42)
rf.fit(X_train_processed,y_train)
print("Random Forest Train Accuracy :", accuracy_score(y_train,rf.predict(X_train_processed)))
print("Random Forest Test Accuracy :", accuracy_score(y_test,rf.predict(X_test_processed)))

# For Logistic Regression
print("Accuracy, Precision, Recall, F1 Score for Logistic Regression.......")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average="macro",zero_division=0))
print("Recall:", recall_score(y_test, y_pred, average="macro"))
print("F1 Score:", f1_score(y_test, y_pred, average="macro"))

# For Decision Tree
print("Accuracy, Precision, Recall, F1 Score for Decision Tree.......")
dt_pred = dt.predict(X_test_processed)
print("Accuracy:", accuracy_score(y_test, dt_pred))
print("Precision:", precision_score(y_test, dt_pred, average="macro",zero_division=0))
print("Recall:", recall_score(y_test, dt_pred, average="macro"))
print("F1 Score:", f1_score(y_test, dt_pred, average="macro"))

# For Random forest
print("Accuracy, Precision, Recall, F1 Score for Random Forest.......")
rf_pred = rf.predict(X_test_processed)
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("Precision:", precision_score(y_test, rf_pred, average="macro",zero_division=0))
print("Recall:", recall_score(y_test, rf_pred, average="macro"))
print("F1 Score:", f1_score(y_test, rf_pred, average="macro"))

print("\nLogistic Regression Confusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nDecision Tree Confusion Matrix")
print(confusion_matrix(y_test, dt.predict(X_test_processed)))

print("\nRandom Forest Confusion Matrix")
print(confusion_matrix(y_test, rf.predict(X_test_processed)))

#Check if minority class is below 35%
class_percentage = data["winner"].value_counts(normalize=True) * 100
print(class_percentage)
print("\nMinimum Class Percentage :", class_percentage.min())

class_percentage = data["winner"].value_counts(normalize=True) * 100
print(class_percentage)

# Apply SMOTE (Training data only)
# Apply SMOTE
smote = SMOTE(random_state=42, k_neighbors=2)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_processed,
    y_train
)

print("Before SMOTE")
print(y_train.value_counts())

print("\nAfter SMOTE")
print(y_train_smote.value_counts())

lr_smote = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Retrain Model....................
lr_smote.fit(X_train_smote, y_train_smote)

smote_pred = lr_smote.predict(X_test_processed)

# Print Metrics
print("Accuracy :", accuracy_score(y_test, smote_pred))

print("Precision :", precision_score(
    y_test,
    smote_pred,
    average="macro",
    zero_division=0
))

print("Recall :", recall_score(
    y_test,
    smote_pred,
    average="macro"
))

print("F1 Score :", f1_score(
    y_test,
    smote_pred,
    average="macro"
))