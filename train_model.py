# train_model.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

np.random.seed(42)

# ----- Step 1: Generate synthetic dataset -----
n = 5000
df = pd.DataFrame()

df['tenure'] = np.random.randint(0, 73, size=n)
df['monthly_charges'] = np.round(np.random.uniform(18, 120, size=n), 2)
df['total_charges'] = np.round(df['tenure'] * df['monthly_charges'] + np.random.normal(0, 50, size=n), 2)
df['num_services'] = np.random.randint(0, 6, size=n)

df['gender'] = np.random.choice(['Male','Female'], size=n)
df['senior_citizen'] = np.random.choice([0,1], size=n, p=[0.88,0.12])
df['contract'] = np.random.choice(['Month-to-month','One year','Two year'], size=n, p=[0.55,0.25,0.20])
df['payment_method'] = np.random.choice(['Electronic check','Mailed check','Bank transfer','Credit card'], size=n)
df['internet_service'] = np.random.choice(['DSL','Fiber optic','No'], size=n, p=[0.35,0.45,0.20])

# churn probability logic
risk = 0.15 + 0.001*(120 - df['tenure'])
risk += 0.18*(df['contract']=='Month-to-month')
risk += 0.12*(df['internet_service']=='Fiber optic')
risk += 0.08*(df['payment_method']=='Electronic check')
risk += 0.05*(df['senior_citizen']==1)
risk += 0.02*(df['num_services']<=1)
risk = np.clip(risk, 0.01, 0.95)

df['churn'] = (np.random.rand(n) < risk).astype(int)

# ----- Step 2: Train-test split -----
X = df.drop(columns=['churn'])
y = df['churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ----- Step 3: Preprocessing -----
numeric_features = ['tenure','monthly_charges','total_charges','num_services']
categorical_features = ['gender','senior_citizen','contract','payment_method','internet_service']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])

# ----- Step 4: Model -----
clf = RandomForestClassifier(n_estimators=200, random_state=42)
pipe = Pipeline([('pre', preprocessor), ('clf', clf)])
pipe.fit(X_train, y_train)

# ----- Step 5: Evaluation -----
y_pred = pipe.predict(X_test)
y_proba = pipe.predict_proba(X_test)[:,1]

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred),
    "roc_auc": roc_auc_score(y_test, y_proba)
}

print("Evaluation metrics:")
for k,v in metrics.items():
    print(f"{k}: {v:.4f}")

# ----- Step 6: Save model & sample -----
joblib.dump(pipe, "model.joblib")
print("✅ Saved trained model to model.joblib")

X_test['churn'] = y_test.values
X_test.to_csv("sample_test.csv", index=False)
print("✅ Saved sample test dataset to sample_test.csv")
