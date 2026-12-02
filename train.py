from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, recall_score, precision_score
import json
import pandas as pd
import joblib

threshold = 0.08

data =  pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
data['TotalCharges'] = data['TotalCharges'].fillna(0)

churn_map = {'Yes' : 1,
             'No' : 0}

data['Churn_num'] = data['Churn'].map(churn_map)

x = data.drop(['customerID', 'Churn', 'Churn_num'], axis=1)
y = data['Churn_num']

numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
non_numeric = x.select_dtypes(include=[
    'object', 'string'
])
non_numeric_cols = non_numeric.columns.to_list()

transformer =  ColumnTransformer(transformers=[
    ('categorical', OneHotEncoder( handle_unknown='ignore', sparse_output=False), non_numeric_cols),
    ('numeric', StandardScaler(), numeric_cols)
], remainder='passthrough')

model = LogisticRegression(max_iter=1000)

model_pipeline = Pipeline(steps=[
    ('transformer', transformer),
    ('model', model)
])

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1, stratify=y)

model_pipeline.fit(x_train, y_train)

probs = model_pipeline.predict_proba(x_test)[:,1]
preds = (probs >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
recall = recall_score(y_test, preds)
precision = precision_score(y_test, preds)
cost = fn * 500 + fp * 50

print('recall: ', recall)
print('precision: ', precision)
print('cost: ', cost)
print('tn, fp, fn, tp:', tn, fp, fn, tp)

joblib.dump(model_pipeline, 'models/churn_pipeline.joblib')

with open('models/threshold.json', 'w') as f:
    json.dump({'threshold': threshold}, f)