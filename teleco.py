import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from xgboost import XGBClassifier

# ── 1. Load ───────────────────────────────────────────────
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print(df.shape)
print(df['Churn'].value_counts())   # see the imbalance

# ── 2. EDA ────────────────────────────────────────────────
# Churn rate
churn_rate = df['Churn'].value_counts(normalize=True) * 100
plt.pie(churn_rate, labels=['No churn','Churned'],
        autopct='%1.1f%%', colors=['#42A5F5','#EF5350'])
plt.title('Customer churn rate')
plt.savefig('churn_rate.png')
plt.show()

# Churn by contract type
sns.countplot(x='Contract', hue='Churn', data=df, palette='Set2')
plt.title('Churn by contract type')
plt.savefig('churn_contract.png')
plt.show()

# Tenure vs churn
sns.histplot(data=df, x='tenure', hue='Churn', bins=30, palette='Set1')
plt.title('Tenure distribution by churn')
plt.savefig('tenure_churn.png')
plt.show()

df.drop('customerID', axis=1, inplace=True)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

df = df.fillna(df.median(numeric_only=True))

df['Churn'] = (df['Churn'] == 'Yes').astype(int)

binary_cols = ['gender','Partner','Dependents','PhoneService',
               'PaperlessBilling']
for col in binary_cols:
    df[col] = LabelEncoder().fit_transform(df[col])


df = pd.get_dummies(df, drop_first=True)


scaler = StandardScaler()
df[['tenure','MonthlyCharges','TotalCharges']] = scaler.fit_transform(
    df[['tenure','MonthlyCharges','TotalCharges']]
)
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost':             XGBClassifier(eval_metric='logloss', random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    auc   = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    print(f"\n{name} — ROC-AUC: {auc:.3f}")
    print(classification_report(y_test, preds,
                                target_names=['No Churn','Churned']))

best = models['XGBoost']
cm   = confusion_matrix(y_test, best.predict(X_test))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Churn','Churned'],
            yticklabels=['No Churn','Churned'])
plt.title('XGBoost confusion matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png')
plt.show()

fpr, tpr, _ = roc_curve(y_test, best.predict_proba(X_test)[:,1])
plt.plot(fpr, tpr, color='#1976D2', label=f'AUC = {auc:.3f}')
plt.plot([0,1],[0,1],'--', color='gray')
plt.title('ROC curve — XGBoost')
plt.xlabel('False positive rate')
plt.ylabel('True positive rate')
plt.legend()
plt.savefig('roc_curve.png')
plt.show()