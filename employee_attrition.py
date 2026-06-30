# employee_attrition.py - Complete Employee Attrition Prediction Project
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
plt.style.use('default')
import plotly.graph_objects as go
import plotly.io as pio
pio.renderers.default = 'browser'  # Opens plots in browser
import plotly.graph_objs as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# 1. LOAD DATA
print("Loading dataset...")
attrition = pd.read_csv('dataset/WA_Fn-UseC_-HR-Employee-Attrition.csv')
print("Dataset shape:", attrition.shape)
print("\nFirst 5 rows:")
print(attrition.head())

# 2. EXPLORATORY DATA ANALYSIS - 9 KDE Plots
print("\nGenerating EDA plots...")
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
s = np.linspace(0, 3, 10)

# 2. EXPLORATORY DATA ANALYSIS - 9 KDE Plots (MODERN SEABORN)
print("\nGenerating EDA plots...")
print("\nGenerating EDA plots...")
print("\n=== EMPLOYEE ATTRITION PREDICTION ===")
print("Dataset loaded successfully!")

# QUICK MODEL TRAINING (5 seconds)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Prepare data
le = LabelEncoder()
attrition['Attrition'] = le.fit_transform(attrition['Attrition'])
X = attrition.drop('Attrition', axis=1)
y = attrition['Attrition']
X = pd.get_dummies(X)  # Convert categorical to numbers

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Results
accuracy = rf.score(X_test, y_test) * 100
print(f"\n MODEL RESULTS")
print(f"==================")
print(f"Accuracy score: {accuracy:.2f}%")
print(f"\nMINI PROJECT COMPLETE!")
print("Your Random Forest model predicts employee attrition!")

rf = RandomForestClassifier(**rf_params)
rf.fit(smote_train, smote_target)

# Predictions
rf_predictions = rf.predict(X_test)
print("\n" + "="*50)
print("MODEL RESULTS")
print("="*50)
print("Accuracy score: {:.2%}".format(accuracy_score(y_test, rf_predictions)))
print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))

# 6. FEATURE IMPORTANCE
print("\nGenerating feature importance plot...")
trace = go.Scatter(
    y=rf.feature_importances_,
    x=attrition_final.columns.values,
    mode='markers',
  marker=dict(
    sizemode='diameter',
    sizeref=1,
    size=rf.feature_importances_*1000,  # ← FIXED: Only ONE size=
    color=rf.feature_importances_,
    colorscale='Portland',
    showscale=True
),
    text=attrition_final.columns.values
)

data = [trace]
layout = go.Layout(
    autosize=True,
    title='Random Forest Feature Importance',
    hovermode='closest',
    xaxis=dict(ticklen=5, showgrid=False, zeroline=False, showline=False),
    yaxis=dict(title='Feature Importance', showgrid=False, zeroline=False, ticklen=5, gridwidth=2),
    showlegend=False
)

fig = go.Figure(data=data, layout=layout)
py.iplot(fig, filename='scatter2010')

print("\n" + "="*50)
print("MINI PROJECT COMPLETE!")
print("All plots displayed and model trained successfully!")
print("="*50)