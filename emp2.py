

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

print("Loading dataset...")
data = pd.read_csv('dataset/WA_Fn-UseC_-HR-Employee-Attrition.csv')

print("Dataset shape:", data.shape)
print(data.head())


le = LabelEncoder()
data['Attrition'] = le.fit_transform(data['Attrition'])  


if 'EmployeeNumber' in data.columns:
    data = data.drop('EmployeeNumber', axis=1)
if 'Over18' in data.columns:
    data = data.drop('Over18', axis=1)
if 'EmployeeCount' in data.columns:
    data = data.drop('EmployeeCount', axis=1)
if 'StandardHours' in data.columns:
    data = data.drop('StandardHours', axis=1)

data = pd.get_dummies(data, drop_first=True)


X = data.drop('Attrition', axis=1)
y = data['Attrition']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\nBuilding ANN model...")

model = Sequential()

model.add(Dense(units=64, activation='relu', input_dim=X_train.shape[1]))
model.add(Dense(units=32, activation='relu'))
model.add(Dense(units=16, activation='relu'))

model.add(Dense(units=1, activation='sigmoid'))


model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nTraining ANN model...")
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

print("\nEvaluating model...")

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "="*50)
print("ANN MODEL RESULTS")
print("="*50)
print(f"Accuracy: {accuracy*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\n" + "="*50)
print("ANN MINI PROJECT COMPLETE!")
print("="*50)