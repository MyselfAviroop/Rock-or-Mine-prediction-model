import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

# Load sonar dataset
sonar_data = pd.read_csv('sonar data.csv', header=None)

# Separate features and labels
X = sonar_data.drop(columns=60, axis=1)
Y = sonar_data[60]

# Split train/test
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.1, stratify=Y, random_state=1
)

# Build a pipeline: scaling + polynomial features + PCA (optional) + logistic regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)),
    ("pca", PCA(n_components=30)),  # reduce dimensionality for stability
    ("logreg", LogisticRegression(max_iter=500))
])

# Train model
model.fit(X_train, Y_train)

# Evaluate
train_preds = model.predict(X_train)
test_preds = model.predict(X_test)

print("Training Accuracy:", accuracy_score(Y_train, train_preds))
print("Test Accuracy:", accuracy_score(Y_test, test_preds))
print("\nConfusion Matrix:\n", confusion_matrix(Y_test, test_preds))
print("\nClassification Report:\n", classification_report(Y_test, test_preds))

# Cross-validation for stability
cv_scores = cross_val_score(model, X, Y, cv=5)
print("Cross-validation accuracy mean:", cv_scores.mean())

# Predictive system
input_data = (
0.0654,0.0649,0.0737,0.1132,0.2482,0.1257,0.1797,0.0989,0.2460,0.3422,0.2128,0.1377,0.4032,0.5684,0.2398,0.4331,0.5954,0.5772,0.8176,0.8835,0.5248,0.6373,0.8375,0.6699,0.7756,0.8750,0.8300,0.6896,0.3372,0.6405,0.7138,0.8202,0.6657,0.5254,0.2960,0.0704,0.0970,0.3941,0.6028,0.3521,0.3924,0.4808,0.4602,0.4164,0.5438,0.5649,0.3195,0.2484,0.1299,0.0825,0.0243,0.0210,0.0361,0.0239,0.0447,0.0394,0.0355,0.0440,0.0243,0.0098
)

input_data_np = np.asarray(input_data).reshape(1, -1)
prediction = model.predict(input_data_np)

if prediction[0] == 'R':
    print("The object is a Rock")
else:
    print("The object is a Mine")
