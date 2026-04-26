import pandas as pd
import numpy as np
import pickle

# Load Dataset
df = pd.read_csv("house_price_regression_dataset.csv")

# ==============================
# Data Preprocessing
# ==============================

# Handle Missing Values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Remove Duplicates
df.drop_duplicates(inplace=True)

# ==============================
# Features & Target
# ==============================

X = df.drop("House_Price", axis=1)
y = df["House_Price"]

# ==============================
# Scaling
# ==============================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================
# Train-Test Split
# ==============================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ==============================
# Model Training
# ==============================

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

# Hyperparameter tuning
params = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10, 20]
}

grid = GridSearchCV(RandomForestRegressor(), params, cv=3)
grid.fit(X_train, y_train)

# Best model
best_rf = RandomForestRegressor(
    n_estimators=grid.best_params_['n_estimators'],
    max_depth=grid.best_params_['max_depth']
)

best_rf.fit(X_train, y_train)

# Evaluation
y_pred = best_rf.predict(X_test)
print("Final R2 Score:", r2_score(y_test, y_pred))

# ==============================
# Save Model
# ==============================

pickle.dump(best_rf, open("house_price_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("features.pkl", "wb"))

print("✅ Model, scaler, and features saved!")