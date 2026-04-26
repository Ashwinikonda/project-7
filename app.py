# ==============================
# House Price Prediction Project
# ==============================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("house_price_regression_dataset.csv")

# ==============================
# Data Exploration
# ==============================
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())

# Handle Missing Values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Remove Duplicates
df.drop_duplicates(inplace=True)

# ==============================
# EDA
# ==============================
plt.figure(figsize=(6,4))
sns.histplot(df['House_Price'], kde=True)
plt.title("Distribution of House Prices")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x=df['House_Price'])
plt.title("Boxplot of House Prices")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x='Square_Footage', y='House_Price', data=df)
plt.title("Square Footage vs House Price")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# Bedrooms vs House Price
plt.figure(figsize=(6,4))
sns.barplot(x='Num_Bedrooms', y='House_Price', data=df)
plt.title("Bedrooms vs House Price")
plt.show()

# Average Price by Bedrooms
plt.figure(figsize=(6,4))
df.groupby("Num_Bedrooms")["House_Price"].mean().plot(kind="bar")
plt.title("Average House Price by Number of Bedrooms")
plt.xlabel("Bedrooms")
plt.ylabel("Average Price")
plt.show()

# ==============================
# Preprocessing
# ==============================
from sklearn.preprocessing import StandardScaler

X = df.drop("House_Price", axis=1)
y = df["House_Price"]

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
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(),
    "Gradient Boosting": GradientBoostingRegressor(),
    "KNN": KNeighborsRegressor(),
    "SVM": SVR()
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    score = r2_score(y_test, predictions)

    results[name] = score
    print(f"{name} R2 Score: {score}")

# ==============================
# Model Comparison (FIXED POSITION)
# ==============================
plt.figure(figsize=(6,4))
plt.bar(results.keys(), results.values())
plt.xticks(rotation=45)
plt.title("Model Comparison (R2 Score)")
plt.ylabel("R2 Score")
plt.show()

# ==============================
# Best Model
# ==============================
best_model_name = max(results, key=results.get)
print("\nBest Model:", best_model_name)

# ==============================
# Cross Validation
# ==============================
from sklearn.model_selection import cross_val_score

rf = RandomForestRegressor()
scores = cross_val_score(rf, X_scaled, y, cv=5)

print("Cross Validation Scores:", scores)
print("Average Score:", scores.mean())

# ==============================
# Hyperparameter Tuning
# ==============================
from sklearn.model_selection import GridSearchCV

params = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10, 20]
}

grid = GridSearchCV(RandomForestRegressor(), params, cv=3)
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)

# Train Final Model
best_rf = RandomForestRegressor(
    n_estimators=grid.best_params_['n_estimators'],
    max_depth=grid.best_params_['max_depth']
)

best_rf.fit(X_train, y_train)
y_pred_final = best_rf.predict(X_test)

print("Final R2 Score:", r2_score(y_test, y_pred_final))

# ==============================
# Save Model
# ==============================
import pickle

pickle.dump(best_rf, open("house_price_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Model saved successfully!")