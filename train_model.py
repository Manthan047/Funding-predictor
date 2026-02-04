# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Data Loading and Initial Preprocessing
try:
    # Load the dataset
    df = pd.read_csv(r"E:\DAV PROJECT\DAV project excel.csv")
    print("Data loaded successfully!")
    print(f"Initial shape: {df.shape}")
except Exception as e:
    print(f"Error loading data: {str(e)}")
    
    # Clean column names and rename amount column
df.columns = df.columns.str.strip()
df = df.rename(columns={'Amount in USD': 'amount_usd'})

print("Column names after cleaning:")
print(df.columns.tolist())

# Data Cleaning and Preprocessing

# Clean amount column
def clean_amount(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, str):
        x = x.replace(',', '')
        try:
            return float(x)
        except:
            return np.nan
    return x

df['amount_usd'] = df['amount_usd'].apply(clean_amount)

# Convert date column to datetime with error handling
df['Date dd/mm/yyyy'] = pd.to_datetime(df['Date dd/mm/yyyy'], format='%d-%m-%Y', errors='coerce')

# Extract date features
df['year'] = df['Date dd/mm/yyyy'].dt.year
df['month'] = df['Date dd/mm/yyyy'].dt.month
df['day'] = df['Date dd/mm/yyyy'].dt.day

# Handle missing values
print("\nMissing values before handling:")
print(df.isnull().sum())

# Impute missing values
df['amount_usd'] = df['amount_usd'].fillna(df['amount_usd'].median())  # Impute missing target values
df = df.apply(lambda col: col.fillna(col.mode()[0]) if col.dtype == 'object' else col.fillna(col.median()))  # Impute missing for other columns

# Remove duplicates
df = df.drop_duplicates()

# Handle outliers for numerical columns
numerical_features = df.select_dtypes(include=['float64', 'int64']).columns
Q1 = df[numerical_features].quantile(0.25)
Q3 = df[numerical_features].quantile(0.75)
IQR = Q3 - Q1

# Create mask for outliers
outlier_mask = ~((df[numerical_features] < (Q1 - 1.5 * IQR)) | (df[numerical_features] > (Q3 + 1.5 * IQR))).any(axis=1)
df = df[outlier_mask]


print(f"Shape after removing outliers: {df.shape}")

# Feature Engineering and Model Preparation

# Define categorical features
categorical_features = ['Industry Vertical', 'SubVertical', 'City  Location', 'InvestmentnType']

# Clean categorical features
df[categorical_features] = df[categorical_features].apply(lambda x: x.str.strip() if x.dtype == "object" else x)

# Prepare feature sets
X = df[numerical_features.tolist() + categorical_features]
y = df['amount_usd']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Create preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Create model pipeline
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])

# Model Training with GridSearchCV

# Define hyperparameter grid
param_grid = {
    'regressor__n_estimators': [50, 100],
    'regressor__max_depth': [None, 10, 20],
    'regressor__min_samples_split': [2, 5],
    'regressor__min_samples_leaf': [1, 2],
    'regressor__max_features': ['auto', 'sqrt']
}

# Set up GridSearchCV
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=3,
    n_jobs=-1,
    verbose=1,
    scoring='neg_mean_squared_error'
)

# Fit the grid search
print("Starting GridSearchCV...")
grid_search.fit(X_train, y_train)
print("GridSearchCV completed!")

# Print best parameters and score
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best cross-validation score (negative MSE): {grid_search.best_score_:.2f}")

# Get best model predictions
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

# Calculate metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Print performance metrics
print("\nPerformance Metrics on Test Set:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.2f}")

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Funding Amount')
plt.ylabel('Predicted Funding Amount')
plt.title('Actual vs Predicted Funding Amount')
plt.show()

def predict_funding(industry, subvertical, city, investment_type, year, month, day):
    # Create a DataFrame with the same structure as training data
    input_data = pd.DataFrame([{
        'Industry Vertical': industry,
        'SubVertical': subvertical,
        'City  Location': city,
        'InvestmentnType': investment_type,
        'year': year,
        'month': month,
        'day': day
    }])

    # Fill missing numerical columns if any
    for col in numerical_features:
        if col not in input_data.columns:
            input_data[col] = 0  # or appropriate default

    # Predict using the trained model pipeline
    prediction = best_model.predict(input_data)[0]
    print(f"✅ Predicted Funding Amount: ${prediction:,.2f}")


import joblib

# Save the best model to a file
joblib.dump(grid_search.best_estimator_, 'funding_predictor_model.pkl')
print("✅ Model saved as funding_predictor_model.pkl")
