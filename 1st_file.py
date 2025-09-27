import os, zipfile

print("Current working directory:", os.getcwd())

zip_path = "heart+disease.zip"   # if in same folder as your script
# Example alternative:
# zip_path = r"C:\Users\el handsia\Downloads\heart+disease.zip"

if not os.path.exists(zip_path):
    print("File not found:", zip_path)
    print("👉 Move 'heart+disease.zip' into this folder:", os.getcwd())
else:
    os.makedirs("data", exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("data")
    print("Extracted to 'data/' successfully.")
    print("Extracted files:", os.listdir("data"))

#______________________________________________________________________
# Next steps:
#Step 2: Load the Cleveland dataset

import pandas as pd

# Path to the processed Cleveland dataset
data_path = "data/processed.cleveland.data"

# Column names from UCI documentation
columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal", "target"
]

# Load dataset
df = pd.read_csv(data_path, names=columns)

print("Dataset shape:", df.shape)
print(df.head())

#______________________________________________________________________
# Step 3: Data Cleaning and Preprocessing

import numpy as np

# Replace '?' with NaN
df.replace("?", np.nan, inplace=True)

# Convert all columns to numeric (if possible)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Show missing values count
print("Missing values per column:")
print(df.isna().sum())

#________________________________________________________________________
# Step 4: Handle Missing Values
from sklearn.impute import SimpleImputer

# Features and target
X = df.drop("target", axis=1)
y = df["target"]

# 1. Impute missing numeric values with median
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

# Rebuild DataFrame
X = pd.DataFrame(X_imputed, columns=X.columns)

# 2. Convert target to binary (in dataset 0 = no disease, 1–4 = disease)
y = y.apply(lambda v: 1 if v > 0 else 0)

print("Shape after imputation:", X.shape)
print("Any NaNs left?", X.isna().sum().sum())
print("Target distribution:")
print(y.value_counts())

#________________________________________________________________________
# Step 5: Feature Scaling and Train-Test Split
from sklearn.preprocessing import StandardScaler

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Rebuild as DataFrame
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Combine with target
cleaned_df = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)

# Save to CSV
cleaned_df.to_csv("data/cleaned_heart.csv", index=False)

print("Cleaned and scaled dataset saved to data/cleaned_heart.csv")
print("Shape:", cleaned_df.shape)
print(cleaned_df.head())
#______________________________________________________________________