import os, zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, chi2
from sklearn.linear_model import LogisticRegression

# ---------------------------
# Step 1: Unzip dataset
# ---------------------------
print("Current working directory:", os.getcwd())

zip_path = "heart+disease.zip"
if os.path.exists(zip_path):
    os.makedirs("data", exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("data")
    print("Extracted to 'data/' successfully.")
    print("Extracted files:", os.listdir("data"))

# ---------------------------
# Step 1: Load and clean Cleveland dataset
# ---------------------------
data_path = "data/processed.cleveland.data"
columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal", "target"
]
df = pd.read_csv(data_path, names=columns)
print("Dataset shape:", df.shape)

# Replace '?' with NaN
df.replace("?", np.nan, inplace=True)

# Convert to numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Show missing values
print("Missing values per column:")
print(df.isna().sum())

# Impute missing values
X = df.drop("target", axis=1)
y = df["target"].apply(lambda v: 1 if v > 0 else 0)

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)
X = pd.DataFrame(X_imputed, columns=X.columns)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Save cleaned dataset
cleaned_df = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)
os.makedirs("data", exist_ok=True)
cleaned_df.to_csv("data/cleaned_heart.csv", index=False)

# ✅ Preview cleaned dataset
print("\nCleaned and scaled dataset saved to data/cleaned_heart.csv")
print("Shape:", cleaned_df.shape)
print("First 5 rows:")
print(cleaned_df.head())

# ---------------------------
# Step 2: PCA (Dimensionality Reduction)
# ---------------------------
X = cleaned_df.drop("target", axis=1)
y = cleaned_df["target"]

# Apply PCA (retain 95% variance)
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X)

print("\nOriginal shape:", X.shape)
print("Reduced shape (95% variance):", X_pca.shape)

# Save PCA model
os.makedirs("models", exist_ok=True)
joblib.dump(pca, "models/pca.pkl")
print("PCA model saved to models/pca.pkl")

# Plot cumulative explained variance
plt.figure(figsize=(8,5))
plt.plot(range(1, len(pca.explained_variance_ratio_)+1),
         pca.explained_variance_ratio_.cumsum(), marker="o")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA - Variance Explained")
plt.grid(True)
os.makedirs("results", exist_ok=True)
plt.savefig("results/pca_variance.png")
plt.close()


# Scatter plot of first 2 components
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=y, cmap="bwr", alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA - First Two Components")
plt.colorbar(label="Target (0=no disease, 1=disease)")
plt.savefig("results/pca_scatter.png")
plt.close()


# ---------------------------
# Step 3: Feature Selection
# ---------------------------
print("\n--- Starting Step 3: Feature Selection ---", flush=True)

# 1) Random Forest Feature Importance
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X, y)

importances = rf.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)

print("\nRandom Forest - Top Features:", flush=True)
print(feat_imp.head(10), flush=True)

# 2) Recursive Feature Elimination (RFE) with Logistic Regression
lr = LogisticRegression(max_iter=2000, solver="liblinear")
rfe = RFE(lr, n_features_to_select=8)
rfe.fit(X, y)

selected_features_rfe = X.columns[rfe.support_]
print("\nRFE Selected Features (Logistic Regression):", flush=True)
print(selected_features_rfe.tolist(), flush=True)

# 3) Chi-Square Test (SelectKBest)
# Use original (non-scaled) imputed data for chi2
X_nonneg = pd.DataFrame(X_imputed, columns=X.columns)

chi_selector = SelectKBest(score_func=chi2, k=8)
chi_selector.fit(X_nonneg, y)

chi_scores = pd.Series(chi_selector.scores_, index=X_nonneg.columns).sort_values(ascending=False)
print("\nChi-Square - Top Features:", flush=True)
print(chi_scores.head(10), flush=True)


# Save feature selection results
os.makedirs("results", exist_ok=True)
feat_imp.to_csv("results/rf_feature_importances.csv")
chi_scores.to_csv("results/chi2_scores.csv")

print("\nFeature selection results saved in 'results/' folder", flush=True)

# __________________________________________________________________________________
# Step 4: Model Training and Evaluation
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

print("\n--- Starting Step 4: Supervised Models ---", flush=True)

# Reload cleaned dataset
df_clean = pd.read_csv("data/cleaned_heart.csv")
X = df_clean.drop("target", axis=1)
y = df_clean["target"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, solver="liblinear"),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": SVC(probability=True, random_state=42)
}

results = {}

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    
    results[name] = {
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1": f1_score(y_test, preds),
        "ROC-AUC": roc_auc_score(y_test, probs)
    }

# Show results as DataFrame
results_df = pd.DataFrame(results).T
print("\nModel Performance:")
print(results_df)

# Save results
results_df.to_csv("results/supervised_models_performance.csv")

# Plot ROC curves
plt.figure(figsize=(8,6))
for name, model in models.items():
    probs = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, probs):.2f})")

plt.plot([0,1], [0,1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Supervised Models")
plt.legend()
plt.grid(True)
plt.savefig("results/roc_curves.png")
plt.close()


print("\nSupervised learning results saved to results/supervised_models_performance.csv")

# __________________________________________________________________________________
# Step 5: Unsupervised Learning
print("\n--- Starting Step 5: Unsupervised Learning ---", flush=True)

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

# Reload cleaned dataset
df_clean = pd.read_csv("data/cleaned_heart.csv")
X = df_clean.drop("target", axis=1)
y = df_clean["target"]

# ---------------------------
# KMeans Clustering
# ---------------------------
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X)

# Evaluate clustering
ari_kmeans = adjusted_rand_score(y, kmeans_labels)
print(f"\nKMeans Adjusted Rand Index (vs true labels): {ari_kmeans:.4f}")

# Save cluster assignments
df_clean["kmeans_cluster"] = kmeans_labels
df_clean.to_csv("data/heart_with_clusters.csv", index=False)

# Plot KMeans clusters in PCA space
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X)

plt.figure(figsize=(8,6))
plt.scatter(X_pca_2d[:,0], X_pca_2d[:,1], c=kmeans_labels, cmap="coolwarm", alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("KMeans Clustering (k=2) in PCA Space")
plt.colorbar(label="Cluster")
plt.savefig("results/kmeans_clusters.png")
plt.close()

# ---------------------------
# Hierarchical Clustering
# ---------------------------
hc = AgglomerativeClustering(n_clusters=2)
hc_labels = hc.fit_predict(X)

# Evaluate clustering
ari_hc = adjusted_rand_score(y, hc_labels)
print(f"Hierarchical Clustering Adjusted Rand Index (vs true labels): {ari_hc:.4f}")

# Plot Hierarchical clusters in PCA space
plt.figure(figsize=(8,6))
plt.scatter(X_pca_2d[:,0], X_pca_2d[:,1], c=hc_labels, cmap="viridis", alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Hierarchical Clustering (k=2) in PCA Space")
plt.colorbar(label="Cluster")
plt.savefig("results/hierarchical_clusters.png")
plt.close()

print("\nUnsupervised learning results saved to results/ folder and data/heart_with_clusters.csv")

# __________________________________________________________________________________
# Step 6: Hyperparameter Tuning
print("\n--- Starting Step 6: Hyperparameter Tuning ---", flush=True)

from sklearn.model_selection import GridSearchCV

# Reload cleaned dataset
df_clean = pd.read_csv("data/cleaned_heart.csv")
X = df_clean.drop("target", axis=1)
y = df_clean["target"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---------------------------
# Logistic Regression Tuning
# ---------------------------
log_reg = LogisticRegression(max_iter=2000, solver="liblinear")

param_grid_lr = {
    "penalty": ["l1", "l2"],
    "C": [0.01, 0.1, 1, 10, 100]
}

grid_lr = GridSearchCV(log_reg, param_grid_lr, cv=5, scoring="f1", n_jobs=-1)
grid_lr.fit(X_train, y_train)

print("\nBest Logistic Regression Params:", grid_lr.best_params_)
print("Best Logistic Regression F1 Score:", grid_lr.best_score_)

# ---------------------------
# Random Forest Tuning
# ---------------------------
rf = RandomForestClassifier(random_state=42)

param_grid_rf = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

grid_rf = GridSearchCV(rf, param_grid_rf, cv=5, scoring="f1", n_jobs=-1)
grid_rf.fit(X_train, y_train)

print("\nBest Random Forest Params:", grid_rf.best_params_)
print("Best Random Forest F1 Score:", grid_rf.best_score_)

# ---------------------------
# Select Best Model
# ---------------------------
best_model = grid_rf.best_estimator_ if grid_rf.best_score_ > grid_lr.best_score_ else grid_lr.best_estimator_

# Save final model
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/final_model.pkl")
print("\nFinal model saved as models/final_model.pkl")
