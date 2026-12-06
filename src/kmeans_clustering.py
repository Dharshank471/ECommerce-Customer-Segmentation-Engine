import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# ==========================================
# PHASE 8: K-MEANS CUSTOMER CLUSTERING
# STEP 1: PREPARE RFM DATA
# ==========================================

# 1. Load original RFM data
rfm = pd.read_csv(
    "data/processed/rfm_customer_data.csv"
)

# 2. Select features for clustering
features = rfm[
    ["Recency", "Frequency", "Monetary"]
]

# 3. Check the dataset
print("RFM DATA FOR K-MEANS:")
print(features.head())

# 4. Check missing values
print("\nMISSING VALUES:")
print(features.isnull().sum())

# 5. Check statistical summary
print("\nFEATURE SUMMARY:")
print(features.describe())

# 6. Check data shape
print("\nDATA SHAPE:")
print(features.shape)

print("\nK-MEANS DATA PREPARATION COMPLETED!")
from sklearn.preprocessing import StandardScaler


# ==========================================
# STEP 2: LOG TRANSFORMATION
# ==========================================

# Copy original RFM features
transformed_rfm = features.copy()

# Apply log transformation to skewed features
transformed_rfm["Frequency"] = np.log1p(
    transformed_rfm["Frequency"]
)

transformed_rfm["Monetary"] = np.log1p(
    transformed_rfm["Monetary"]
)

print("\nLOG TRANSFORMED RFM DATA:")
print(transformed_rfm.head())

print("\nTRANSFORMED FEATURE SUMMARY:")
print(transformed_rfm.describe())

# ==========================================
# STEP 3: FEATURE SCALING
# ==========================================

# Create StandardScaler object
scaler = StandardScaler()

# Fit and transform the data
scaled_data = scaler.fit_transform(transformed_rfm)

# Convert to DataFrame
scaled_rfm = pd.DataFrame(
    scaled_data,
    columns=transformed_rfm.columns
)

print("\nSCALED RFM DATA:")
print(scaled_rfm.head())

print("\nSCALED FEATURE SUMMARY:")
print(scaled_rfm.describe())

# Save transformed and scaled data
scaled_rfm.to_csv(
    "data/processed/rfm_scaled_features.csv",
    index=False
)

print("\nLOG TRANSFORMATION AND SCALING COMPLETED!")


# ==========================================
# STEP 4: ELBOW METHOD
# ==========================================
# Store inertia values
inertia_values = []

# Test different cluster counts
k_values = range(2, 11)

print("\nELBOW METHOD RESULTS:")

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=3
    )

    kmeans.fit(scaled_rfm)

    inertia_values.append(kmeans.inertia_)

    print(f"K = {k}, Inertia = {kmeans.inertia_:.2f}")


# Plot the Elbow Curve
plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(True)

# Create reports folder if it doesn't exist
os.makedirs("reports", exist_ok=True)

# Save the graph
plt.savefig(
    "reports/elbow_method.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
print("\nELBOW GRAPH SAVED SUCCESSFULLY!")


# ==========================================
# STEP 5: FINAL K-MEANS MODEL
# ==========================================

optimal_k = 4

print("\nTRAINING FINAL K-MEANS MODEL...")

kmeans = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=3,
    max_iter=100,
    algorithm="lloyd"
)

rfm["Cluster"] = kmeans.fit_predict(scaled_rfm)

print("\nK-MEANS CLUSTERING RESULTS:")
print(rfm[["customer_unique_id", "Cluster"]].head(10))

print("\nCUSTOMER COUNT IN EACH CLUSTER:")
print(rfm["Cluster"].value_counts().sort_index())

cluster_summary = rfm.groupby("Cluster").agg(
    Customers=("customer_unique_id", "count"),
    Avg_Recency=("Recency", "mean"),
    Median_Recency=("Recency", "median"),
    Avg_Frequency=("Frequency", "mean"),
    Median_Frequency=("Frequency", "median"),
    Avg_Monetary=("Monetary", "mean"),
    Median_Monetary=("Monetary", "median")
).round(2)

print("\nCLUSTER-WISE BUSINESS SUMMARY:")
print(cluster_summary)

rfm.to_csv(
    "data/processed/kmeans_clustered_customers.csv",
    index=False
)

cluster_summary.to_csv(
    "data/processed/kmeans_cluster_summary.csv"
)

print("\nK-MEANS MODEL COMPLETED SUCCESSFULLY!")
