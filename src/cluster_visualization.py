
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# PHASE 9: K-MEANS CLUSTER VISUALIZATION
# ==========================================

# 1. Load K-Means results
rfm = pd.read_csv(
    "data/processed/kmeans_clustered_customers.csv"
)

summary = pd.read_csv(
    "data/processed/kmeans_cluster_summary.csv"
)

# Create reports folder
os.makedirs("reports", exist_ok=True)

# 2. Customer count by cluster
cluster_counts = rfm["Cluster"].value_counts().sort_index()

plt.figure(figsize=(8, 5))
cluster_counts.plot(kind="bar")

plt.title("Customer Distribution by Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/cluster_customer_distribution.png", dpi=300)
plt.close()

# 3. Average monetary value by cluster
plt.figure(figsize=(8, 5))

plt.bar(
    summary["Cluster"],
    summary["Avg_Monetary"]
)

plt.title("Average Spending by Customer Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Average Monetary Value (R$)")
plt.xticks(summary["Cluster"])
plt.tight_layout()

plt.savefig("reports/cluster_average_spending.png", dpi=300)
plt.close()

# 4. Average recency by cluster
plt.figure(figsize=(8, 5))

plt.bar(
    summary["Cluster"],
    summary["Avg_Recency"]
)

plt.title("Average Recency by Customer Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Average Recency (Days)")
plt.xticks(summary["Cluster"])
plt.tight_layout()

plt.savefig("reports/cluster_average_recency.png", dpi=300)
plt.close()

# 5. Customer behaviour scatter plot
sample_data = rfm.sample(
    n=min(5000, len(rfm)),
    random_state=42
)

plt.figure(figsize=(9, 6))

for cluster in sorted(sample_data["Cluster"].unique()):

    cluster_data = sample_data[
        sample_data["Cluster"] == cluster
    ]

    plt.scatter(
        cluster_data["Recency"],
        cluster_data["Monetary"],
        label=f"Cluster {cluster}",
        alpha=0.5,
        s=15
    )

plt.title("Customer Segmentation: Recency vs Monetary")
plt.xlabel("Recency (Days)")
plt.ylabel("Monetary Value (R$)")
plt.legend()
plt.tight_layout()

plt.savefig("reports/cluster_scatter_plot.png", dpi=300)
plt.close()

print("\nALL CLUSTER VISUALIZATIONS CREATED SUCCESSFULLY!")

print("\nGenerated files:")
print("1. cluster_customer_distribution.png")
print("2. cluster_average_spending.png")
print("3. cluster_average_recency.png")
print("4. cluster_scatter_plot.png")

# ==========================================
# PHASE 10: BUSINESS INSIGHTS
# ==========================================

total_customers = len(rfm)

business_insights = (
    rfm.groupby("Cluster")
    .agg(
        Customers=("customer_unique_id", "count"),
        Average_Spending=("Monetary", "mean"),
        Average_Orders=("Frequency", "mean"),
        Average_Recency=("Recency", "mean")
    )
)

business_insights["Customer_Percentage"] = (
    business_insights["Customers"] / total_customers
) * 100

business_insights = business_insights.round(2)

print("\nCUSTOMER SEGMENTATION BUSINESS INSIGHTS:")
print(business_insights)

business_insights.to_csv(
    "data/processed/business_insights.csv"
)

print("\nBUSINESS INSIGHTS SAVED SUCCESSFULLY!")
