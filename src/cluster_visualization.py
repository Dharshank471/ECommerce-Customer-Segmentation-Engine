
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

# 2. Validate required columns

required_rfm_columns = [
    "customer_unique_id",
    "Recency",
    "Frequency",
    "Monetary",
    "Cluster"
]

required_summary_columns = [
    "Cluster",
    "Customers",
    "Avg_Recency",
    "Avg_Frequency",
    "Avg_Monetary"
]

for col in required_rfm_columns:
    if col not in rfm.columns:
        raise ValueError(f"Missing column in RFM data: {col}")

for col in required_summary_columns:
    if col not in summary.columns:
        raise ValueError(f"Missing column in summary: {col}")

if rfm[required_rfm_columns].isnull().any().any():
    raise ValueError("Missing values detected in clustering data.")

# 3. Assign business-friendly cluster names

cluster_names = {
    0: "Recent Low-Spending Customers",
    1: "Lapsed Customers",
    2: "Repeat High-Value Customers",
    3: "High-Value One-Time Customers"
}

rfm["Cluster_Name"] = rfm["Cluster"].map(cluster_names)
summary["Cluster_Name"] = summary["Cluster"].map(cluster_names)

if rfm["Cluster_Name"].isnull().any():
    raise ValueError("Some clusters do not have assigned names.")

# Create reports folder

os.makedirs("reports", exist_ok=True)

# ==========================================
# 4. CUSTOMER DISTRIBUTION BY CLUSTER
# ==========================================

cluster_counts = (
    rfm.groupby(["Cluster", "Cluster_Name"])
    .size()
    .reset_index(name="Customers")
)

cluster_counts["Percentage"] = (
    cluster_counts["Customers"] / len(rfm) * 100
)

plt.figure(figsize=(11, 6))

bars = plt.bar(
    cluster_counts["Cluster_Name"],
    cluster_counts["Customers"]
)

plt.title("Customer Distribution by Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=20, ha="right")

plt.bar_label(
    bars,
    labels=[
        f"{count:,}\n({percentage:.1f}%)"
        for count, percentage in zip(
            cluster_counts["Customers"],
            cluster_counts["Percentage"]
        )
    ],
    padding=3
)

plt.tight_layout()

plt.savefig(
    "reports/cluster_customer_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 5. AVERAGE MONETARY VALUE BY CLUSTER
# ==========================================

plt.figure(figsize=(11, 6))

bars = plt.bar(
    summary["Cluster_Name"],
    summary["Avg_Monetary"]
)

plt.title("Average Spending by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Monetary Value (R$)")
plt.xticks(rotation=20, ha="right")

plt.bar_label(
    bars,
    fmt="R$%.2f",
    padding=3
)

plt.tight_layout()

plt.savefig(
    "reports/cluster_average_spending.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 6. AVERAGE RECENCY BY CLUSTER
# ==========================================

plt.figure(figsize=(11, 6))

bars = plt.bar(
    summary["Cluster_Name"],
    summary["Avg_Recency"]
)

plt.title("Average Days Since Last Purchase")
plt.xlabel("Customer Segment")
plt.ylabel("Average Recency (Days)")
plt.xticks(rotation=20, ha="right")

plt.bar_label(
    bars,
    fmt="%.1f days",
    padding=3
)

plt.tight_layout()

plt.savefig(
    "reports/cluster_average_recency.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 7. CUSTOMER BEHAVIOUR SCATTER PLOT
# ==========================================

sample_data = rfm.sample(
    n=min(5000, len(rfm)),
    random_state=42
)

plt.figure(figsize=(10, 7))

for cluster in sorted(sample_data["Cluster"].unique()):

    cluster_data = sample_data[
        sample_data["Cluster"] == cluster
    ]

    plt.scatter(
        cluster_data["Recency"],
        cluster_data["Monetary"],
        label=cluster_names[cluster],
        alpha=0.5,
        s=15
    )

plt.title("Customer Segmentation: Recency vs Monetary")
plt.xlabel("Recency (Days)")
plt.ylabel("Monetary Value (R$)")
plt.legend(title="Customer Segments")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/cluster_scatter_plot.png",
    dpi=300,
    bbox_inches="tight"
)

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
        Customer_Segment=("Cluster_Name", "first"),
        Customers=("customer_unique_id", "count"),
        Average_Spending=("Monetary", "mean"),
        Median_Spending=("Monetary", "median"),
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

# Save business insights

os.makedirs("data/processed", exist_ok=True)

business_insights.to_csv(
    "data/processed/business_insights.csv"
)

print("\nBUSINESS INSIGHTS SAVED SUCCESSFULLY!")
print("\nVISUALIZATION AND BUSINESS INSIGHTS COMPLETED!")
