
import pandas as pd
import os

# ==========================================
# PHASE 7: CUSTOMER SEGMENTATION
# ==========================================

# 1. Load scored customer data

input_path = "data/processed/rfm_scored_customers.csv"

rfm = pd.read_csv(input_path)

print("LOADED RFM SCORED DATA:")
print(rfm.head())

print("\nINPUT DATA SHAPE:")
print(rfm.shape)

# 2. Validate required columns

required_columns = [
    "customer_unique_id",
    "Recency",
    "Frequency",
    "Monetary",
    "R_score",
    "F_score",
    "M_score"
]

missing_columns = [
    col for col in required_columns
    if col not in rfm.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# 3. Check missing values

print("\nMISSING VALUES:")
print(rfm[required_columns].isnull().sum())

if rfm[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values detected in required columns."
    )

# 4. Define customer segmentation rules

def segment_customer(row):

    R = row["R_score"]
    F = row["F_score"]
    M = row["M_score"]

    if R >= 4 and F >= 3 and M >= 4:
        return "Champions"

    elif R >= 3 and F >= 3:
        return "Loyal Customers"

    elif R >= 4 and F == 2:
        return "Potential Loyalists"

    elif R >= 4 and F == 1:
        return "Recent One-Time Customers"

    elif R <= 2 and F >= 2:
        return "At Risk"

    elif R <= 2 and F == 1:
        return "Hibernating"

    else:
        return "Needs Attention"

# 5. Apply segmentation rules

rfm["Customer_Segment"] = rfm.apply(
    segment_customer,
    axis=1
)

# 6. Validate segmentation

print("\nSEGMENTATION VALIDATION:")

print(
    "Customers before segmentation:",
    len(rfm)
)

print(
    "Customers after segmentation:",
    rfm["Customer_Segment"].notna().sum()
)

print(
    "Unassigned customers:",
    rfm["Customer_Segment"].isna().sum()
)

assert rfm["Customer_Segment"].notna().all(), (
    "Some customers were not assigned a segment."
)

# 7. Display segmented customer data

print("\nSEGMENTED CUSTOMER DATA:")

print(
    rfm[
        [
            "customer_unique_id",
            "Recency",
            "Frequency",
            "Monetary",
            "R_score",
            "F_score",
            "M_score",
            "Customer_Segment"
        ]
    ].head(15)
)

# 8. Count customers in each segment

print("\nCUSTOMER SEGMENT DISTRIBUTION:")

segment_counts = rfm["Customer_Segment"].value_counts()

print(segment_counts)

# 9. Calculate segment percentages

print("\nSEGMENT PERCENTAGES:")

segment_percentage = (
    segment_counts / len(rfm) * 100
)

print(segment_percentage.round(2))

# 10. Calculate average RFM values by segment

print("\nSEGMENT-WISE BUSINESS SUMMARY:")

segment_summary = (
    rfm.groupby("Customer_Segment")
    .agg(
        Customers=("customer_unique_id", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean")
    )
    .round(2)
)

print(segment_summary)

# 11. Verify total customer count

assert segment_counts.sum() == len(rfm), (
    "Customer count mismatch!"
)

# 12. Save segmented customer data

output_path = "data/processed/segmented_customers.csv"

os.makedirs(
    os.path.dirname(output_path),
    exist_ok=True
)

rfm.to_csv(
    output_path,
    index=False
)

print("\nSAVED FILE:", output_path)

print("\nCUSTOMER SEGMENTATION COMPLETED!")
