
import pandas as pd

# ==========================================
# PHASE 7: CUSTOMER SEGMENTATION
# ==========================================

# 1. Load scored customer data
rfm = pd.read_csv(
    "data/processed/rfm_scored_customers.csv"
)

print("LOADED RFM SCORED DATA:")
print(rfm.head())

# 2. Define customer segmentation rules

def segment_customer(row):

    R = row["R_score"]
    F = row["F_score"]
    M = row["M_score"]

    if R >= 4 and F >= 4 and M >= 4:
        return "Champions"

    elif F >= 4 and R >= 3:
        return "Loyal Customers"

    elif R >= 4 and F >= 2:
        return "Potential Loyalists"

    elif R <= 2 and F >= 3:
        return "At Risk"

    elif R <= 2 and F <= 2:
        return "Hibernating"

    else:
        return "Needs Attention"


# 3. Apply segmentation rules
rfm["Customer_Segment"] = rfm.apply(
    segment_customer,
    axis=1
)

# 4. Display segmented customer data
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

# 5. Count customers in each segment
print("\nCUSTOMER SEGMENT DISTRIBUTION:")
print(
    rfm["Customer_Segment"]
    .value_counts()
)

# 6. Calculate segment percentages
print("\nSEGMENT PERCENTAGES:")

segment_percentage = (
    rfm["Customer_Segment"]
    .value_counts(normalize=True) * 100
)

print(segment_percentage.round(2))

# 7. Calculate average RFM values by segment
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

# 8. Save segmented customer data
rfm.to_csv(
    "data/processed/segmented_customers.csv",
    index=False
)

print("\nCUSTOMER SEGMENTATION COMPLETED!")
