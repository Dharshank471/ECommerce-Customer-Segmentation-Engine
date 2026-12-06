
import pandas as pd
import numpy as np

# ==========================================
# PHASE 6: RFM CUSTOMER SCORING
# ==========================================

# 1. Load RFM dataset
rfm = pd.read_csv(
    "data/processed/rfm_customer_data.csv"
)

print("ORIGINAL RFM DATA:")
print(rfm.head())

# 2. Calculate percentile ranks
# This approach handles repeated values,
# especially Frequency = 1.

rfm["R_rank"] = rfm["Recency"].rank(pct=True)
rfm["F_rank"] = rfm["Frequency"].rank(pct=True)
rfm["M_rank"] = rfm["Monetary"].rank(pct=True)

# 3. Assign scores from 1 to 5
# Lower Recency days = better score.
# Higher Frequency and Monetary = better scores.

rfm["R_score"] = (
    6 - np.ceil(rfm["R_rank"] * 5)
).clip(1, 5).astype(int)

rfm["F_score"] = (
    np.ceil(rfm["F_rank"] * 5)
).clip(1, 5).astype(int)

rfm["M_score"] = (
    np.ceil(rfm["M_rank"] * 5)
).clip(1, 5).astype(int)

# 4. Create combined RFM score
rfm["RFM_score"] = (
    rfm["R_score"].astype(str)
    + rfm["F_score"].astype(str)
    + rfm["M_score"].astype(str)
)

# 5. Calculate total RFM score
rfm["RFM_total"] = (
    rfm["R_score"]
    + rfm["F_score"]
    + rfm["M_score"]
)

# 6. Display scored customer data
print("\nRFM SCORED DATA:")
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
            "RFM_score",
            "RFM_total"
        ]
    ].head(10)
)

# 7. Score distribution
print("\nRFM SCORE DISTRIBUTION:")
print(rfm["RFM_total"].value_counts().sort_index())

# 8. Save scored dataset
rfm.to_csv(
    "data/processed/rfm_scored_customers.csv",
    index=False
)

print("\nRFM SCORING COMPLETED SUCCESSFULLY!")
