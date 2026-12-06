
import pandas as pd

# ==========================================
# PHASE 5: RFM CUSTOMER ANALYSIS
# ==========================================

# 1. Load integrated dataset
data = pd.read_csv(
    "data/processed/merged_customer_orders_payments.csv"
)

# 2. Convert purchase timestamp
data["order_purchase_timestamp"] = pd.to_datetime(
    data["order_purchase_timestamp"],
    errors="coerce"
)

# 3. Filter successfully delivered orders

delivered_data = data[
    data["order_status"] == "delivered"
].copy()

print("\nDELIVERED ORDERS BEFORE FILTERING:", len(delivered_data))

print(
    "DELIVERED ORDERS WITHOUT PAYMENT:",
    delivered_data["total_payment"].isna().sum()
)

print(
    "DELIVERED ORDERS WITHOUT PURCHASE DATE:",
    delivered_data["order_purchase_timestamp"].isna().sum()
)

data = delivered_data[
    (delivered_data["total_payment"].notna()) &
    (delivered_data["order_purchase_timestamp"].notna())
].copy()

print("DELIVERED ORDERS USED FOR RFM:", len(data))
# 4. Set analysis reference date
# One day after the latest purchase date
snapshot_date = (
    data["order_purchase_timestamp"].max()
    + pd.Timedelta(days=1)
)

print("\nANALYSIS REFERENCE DATE:")
print(snapshot_date)

# 5. Calculate RFM metrics for each real customer
rfm = data.groupby("customer_unique_id").agg(
    Recency=(
        "order_purchase_timestamp",
        lambda x: (snapshot_date - x.max()).days
    ),
    Frequency=("order_id", "nunique"),
    Monetary=("total_payment", "sum")
).reset_index()

# 6. Display RFM results
print("\nRFM DATA SHAPE:")
print(rfm.shape)

print("\nRFM DATA PREVIEW:")
print(rfm.head(10))

# 7. RFM statistical summary
print("\nRFM SUMMARY:")
print(rfm[["Recency", "Frequency", "Monetary"]].describe())

# 8. Save RFM dataset
rfm.to_csv(
    "data/processed/rfm_customer_data.csv",
    index=False
)

print("\nRFM ANALYSIS COMPLETED SUCCESSFULLY!")
