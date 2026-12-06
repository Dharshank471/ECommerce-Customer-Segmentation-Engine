
import pandas as pd

# ==========================================
# ORDERS DATA CLEANING
# ==========================================

# Load orders dataset
orders = pd.read_csv("data/raw/olist_orders_dataset.csv")

original_rows = len(orders)

print("\nORIGINAL ORDERS DATA")
print("Shape:", orders.shape)

# Check missing values
print("\nMISSING VALUES")
print(orders.isnull().sum())

# Check and remove exact duplicate records
duplicate_count = orders.duplicated().sum()

print("\nDUPLICATE RECORDS:", duplicate_count)

orders = orders.drop_duplicates().copy()

# Convert date columns
date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for column in date_columns:
    orders[column] = pd.to_datetime(
        orders[column],
        errors="coerce"
    )

# Calculate delivery duration
orders["delivery_days"] = (
    orders["order_delivered_customer_date"]
    - orders["order_purchase_timestamp"]
).dt.total_seconds() / 86400

# Validate delivery duration
negative_delivery_count = (
    orders["delivery_days"] < 0
).sum()

print("\nNEGATIVE DELIVERY DURATIONS:", negative_delivery_count)

# Keep invalid delivery durations as missing
orders.loc[
    orders["delivery_days"] < 0,
    "delivery_days"
] = pd.NA

# Check delivery dates against purchase dates
invalid_delivery_dates = (
    orders["order_delivered_customer_date"].notna()
    & orders["order_purchase_timestamp"].notna()
    & (
        orders["order_delivered_customer_date"]
        < orders["order_purchase_timestamp"]
    )
).sum()

print("INVALID DELIVERY DATE SEQUENCES:", invalid_delivery_dates)

# Save cleaned dataset
orders.to_csv(
    "data/processed/cleaned_orders.csv",
    index=False
)

# Display cleaning summary
print("\nCLEANING SUMMARY")
print("Original rows:", original_rows)
print("Duplicates removed:", duplicate_count)
print("Final rows:", len(orders))

print("\nORDER STATUS COUNTS")
print(orders["order_status"].value_counts())

print("\nAVERAGE DELIVERY TIME (DAYS)")
print(
    orders.loc[
        (orders["order_status"] == "delivered")
        & orders["delivery_days"].notna(),
        "delivery_days"
    ].mean()
)

print("\nOrders data cleaning completed!")
