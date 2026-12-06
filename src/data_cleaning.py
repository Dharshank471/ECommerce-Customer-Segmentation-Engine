import pandas as pd
# ==========================================
# ORDERS DATA CLEANING
# ==========================================

# Load orders dataset
orders = pd.read_csv("data/raw/olist_orders_dataset.csv")

print("\nORIGINAL ORDERS DATA")
print(orders.shape)

# Check missing values
print("\nMISSING VALUES")
print(orders.isnull().sum())

# Check duplicate records
print("\nDUPLICATE RECORDS")
print(orders.duplicated().sum())

# Remove exact duplicate records
orders = orders.drop_duplicates()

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

# Calculate delivery duration in days
orders["delivery_days"] = (
    orders["order_delivered_customer_date"]
    - orders["order_purchase_timestamp"]
).dt.total_seconds() / (24 * 60 * 60)

# Save cleaned orders dataset
orders.to_csv(
    "data/processed/cleaned_orders.csv",
    index=False
)

# Display results
print("\nCLEANED ORDERS DATA")
print(orders.shape)
print(orders.head())

print("\nORDER STATUS COUNTS")
print(orders["order_status"].value_counts())

print("\nAVERAGE DELIVERY TIME (DAYS)")
print(
    orders.loc[
        orders["order_status"] == "delivered",
        "delivery_days"
    ].mean()
)

print("\nOrders data cleaning completed!")
