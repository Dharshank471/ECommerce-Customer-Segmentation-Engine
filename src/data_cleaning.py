
from pathlib import Path
import pandas as pd

# ==========================================
# ORDERS DATA CLEANING
# ==========================================

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "olist_orders_dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "cleaned_orders.csv"

# Load orders dataset
orders = pd.read_csv(RAW_FILE)

original_rows = len(orders)

print("\n========== ORDERS DATA CLEANING ==========")

print("\nORIGINAL ORDERS DATA")
print("Shape:", orders.shape)

# Validate required columns
required_columns = [
    "order_id",
    "customer_id",
    "order_status",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

missing_columns = [
    column for column in required_columns
    if column not in orders.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

# Check missing values
print("\nMISSING VALUES BEFORE CLEANING")
print(orders.isnull().sum())

# Check and remove exact duplicate records
duplicate_count = orders.duplicated().sum()

print("\nDUPLICATE RECORDS:", duplicate_count)

orders = orders.drop_duplicates().copy()

# Check duplicate order IDs
duplicate_order_ids = orders["order_id"].duplicated().sum()

print("DUPLICATE ORDER IDs:", duplicate_order_ids)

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

print("\nMISSING OR INVALID DATES AFTER CONVERSION")
print(orders[date_columns].isnull().sum())

# Check invalid delivery date sequences
invalid_sequence_mask = (
    orders["order_delivered_customer_date"].notna()
    & orders["order_purchase_timestamp"].notna()
    & (
        orders["order_delivered_customer_date"]
        < orders["order_purchase_timestamp"]
    )
)

invalid_delivery_dates = invalid_sequence_mask.sum()

print("\nINVALID DELIVERY DATE SEQUENCES:")
print(invalid_delivery_dates)


# Calculate delivery duration only for delivered orders
delivered_mask = (
    (orders["order_status"] == "delivered")
    & orders["order_delivered_customer_date"].notna()
    & orders["order_purchase_timestamp"].notna()
)

orders["delivery_days"] = float("nan")

orders.loc[delivered_mask, "delivery_days"] = (
    orders.loc[delivered_mask, "order_delivered_customer_date"]
    - orders.loc[delivered_mask, "order_purchase_timestamp"]
).dt.total_seconds() / 86400

# Identify negative delivery durations
negative_mask = orders["delivery_days"] < 0

print("\nNEGATIVE DELIVERY DURATIONS:")
print(negative_mask.sum())

# Preserve records but invalidate impossible durations
orders.loc[negative_mask, "delivery_days"] = float("nan")

# Investigate delivered orders with missing delivery dates
missing_delivered_dates = (
    (orders["order_status"] == "delivered")
    & orders["order_delivered_customer_date"].isna()
)

print("\nDELIVERED ORDERS WITH MISSING DELIVERY DATES:")
print(missing_delivered_dates.sum())

# Display exceptional records for investigation
print(
    orders.loc[
        missing_delivered_dates,
        ["order_id", "order_purchase_timestamp",
         "order_delivered_customer_date"]
    ]
)

# Create processed directory if it does not exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Save cleaned dataset
orders.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==========================================
# CLEANING SUMMARY
# ==========================================

print("\n========== CLEANING SUMMARY ==========")

print("Original rows:", original_rows)
print("Duplicates removed:", duplicate_count)
print("Final rows:", len(orders))

print("\nORDER STATUS COUNTS")
print(orders["order_status"].value_counts())

# Delivery statistics for valid delivered orders
valid_delivered_orders = orders.loc[
    (orders["order_status"] == "delivered")
    & orders["delivery_days"].notna(),
    "delivery_days"
]

print("\nVALID DELIVERED ORDERS:", len(valid_delivered_orders))

print("\nAVERAGE DELIVERY TIME (DAYS)")
print(valid_delivered_orders.mean())

print("\nMEDIAN DELIVERY TIME (DAYS)")
print(valid_delivered_orders.median())

print("\nMAXIMUM DELIVERY TIME (DAYS)")
print(valid_delivered_orders.max())

print("\nCLEANED DATASET SAVED TO:")
print(OUTPUT_FILE)

print("\nORDERS DATA CLEANING COMPLETED SUCCESSFULLY!")
