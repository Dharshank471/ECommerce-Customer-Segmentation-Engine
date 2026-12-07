
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw"

# ==========================================
# LOAD DATASETS
# ==========================================

customers = pd.read_csv(
    DATA_PATH / "olist_customers_dataset.csv"
)

orders = pd.read_csv(
    DATA_PATH / "olist_orders_dataset.csv"
)

# ==========================================
# CUSTOMER DATA EXPLORATION
# ==========================================

print("\n========== CUSTOMER DATA EXPLORATION ==========")

required_customer_columns = [
    "customer_id",
    "customer_unique_id",
    "customer_city",
    "customer_state"
]

missing_columns = [
    col for col in required_customer_columns
    if col not in customers.columns
]

if missing_columns:
    raise ValueError(
        f"Missing customer columns: {missing_columns}"
    )

print("\nCUSTOMER DATASET SHAPE:")
print(customers.shape)

print("\nFIRST 5 CUSTOMER RECORDS:")
print(customers.head())

print("\nCUSTOMER DATASET INFORMATION:")
customers.info()

print("\nMISSING VALUES:")
print(customers.isnull().sum())

print("\nDUPLICATE ROWS:")
print(customers.duplicated().sum())

print("\nDUPLICATE CUSTOMER IDs:")
print(customers["customer_id"].duplicated().sum())

print("\nUNIQUE CUSTOMER RECORD IDs:")
print(customers["customer_id"].nunique())

print("\nUNIQUE INDIVIDUAL CUSTOMERS:")
print(customers["customer_unique_id"].nunique())

print("\nUNIQUE CITIES:")
print(customers["customer_city"].nunique())

print("\nUNIQUE STATES:")
print(customers["customer_state"].nunique())

# Count distinct customers by state
print("\nCUSTOMERS BY STATE:")

state_distribution = (
    customers.groupby("customer_state")["customer_unique_id"]
    .nunique()
    .sort_values(ascending=False)
)

print(state_distribution)

# Top 10 cities by distinct customers
print("\nTOP 10 CUSTOMER CITIES:")

city_distribution = (
    customers.groupby("customer_city")["customer_unique_id"]
    .nunique()
    .sort_values(ascending=False)
    .head(10)
)

print(city_distribution)

# ==========================================
# ORDERS DATASET EXPLORATION
# ==========================================

print("\n========== ORDERS DATA EXPLORATION ==========")

required_order_columns = [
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
    col for col in required_order_columns
    if col not in orders.columns
]

if missing_columns:
    raise ValueError(
        f"Missing order columns: {missing_columns}"
    )

print("\nORDERS DATASET SHAPE:")
print(orders.shape)

print("\nFIRST 5 ORDER RECORDS:")
print(orders.head())

print("\nORDERS DATASET INFORMATION:")
orders.info()

print("\nMISSING VALUES:")
print(orders.isnull().sum())

print("\nDUPLICATE ROWS:")
print(orders.duplicated().sum())

print("\nDUPLICATE ORDER IDs:")
print(orders["order_id"].duplicated().sum())

print("\nUNIQUE ORDERS:")
print(orders["order_id"].nunique())

print("\nORDER STATUS DISTRIBUTION:")
print(orders["order_status"].value_counts())

# ==========================================
# DATE CONVERSION
# ==========================================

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

print("\nDATE COLUMN DATA TYPES:")
print(orders[date_columns].dtypes)

print("\nMISSING OR INVALID DATES AFTER CONVERSION:")
print(orders[date_columns].isnull().sum())

# ==========================================
# DELIVERY TIME ANALYSIS
# ==========================================

print("\n========== DELIVERY TIME ANALYSIS ==========")

orders["delivery_days"] = (
    orders["order_delivered_customer_date"]
    - orders["order_purchase_timestamp"]
).dt.total_seconds() / (24 * 60 * 60)

delivered_mask = orders["order_status"].eq("delivered")

valid_delivery_mask = (
    delivered_mask
    & orders["delivery_days"].notna()
)

negative_delivery_count = (
    orders.loc[valid_delivery_mask, "delivery_days"] < 0
).sum()

print("\nDELIVERED ORDERS:")
print(delivered_mask.sum())

print("\nDELIVERED ORDERS WITH VALID DELIVERY DATES:")
print(valid_delivery_mask.sum())

print("\nNEGATIVE DELIVERY DURATIONS:")
print(negative_delivery_count)
# Investigate delivered orders with missing delivery dates

missing_delivered_dates = orders.loc[
    delivered_mask
    & orders["order_delivered_customer_date"].isna(),
    [
        "order_id",
        "order_status",
        "order_purchase_timestamp",
        "order_delivered_customer_date"
    ]
]

print("\nDELIVERED ORDERS WITH MISSING DELIVERY DATES:")
print("Count:", len(missing_delivered_dates))
print(missing_delivered_dates)

# Exclude invalid negative durations from summary
valid_delivery_days = orders.loc[
    valid_delivery_mask
    & orders["delivery_days"].ge(0),
    "delivery_days"
]

print("\nVALID DELIVERY TIME SUMMARY:")
print(valid_delivery_days.describe())

if not valid_delivery_days.empty:
    print("\nAVERAGE DELIVERY TIME (DAYS):")
    print(round(valid_delivery_days.mean(), 2))

    print("\nMEDIAN DELIVERY TIME (DAYS):")
    print(round(valid_delivery_days.median(), 2))

    print("\nMINIMUM DELIVERY TIME (DAYS):")
    print(round(valid_delivery_days.min(), 2))


    print("\nMAXIMUM DELIVERY TIME (DAYS):")
    print(round(valid_delivery_days.max(), 2))
    # Investigate the 10 longest delivery times

    longest_deliveries = orders.loc[
        delivered_mask & orders["delivery_days"].notna()
    ].nlargest(10, "delivery_days")[
        [
            "order_id",
            "order_status",
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
            "delivery_days"
        ]
    ]

    print("\nTOP 10 LONGEST DELIVERY TIMES:")
    print(longest_deliveries.to_string(index=False))
    # Compare actual delivery dates with estimated delivery dates

    valid_delivery_orders = orders.loc[
        delivered_mask
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
    ].copy()

    valid_delivery_orders["delivery_difference_days"] = (
        valid_delivery_orders["order_delivered_customer_date"]
        - valid_delivery_orders["order_estimated_delivery_date"]
    ).dt.total_seconds() / (24 * 60 * 60)

    valid_delivery_orders["delivery_performance"] = np.select(
        [
            valid_delivery_orders["delivery_difference_days"] < 0,
            valid_delivery_orders["delivery_difference_days"] == 0,
            valid_delivery_orders["delivery_difference_days"] > 0
        ],
        [
            "Early",
            "On Time",
            "Late"
        ],
        default="Unknown"
    )

    print("\nDELIVERY PERFORMANCE:")
    print(valid_delivery_orders["delivery_performance"].value_counts())

    print("\nDELIVERY PERFORMANCE PERCENTAGES:")
    print(
        valid_delivery_orders["delivery_performance"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nAVERAGE DELIVERY DIFFERENCE (DAYS):")
    print(
        valid_delivery_orders["delivery_difference_days"].mean().round(2)
    )
else:
    print("No valid delivery records available.")

print("\nDATA EXPLORATION COMPLETED SUCCESSFULLY!")
