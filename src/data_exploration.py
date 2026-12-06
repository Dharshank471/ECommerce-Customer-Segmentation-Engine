
import pandas as pd
import os

# Define dataset folder
DATA_PATH = "data/raw"

# Load customers dataset
customers = pd.read_csv(
    os.path.join(DATA_PATH, "olist_customers_dataset.csv")
)

# Display first 5 rows
print("FIRST 5 CUSTOMER RECORDS")
print(customers.head())

# Display dataset information
print("\nDATASET INFORMATION")
print(customers.info())

# Display number of rows and columns
print("\nDATASET SHAPE")
print(customers.shape)

# Check missing values
print("\nMISSING VALUES")
print(customers.isnull().sum())

# Explore column names
print("\nCOLUMN NAMES")
print(customers.columns.tolist())

# Check duplicate records
print("\nDUPLICATE ROWS")
print(customers.duplicated().sum())

# Count unique customer IDs
print("\nUNIQUE CUSTOMER IDs")
print(customers["customer_id"].nunique())

# Count unique customer locations
print("\nUNIQUE CITIES")
print(customers["customer_city"].nunique())

# Customer distribution by state
print("\nCUSTOMERS BY STATE")
print(customers["customer_state"].value_counts().head(10))

# =====================================
# CUSTOMER DATA ANALYSIS
# =====================================

# 1. Total rows and columns
print("\n1. DATASET DIMENSIONS")
print("Rows and Columns:", customers.shape)

# 2. Count unique customer IDs
print("\n2. UNIQUE CUSTOMERS")
print(customers["customer_unique_id"].nunique())

# 3. Count unique cities
print("\n3. UNIQUE CITIES")
print(customers["customer_city"].nunique())

# 4. Count customers by state
print("\n4. CUSTOMERS BY STATE")
print(customers["customer_state"].value_counts())

# 5. Top 10 customer cities
print("\n5. TOP 10 CUSTOMER CITIES")
print(customers["customer_city"].value_counts().head(10))

# 6. Check duplicate records
print("\n6. DUPLICATE RECORDS")
print(customers.duplicated().sum())

# ==========================================
# ORDERS DATASET EXPLORATION
# ==========================================

orders = pd.read_csv("data/raw/olist_orders_dataset.csv")

print("\n1. ORDERS DATASET SHAPE")
print(orders.shape)

print("\n2. FIRST 5 ORDER RECORDS")
print(orders.head())

print("\n3. DATASET INFORMATION")
print(orders.info())

print("\n4. MISSING VALUES")
print(orders.isnull().sum())

print("\n5. UNIQUE ORDER STATUS")
print(orders["order_status"].value_counts())

print("\n6. DUPLICATE RECORDS")
print(orders.duplicated().sum())

print("\n7. UNIQUE ORDERS")
print(orders["order_id"].nunique())

# Convert date columns into datetime format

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

print("\nDATE COLUMN DATA TYPES")
print(orders[date_columns].dtypes)

print("\nMISSING DATES AFTER CONVERSION")
print(orders[date_columns].isnull().sum())

# DELIVERY TIME ANALYSIS

print("\nDELIVERY TIME ANALYSIS")

# Calculate delivery days
orders["delivery_days"] = (
    orders["order_delivered_customer_date"]
    - orders["order_purchase_timestamp"]
).dt.total_seconds() / (24 * 60 * 60)

# Display first 5 records
print("\nFIRST 5 DELIVERY TIMES")
print(orders[[
    "order_id",
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "delivery_days"
]].head())

# Average delivery time
print("\nAVERAGE DELIVERY TIME")
print(orders["delivery_days"].mean())

# Minimum delivery time
print("\nMINIMUM DELIVERY TIME")
print(orders["delivery_days"].min())

# Maximum delivery time
print("\nMAXIMUM DELIVERY TIME")
print(orders["delivery_days"].max())
