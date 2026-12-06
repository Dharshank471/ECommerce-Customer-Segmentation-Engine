
import pandas as pd

# ==========================================
# PHASE 3: DATA INTEGRATION
# ==========================================

# 1. Load cleaned datasets
customers = pd.read_csv(
    "data/processed/cleaned_customers.csv"
)

orders = pd.read_csv(
    "data/processed/cleaned_orders.csv"
)

print("CUSTOMER DATA SHAPE:", customers.shape)
print("ORDERS DATA SHAPE:", orders.shape)

# 2. Check customer IDs
print("\nCUSTOMER ID DUPLICATES:")
print(customers["customer_id"].duplicated().sum())

print("\nORDERS CUSTOMER ID DUPLICATES:")
print(orders["customer_id"].duplicated().sum())

# 3. Merge customers and orders
merged_data = pd.merge(
    customers,
    orders,
    on="customer_id",
    how="inner",
    validate="one_to_one"
)

# 4. Display merged dataset
print("\nMERGED DATA SHAPE:")
print(merged_data.shape)

print("\nMERGED DATA PREVIEW:")
print(merged_data.head())

# 5. Check missing values
print("\nMISSING VALUES:")
print(merged_data.isnull().sum())

# 6. Save merged dataset
merged_data.to_csv(
    "data/processed/merged_customer_orders.csv",
    index=False
)

print("\nData integration completed successfully!")

# ==========================================
# PHASE 4: PAYMENT DATA INTEGRATION
# ==========================================

# 1. Load payment dataset
payments = pd.read_csv(
    "data/raw/olist_order_payments_dataset.csv"
)

print("\nPAYMENT DATA SHAPE:")
print(payments.shape)

# 2. Check missing values
print("\nPAYMENT MISSING VALUES:")
print(payments.isnull().sum())

# 3. Check duplicate records
print("\nPAYMENT DUPLICATE RECORDS:")
print(payments.duplicated().sum())

# 4. Check payment methods
print("\nPAYMENT METHODS:")
print(payments["payment_type"].value_counts())

# 5. Aggregate payments by order ID
# An order can have multiple payment records.
order_payments = (
    payments.groupby("order_id")
    .agg(
        total_payment=("payment_value", "sum"),
        payment_count=("payment_value", "count")
    )
    .reset_index()
)
print(
    "\nDUPLICATE ORDER IDs AFTER PAYMENT AGGREGATION:",
    order_payments["order_id"].duplicated().sum()
)

# 6. Load previously merged customer and order data
merged_data = pd.read_csv(
    "data/processed/merged_customer_orders.csv"
)

# 7. Merge payment information
final_data = pd.merge(
    merged_data,
    order_payments,
    on="order_id",
    how="left",
    validate="one_to_one"
)
print(
    "\nORDERS WITHOUT PAYMENT INFORMATION:",
    final_data["total_payment"].isna().sum()
)
print("\nORDERS WITHOUT PAYMENT DETAILS:")
print(
    final_data.loc[
        final_data["total_payment"].isna(),
        ["order_id", "order_status"]
    ]
)

# 8. Display results
print("\nFINAL DATA SHAPE:")
print(final_data.shape)

print("\nFINAL DATA PREVIEW:")
print(final_data.head())

print("\nTOTAL PAYMENT VALUE:")
print(final_data["total_payment"].sum())
print(
    "\nRAW PAYMENT TOTAL:",
    payments["payment_value"].sum()
)

print(
    "AGGREGATED PAYMENT TOTAL:",
    order_payments["total_payment"].sum()
)

# 9. Save final integrated dataset
final_data.to_csv(
    "data/processed/merged_customer_orders_payments.csv",
    index=False
)

print("\nPayment integration completed successfully!")
