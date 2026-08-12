import os
import pandas as pd
import matplotlib

# Use non-GUI backend so graphs can be saved from VS Code
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. CREATE REQUIRED FOLDERS
# ============================================================

os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("Required folders checked/created successfully.")


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv("data/raw/dataset.csv")

print("\nDataset loaded successfully!")
print("Shape:", df.shape)


# ============================================================
# 3. DISPLAY FIRST 5 ROWS
# ============================================================

print("\nFirst 5 rows:")
print(df.head())


# ============================================================
# 4. DISPLAY COLUMNS
# ============================================================

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 5. DATASET INFORMATION
# ============================================================

print("\nDataset Information:")
df.info()


# ============================================================
# 6. CHECK MISSING VALUES
# ============================================================

print("\nMissing Values:")
print(df.isnull().sum())


# ============================================================
# 7. CHECK DUPLICATE ROWS
# ============================================================

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# ============================================================
# 8. STATISTICAL SUMMARY
# ============================================================

print("\nStatistical Summary:")
print(df.describe())


# ============================================================
# 9. ANALYZE MISSING VALUES
# ============================================================

missing = df.isnull().sum()

print("\nMissing values:")
print(missing[missing > 0])


# ============================================================
# 10. HANDLE MISSING VALUES
# ============================================================

# Fill missing CouponCode values
if "CouponCode" in df.columns:
    df["CouponCode"] = df["CouponCode"].fillna("No Coupon")

print("\nMissing values after treatment:")
print(df.isnull().sum())


# ============================================================
# 11. CHECK DUPLICATE ROWS AGAIN
# ============================================================

duplicate_count = df.duplicated().sum()

print("\nDuplicate rows:", duplicate_count)


# Remove duplicate rows if any exist
if duplicate_count > 0:
    df = df.drop_duplicates().copy()
    print("Duplicate rows removed.")

print("Shape after duplicate treatment:", df.shape)


# ============================================================
# 12. CONVERT DATE COLUMN
# ============================================================

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

print("\nDate column converted successfully.")


# ============================================================
# 13. FEATURE ENGINEERING 1
# Revenue Per Item
# ============================================================

df["RevenuePerItem"] = (
    df["TotalPrice"] /
    df["Quantity"].replace(0, 1)
)

print("\nFeature created: RevenuePerItem")


# ============================================================
# 14. FEATURE ENGINEERING 2
# Extra Cart Items
# ============================================================

df["ExtraCartItems"] = (
    df["ItemsInCart"] - df["Quantity"]
)

print("Feature created: ExtraCartItems")


# ============================================================
# 15. FEATURE ENGINEERING 3
# Order Value Category
# ============================================================

df["OrderValueCategory"] = pd.cut(
    df["TotalPrice"],
    bins=[
        -float("inf"),
        500,
        1500,
        3000,
        float("inf")
    ],
    labels=[
        "Low",
        "Medium",
        "High",
        "Very High"
    ]
)

print("Feature created: OrderValueCategory")


# ============================================================
# 16. FEATURE ENGINEERING 4
# Order Year
# ============================================================

df["OrderYear"] = df["Date"].dt.year

print("Feature created: OrderYear")


# ============================================================
# 17. FEATURE ENGINEERING 5
# Order Month
# ============================================================

df["OrderMonth"] = df["Date"].dt.month

print("Feature created: OrderMonth")


# ============================================================
# 18. FEATURE ENGINEERING 6
# Order Day of Week
# ============================================================

df["OrderDayOfWeek"] = df["Date"].dt.day_name()

print("Feature created: OrderDayOfWeek")


# ============================================================
# 19. NUMERICAL COLUMNS FOR OUTLIER ANALYSIS
# ============================================================

numeric_columns = [
    "Quantity",
    "UnitPrice",
    "ItemsInCart",
    "TotalPrice"
]


# ============================================================
# 20. SAVE COPY BEFORE OUTLIER TREATMENT
# ============================================================

df_before_outlier = df.copy()


# ============================================================
# 21. OUTLIER DETECTION USING IQR
# ============================================================

print("\n========== OUTLIER DETECTION ==========")

for col in numeric_columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    ]

    print(f"\nColumn: {col}")
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Number of outliers:", len(outliers))


# ============================================================
# 22. BOXPLOT BEFORE OUTLIER TREATMENT
# ============================================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df_before_outlier[numeric_columns]
)

plt.title("Numerical Features Before Outlier Treatment")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "outputs/boxplot_before.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nBoxplot before outlier treatment saved.")


# ============================================================
# 23. REMOVE OUTLIER ROWS USING IQR
# ============================================================

print("\n========== OUTLIER TREATMENT ==========")

Q1 = df[numeric_columns].quantile(0.25)
Q3 = df[numeric_columns].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR


# Identify outliers
outlier_mask = (
    (df[numeric_columns] < lower_bound) |
    (df[numeric_columns] > upper_bound)
)


print("\nOutliers in each numerical column:")
print(outlier_mask.sum())

print("\nTotal outlier values:")
print(outlier_mask.sum().sum())


# Remove rows containing outliers
df = df[
    ~outlier_mask.any(axis=1)
].copy()


print("\nShape BEFORE outlier treatment:")
print(df_before_outlier.shape)

print("\nShape AFTER outlier treatment:")
print(df.shape)


# ============================================================
# 24. BOXPLOT AFTER OUTLIER TREATMENT
# ============================================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df[numeric_columns]
)

plt.title("Numerical Features After Outlier Treatment")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "outputs/boxplot_after.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nBoxplot after outlier treatment saved.")


# ============================================================
# 25. CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(8, 6))

sns.heatmap(
    df[numeric_columns].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "outputs/correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Correlation heatmap saved.")


# ============================================================
# 26. TOTAL SALES BY PRODUCT
# ============================================================

product_sales = (
    df.groupby("Product")["TotalPrice"]
    .sum()
    .sort_values(ascending=False)
)

print("\nTotal Sales by Product:")
print(product_sales)


plt.figure(figsize=(10, 6))

product_sales.head(10).plot(
    kind="bar"
)

plt.title("Top 10 Products by Total Sales")
plt.xlabel("Product")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "outputs/sales_by_product.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Sales by product graph saved.")


# ============================================================
# 27. PAYMENT METHOD ANALYSIS
# ============================================================

payment_counts = df["PaymentMethod"].value_counts()

print("\nOrders by Payment Method:")
print(payment_counts)


plt.figure(figsize=(8, 6))

payment_counts.plot(
    kind="bar"
)

plt.title("Orders by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Number of Orders")

plt.tight_layout()

plt.savefig(
    "outputs/payment_methods.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Payment method graph saved.")


# ============================================================
# 28. ORDER STATUS ANALYSIS
# ============================================================

order_status_counts = df["OrderStatus"].value_counts()

print("\nOrders by Status:")
print(order_status_counts)


plt.figure(figsize=(8, 6))

order_status_counts.plot(
    kind="bar"
)

plt.title("Orders by Status")
plt.xlabel("Order Status")
plt.ylabel("Number of Orders")

plt.tight_layout()

plt.savefig(
    "outputs/order_status.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Order status graph saved.")


# ============================================================
# 29. REFERRAL SOURCE ANALYSIS
# ============================================================

referral_counts = df["ReferralSource"].value_counts()

print("\nOrders by Referral Source:")
print(referral_counts)


# ============================================================
# 30. FINAL DATASET INFORMATION
# ============================================================

print("\n========================================")
print("FINAL DATASET")
print("========================================")

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


print("\nMissing values:")
print(df.isnull().sum())


print("\nDuplicate rows:")
print(df.duplicated().sum())


print("\nFinal columns:")
print(df.columns.tolist())


# ============================================================
# 31. SAVE CLEANED DATASET
# ============================================================

output_file = "data/processed/cleaned_dataset.csv"

df.to_csv(
    output_file,
    index=False
)

print("\nCleaned dataset saved successfully!")
print("Location:", output_file)


# ============================================================
# 32. CREATE FEATURE SUMMARY
# ============================================================

feature_info = pd.DataFrame({
    "Feature": df.columns,
    "DataType": df.dtypes.astype(str),
    "MissingValues": df.isnull().sum().values,
    "UniqueValues": df.nunique().values
})


feature_info.to_csv(
    "outputs/feature_summary.csv",
    index=False
)

print("Feature summary saved successfully.")


# ============================================================
# 33. FINAL MESSAGE
# ============================================================

print("\n========================================")
print("PROJECT 1 DATA PROCESSING COMPLETED")
print("========================================")
print("Cleaned dataset:")
print("data/processed/cleaned_dataset.csv")

print("\nGenerated output files:")
print("- outputs/boxplot_before.png")
print("- outputs/boxplot_after.png")
print("- outputs/correlation_heatmap.png")
print("- outputs/sales_by_product.png")
print("- outputs/payment_methods.png")
print("- outputs/order_status.png")
print("- outputs/feature_summary.csv")
