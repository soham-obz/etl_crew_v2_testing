"""
PySpark ETL Script: Customer Revenue Analysis with Ranking and Growth Metrics

This script converts the SQL-based customer revenue analysis to PySpark.
It performs the following transformations:
1. Joins orders with order_items to calculate line-level revenue
2. Aggregates monthly revenue per customer
3. Ranks customers by revenue within each month
4. Calculates month-over-month revenue growth per customer
5. Produces final result with revenue rankings and growth metrics

Original SQL File: etl_crew_testing.sql
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("CustomerRevenueAnalysis") \
    .getOrCreate()

# ============================================================================
# STEP 1: ORDER_BASE - Join orders with order_items and calculate total_price
# ============================================================================
# This CTE joins the orders and order_items tables and computes the line-level
# total price (quantity * price)

orders_df = spark.table("orders")
order_items_df = spark.table("order_items")

order_base = orders_df.alias("o").join(
    order_items_df.alias("oi"),
    F.col("o.order_id") == F.col("oi.order_id"),
    "inner"
).select(
    F.col("o.order_id"),
    F.col("o.customer_id"),
    F.col("o.order_date"),
    F.col("oi.product_id"),
    F.col("oi.quantity"),
    F.col("oi.price"),
    (F.col("oi.quantity") * F.col("oi.price")).alias("total_price")
)

# ============================================================================
# STEP 2: CUSTOMER_REVENUE - Aggregate monthly revenue per customer
# ============================================================================
# Extract year-month from order_date using date_format and aggregate
# total_price to get monthly_revenue per customer

customer_revenue = order_base.withColumn(
    "order_month",
    F.date_format(F.col("order_date"), "yyyy-MM")
).groupBy(
    "customer_id",
    "order_month"
).agg(
    F.sum("total_price").alias("monthly_revenue")
)

# ============================================================================
# STEP 3: CUSTOMER_RANK - Rank customers by monthly revenue within each month
# ============================================================================
# Use window function RANK() partitioned by order_month and ordered by
# monthly_revenue descending

rank_window = Window.partitionBy("order_month").orderBy(F.col("monthly_revenue").desc())

customer_rank = customer_revenue.withColumn(
    "revenue_rank",
    F.rank().over(rank_window)
).select(
    "customer_id",
    "order_month",
    "monthly_revenue",
    "revenue_rank"
)

# ============================================================================
# STEP 4: CUSTOMER_GROWTH - Calculate month-over-month revenue growth
# ============================================================================
# Use window function LAG() partitioned by customer_id and ordered by
# order_month to get previous month's revenue

growth_window = Window.partitionBy("customer_id").orderBy("order_month")

customer_growth = customer_revenue.withColumn(
    "prev_month_revenue",
    F.lag("monthly_revenue").over(growth_window)
).select(
    "customer_id",
    "order_month",
    "monthly_revenue",
    "prev_month_revenue"
)

# ============================================================================
# STEP 5: FINAL OUTPUT - Join growth and rank data, calculate revenue_growth
# ============================================================================
# Join customer_growth with customer_rank on customer_id and order_month
# Calculate revenue_growth as the difference between current and previous month
# Sort by order_month descending and revenue_rank ascending

final_result = customer_growth.alias("cg").join(
    customer_rank.alias("cr"),
    (F.col("cg.customer_id") == F.col("cr.customer_id")) &
    (F.col("cg.order_month") == F.col("cr.order_month")),
    "inner"
).select(
    F.col("cg.customer_id"),
    F.col("cg.order_month"),
    F.col("cg.monthly_revenue"),
    F.col("cg.prev_month_revenue"),
    (F.col("cg.monthly_revenue") - F.col("cg.prev_month_revenue")).alias("revenue_growth"),
    F.col("cr.revenue_rank")
).orderBy(
    F.col("order_month").desc(),
    F.col("revenue_rank").asc()
)

# ============================================================================
# OUTPUT
# ============================================================================
# Display the final result or write to target location
final_result.show()

# To write the result to a table or file system, use one of the following:
# final_result.write.mode("overwrite").saveAsTable("customer_revenue_analysis")
# final_result.write.mode("overwrite").parquet("s3://bucket/path/customer_revenue_analysis/")
# final_result.write.mode("overwrite").csv("s3://bucket/path/customer_revenue_analysis/", header=True)
