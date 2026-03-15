# etl_crew_testing_pyspark.py
# Converted from: etl_crew_testing.sql
# Conversion date: 2026-03-15
# Description: Computes monthly customer revenue, ranks customers per month,
#              calculates month-over-month revenue growth, and returns the final
#              joined result ordered by order_month DESC and revenue_rank.

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# ---------------------------------------------------------------------------
# SparkSession
# ---------------------------------------------------------------------------
spark = SparkSession.builder \
    .appName("etl_crew_testing") \
    .getOrCreate()

# ---------------------------------------------------------------------------
# Source tables
# Assumes 'orders' and 'order_items' are already registered as DataFrames or
# Hive/catalog tables. Replace the spark.table() calls with the appropriate
# source (e.g. spark.read.parquet(...)) if reading from files.
# ---------------------------------------------------------------------------
orders = spark.table("orders")
order_items = spark.table("order_items")

# ---------------------------------------------------------------------------
# CTE: order_base
# Original SQL:
#   SELECT o.order_id, o.customer_id, o.order_date,
#          oi.product_id, oi.quantity, oi.price,
#          (oi.quantity * oi.price) AS total_price
#   FROM orders o
#   JOIN order_items oi ON o.order_id = oi.order_id
#
# Note: Explicit join condition used (rather than on="order_id") to avoid
#       column resolution ambiguity in downstream .select() calls.
# ---------------------------------------------------------------------------
order_base = (
    orders.alias("o")
    .join(
        order_items.alias("oi"),
        on=F.col("o.order_id") == F.col("oi.order_id"),
        how="inner",
    )
    .select(
        F.col("o.order_id"),
        F.col("o.customer_id"),
        F.col("o.order_date"),
        F.col("oi.product_id"),
        F.col("oi.quantity"),
        F.col("oi.price"),
        (F.col("oi.quantity") * F.col("oi.price")).alias("total_price"),
    )
)

# ---------------------------------------------------------------------------
# CTE: customer_revenue
# Original SQL:
#   SELECT customer_id,
#          DATE_FORMAT(order_date, '%Y-%m') AS order_month,
#          SUM(total_price) AS monthly_revenue
#   FROM order_base
#   GROUP BY customer_id, DATE_FORMAT(order_date, '%Y-%m')
#
# Note: customer_revenue is cached because it is consumed twice downstream
#       (by customer_rank and customer_growth), avoiding double recomputation
#       of the full order_base join + aggregation.
# ---------------------------------------------------------------------------
customer_revenue = (
    order_base
    .withColumn("order_month", F.date_format(F.col("order_date"), "yyyy-MM"))
    .groupBy("customer_id", "order_month")
    .agg(F.sum("total_price").alias("monthly_revenue"))
).cache()

# ---------------------------------------------------------------------------
# CTE: customer_rank
# Original SQL:
#   SELECT customer_id, order_month, monthly_revenue,
#          RANK() OVER (PARTITION BY order_month ORDER BY monthly_revenue DESC)
#            AS revenue_rank
#   FROM customer_revenue
# ---------------------------------------------------------------------------
rank_window = Window.partitionBy("order_month").orderBy(F.col("monthly_revenue").desc())

customer_rank = (
    customer_revenue
    .withColumn("revenue_rank", F.rank().over(rank_window))
    .select("customer_id", "order_month", "monthly_revenue", "revenue_rank")
)

# ---------------------------------------------------------------------------
# CTE: customer_growth
# Original SQL:
#   SELECT customer_id, order_month, monthly_revenue,
#          LAG(monthly_revenue) OVER (
#              PARTITION BY customer_id ORDER BY order_month
#          ) AS prev_month_revenue
#   FROM customer_revenue
# ---------------------------------------------------------------------------
lag_window = Window.partitionBy("customer_id").orderBy("order_month")

customer_growth = (
    customer_revenue
    .withColumn(
        "prev_month_revenue",
        F.lag("monthly_revenue").over(lag_window),
    )
    .select("customer_id", "order_month", "monthly_revenue", "prev_month_revenue")
)

# ---------------------------------------------------------------------------
# Final SELECT
# Original SQL:
#   SELECT cg.customer_id, cg.order_month,
#          cg.monthly_revenue, cg.prev_month_revenue,
#          (cg.monthly_revenue - cg.prev_month_revenue) AS revenue_growth,
#          cr.revenue_rank
#   FROM customer_growth cg
#   JOIN customer_rank cr
#     ON cg.customer_id = cr.customer_id
#    AND cg.order_month  = cr.order_month
#   ORDER BY cg.order_month DESC, revenue_rank
# ---------------------------------------------------------------------------
result = (
    customer_growth.alias("cg")
    .join(
        customer_rank.alias("cr"),
        on=["customer_id", "order_month"],
        how="inner",
    )
    .select(
        F.col("cg.customer_id"),
        F.col("cg.order_month"),
        F.col("cg.monthly_revenue"),
        F.col("cg.prev_month_revenue"),
        # NOTE: revenue_growth will be NULL for each customer's earliest
        # recorded month because prev_month_revenue is NULL for the LAG
        # base case. This matches the behaviour of the original SQL.
        (F.col("cg.monthly_revenue") - F.col("cg.prev_month_revenue")).alias("revenue_growth"),
        F.col("cr.revenue_rank"),
    )
    .orderBy(F.col("order_month").desc(), F.col("revenue_rank"))
)

result.show()
