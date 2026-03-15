# etl_crew_testing_pyspark.py
# Converted from etl_crew_testing.sql

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, date_format, sum as spark_sum, lag, rank
from pyspark.sql.window import Window

# Initialise SparkSession
spark = SparkSession.builder \
    .appName("etl_crew_testing") \
    .getOrCreate()

# TODO: Set the correct database before running.
# Replace the table references below with fully-qualified names, e.g.:
#   spark.table("your_database.orders")
#   spark.table("your_database.order_items")

# Read source tables from the catalog
# TODO: replace with fully-qualified names e.g. spark.table("your_database.orders")
orders = spark.table("orders")
# TODO: replace with fully-qualified names e.g. spark.table("your_database.order_items")
order_items = spark.table("order_items")

# ---------------------------------------------------------------------------
# CTE 1 – order_base
# INNER JOIN orders + order_items on order_id; compute total_price per line
# ---------------------------------------------------------------------------
order_base = (
    orders.alias("o")
    .join(order_items.alias("oi"), col("o.order_id") == col("oi.order_id"), how="inner")
    .select(
        col("o.order_id"),
        col("o.customer_id"),
        col("o.order_date"),
        col("oi.product_id"),
        col("oi.quantity"),
        col("oi.price"),
        (col("oi.quantity") * col("oi.price")).alias("total_price"),
    )
)

# ---------------------------------------------------------------------------
# CTE 2 – customer_revenue
# Aggregate monthly revenue per customer; format order_date as 'yyyy-MM'
# (equivalent to MySQL DATE_FORMAT(order_date, '%Y-%m'))
# ---------------------------------------------------------------------------
customer_revenue = (
    order_base
    .withColumn("order_month", date_format(col("order_date"), "yyyy-MM"))
    .groupBy("customer_id", "order_month")
    .agg(spark_sum("total_price").alias("monthly_revenue"))
)

# ---------------------------------------------------------------------------
# CTE 3 – customer_rank
# RANK() window: partition by order_month, order by monthly_revenue DESC
# ---------------------------------------------------------------------------
rank_window = Window.partitionBy("order_month").orderBy(col("monthly_revenue").desc())

customer_rank = (
    customer_revenue
    .withColumn("revenue_rank", rank().over(rank_window))
    .select("customer_id", "order_month", "monthly_revenue", "revenue_rank")
)

# ---------------------------------------------------------------------------
# CTE 4 – customer_growth
# LAG(1) window: partition by customer_id, order by order_month ASC
# Captures previous month's revenue for each customer
# ---------------------------------------------------------------------------
lag_window = Window.partitionBy("customer_id").orderBy(col("order_month"))

customer_growth = (
    customer_revenue
    .withColumn("prev_month_revenue", lag("monthly_revenue", 1).over(lag_window))
    .select("customer_id", "order_month", "monthly_revenue", "prev_month_revenue")
)

# ---------------------------------------------------------------------------
# Final query
# Join customer_growth + customer_rank on (customer_id, order_month)
# Compute revenue_growth; sort by order_month DESC, revenue_rank ASC
# ---------------------------------------------------------------------------
result = (
    customer_growth.alias("cg")
    .join(
        customer_rank.alias("cr"),
        on=[
            col("cg.customer_id") == col("cr.customer_id"),
            col("cg.order_month") == col("cr.order_month"),
        ],
        how="inner",
    )
    .select(
        col("cg.customer_id"),
        col("cg.order_month"),
        col("cg.monthly_revenue"),
        col("cg.prev_month_revenue"),
        # revenue_growth is NULL when prev_month_revenue is NULL, meaning this is
        # the customer's first month on record — matches SQL LAG behaviour.
        # Add coalesce(col("prev_month_revenue"), lit(0)) here if a 0-based growth
        # is required for the first month instead.
        (col("cg.monthly_revenue") - col("cg.prev_month_revenue")).alias("revenue_growth"),
        col("cr.revenue_rank"),
    )
    .orderBy(col("cg.order_month").desc(), col("cr.revenue_rank").asc())
)

if __name__ == "__main__":
    result.show()
    result.write.mode("overwrite").saveAsTable("etl_crew_testing_output")
    spark.stop()
