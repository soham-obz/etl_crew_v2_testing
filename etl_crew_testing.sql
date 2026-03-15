WITH order_base AS (
    SELECT 
        o.order_id,
        o.customer_id,
        o.order_date,
        oi.product_id,
        oi.quantity,
        oi.price,
        (oi.quantity * oi.price) AS total_price
    FROM orders o
    JOIN order_items oi
        ON o.order_id = oi.order_id
),

customer_revenue AS (
    SELECT
        customer_id,
        DATE_FORMAT(order_date,'%Y-%m') AS order_month,
        SUM(total_price) AS monthly_revenue
    FROM order_base
    GROUP BY customer_id, DATE_FORMAT(order_date,'%Y-%m')
),

customer_rank AS (
    SELECT
        customer_id,
        order_month,
        monthly_revenue,
        RANK() OVER (
            PARTITION BY order_month
            ORDER BY monthly_revenue DESC
        ) AS revenue_rank
    FROM customer_revenue
),

customer_growth AS (
    SELECT
        customer_id,
        order_month,
        monthly_revenue,
        LAG(monthly_revenue) OVER (
            PARTITION BY customer_id
            ORDER BY order_month
        ) AS prev_month_revenue
    FROM customer_revenue
)

SELECT
    cg.customer_id,
    cg.order_month,
    cg.monthly_revenue,
    cg.prev_month_revenue,
    (cg.monthly_revenue - cg.prev_month_revenue) AS revenue_growth,
    cr.revenue_rank
FROM customer_growth cg
JOIN customer_rank cr
    ON cg.customer_id = cr.customer_id
    AND cg.order_month = cr.order_month
ORDER BY cg.order_month DESC, revenue_rank;