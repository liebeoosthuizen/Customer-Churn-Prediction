-- =============================================================================
-- Customer Churn Prediction — SQL Queries
-- Author: Liebe Oosthuizen
-- =============================================================================


-- 1. OVERALL CHURN RATE
SELECT
    COUNT(*)                                          AS total_customers,
    SUM(churned)                                      AS total_churned,
    ROUND(SUM(churned) * 100.0 / COUNT(*), 2)        AS churn_rate_pct
FROM churn_data;


-- 2. CHURN RATE BY PLAN
SELECT
    plan,
    COUNT(*)                                          AS total,
    SUM(churned)                                      AS churned,
    ROUND(SUM(churned) * 100.0 / COUNT(*), 2)        AS churn_rate_pct
FROM churn_data
GROUP BY plan
ORDER BY churn_rate_pct DESC;


-- 3. CHURN RATE BY ACQUISITION CHANNEL
SELECT
    acquisition_channel,
    COUNT(*)                                          AS total,
    SUM(churned)                                      AS churned,
    ROUND(SUM(churned) * 100.0 / COUNT(*), 2)        AS churn_rate_pct,
    ROUND(AVG(monthly_spend), 2)                      AS avg_monthly_spend
FROM churn_data
GROUP BY acquisition_channel
ORDER BY churn_rate_pct DESC;


-- 4. HIGH RISK CUSTOMERS — LOW ENGAGEMENT + LATE PAYMENTS
SELECT
    customer_id,
    plan,
    tenure_months,
    num_logins_30d,
    late_payments,
    nps_score,
    monthly_spend
FROM churn_data
WHERE
    late_payments >= 2
    AND num_logins_30d < 5
    AND nps_score <= 4
    AND churned = 0
ORDER BY monthly_spend DESC;


-- 5. AVERAGE METRICS: CHURNED VS RETAINED
SELECT
    churned,
    ROUND(AVG(tenure_months), 1)       AS avg_tenure_months,
    ROUND(AVG(monthly_spend), 2)       AS avg_monthly_spend,
    ROUND(AVG(num_logins_30d), 1)      AS avg_logins_30d,
    ROUND(AVG(nps_score), 1)           AS avg_nps,
    ROUND(AVG(num_support_tickets), 1) AS avg_support_tickets,
    ROUND(AVG(late_payments), 2)       AS avg_late_payments
FROM churn_data
GROUP BY churned;


-- 6. REVENUE AT RISK FROM LIKELY CHURNERS
SELECT
    ROUND(SUM(monthly_spend), 2)       AS revenue_at_risk,
    COUNT(*)                           AS customers_at_risk
FROM churn_data
WHERE
    churned = 0
    AND late_payments >= 2
    AND num_logins_30d < 5;


-- 7. CHURN RATE BY REGION
SELECT
    region,
    COUNT(*)                                         AS total,
    SUM(churned)                                     AS churned,
    ROUND(SUM(churned) * 100.0 / COUNT(*), 2)       AS churn_rate_pct,
    ROUND(AVG(monthly_spend), 2)                     AS avg_spend
FROM churn_data
GROUP BY region
ORDER BY churn_rate_pct DESC;


-- 8. TENURE SEGMENTS — CHURN PATTERNS
SELECT
    CASE
        WHEN tenure_months < 6  THEN '0-6 months'
        WHEN tenure_months < 12 THEN '6-12 months'
        WHEN tenure_months < 24 THEN '1-2 years'
        ELSE '2+ years'
    END AS tenure_segment,
    COUNT(*)                                         AS total,
    SUM(churned)                                     AS churned,
    ROUND(SUM(churned) * 100.0 / COUNT(*), 2)       AS churn_rate_pct
FROM churn_data
GROUP BY tenure_segment
ORDER BY churn_rate_pct DESC;
