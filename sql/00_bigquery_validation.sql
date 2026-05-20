-- ============================================================
-- BigQuery Validation Queries
-- Project: FinTech Fraud Risk Operations Intelligence Platform
-- Dataset: fintech-fraud-risk-ops.fraud_ops
-- Table:   paysim_transactions_raw
-- ============================================================

-- 1. Row count
SELECT COUNT(*) AS total_rows
FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`;

-- 2. Schema preview
SELECT column_name, data_type, is_nullable
FROM `fintech-fraud-risk-ops.fraud_ops.INFORMATION_SCHEMA.COLUMNS`
WHERE table_name = 'paysim_transactions_raw'
ORDER BY ordinal_position;

-- 3. Fraud distribution
SELECT
  isFraud,
  COUNT(*) AS transaction_count,
  ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 4) AS pct_of_transactions
FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
GROUP BY isFraud
ORDER BY isFraud;

-- 4. Flagged fraud distribution
SELECT
  isFlaggedFraud,
  COUNT(*) AS transaction_count,
  ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 6) AS pct_of_transactions
FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
GROUP BY isFlaggedFraud
ORDER BY isFlaggedFraud;

-- 5. Fraud by transaction type
SELECT
  type,
  COUNT(*) AS transaction_count,
  SUM(isFraud) AS fraud_count,
  ROUND(SAFE_DIVIDE(SUM(isFraud), COUNT(*)) * 100, 4) AS fraud_rate_pct,
  ROUND(SUM(amount), 2) AS total_amount
FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
GROUP BY type
ORDER BY fraud_count DESC, transaction_count DESC;

-- 6. Amount summary
SELECT
  COUNT(*) AS transaction_count,
  ROUND(MIN(amount), 2) AS min_amount,
  ROUND(AVG(amount), 2) AS avg_amount,
  ROUND(APPROX_QUANTILES(amount, 100)[OFFSET(50)], 2) AS median_amount,
  ROUND(APPROX_QUANTILES(amount, 100)[OFFSET(90)], 2) AS p90_amount,
  ROUND(APPROX_QUANTILES(amount, 100)[OFFSET(95)], 2) AS p95_amount,
  ROUND(APPROX_QUANTILES(amount, 100)[OFFSET(99)], 2) AS p99_amount,
  ROUND(MAX(amount), 2) AS max_amount
FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`;
