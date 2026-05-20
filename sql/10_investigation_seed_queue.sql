-- SQL-only investigation seed queue for fraud operations triage.
-- Rule-based risk scoring before ML scoring is applied.
-- Surfaces high-risk transactions with explainable risk tiers for analyst review.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_investigation_seed_queue` AS
WITH scored AS (
  SELECT
    step,
    type                                                                      AS transaction_type,
    amount,
    nameOrig                                                                  AS origin_account,
    nameDest                                                                  AS destination_account,
    oldbalanceOrg,
    newbalanceOrig,
    oldbalanceDest,
    newbalanceDest,
    isFraud,
    isFlaggedFraud,
    CASE WHEN oldbalanceOrg > 0 AND newbalanceOrig = 0 THEN 1 ELSE 0 END    AS origin_balance_drained_flag,
    CASE WHEN amount >= 100000 THEN 1 ELSE 0 END                             AS high_value_flag,
    CASE WHEN type IN ('TRANSFER', 'CASH_OUT') THEN 1 ELSE 0 END            AS transfer_or_cashout_flag,
    (
      CASE WHEN type IN ('TRANSFER', 'CASH_OUT') THEN 40 ELSE 0 END
      + CASE WHEN amount >= 500000 THEN 30 ELSE 0 END
      + CASE WHEN oldbalanceOrg > 0 AND newbalanceOrig = 0 THEN 20 ELSE 0 END
      + CASE WHEN isFlaggedFraud = 1 THEN 20 ELSE 0 END
      + CASE WHEN amount >= 100000 AND type IN ('TRANSFER', 'CASH_OUT') THEN 10 ELSE 0 END
    ) AS sql_risk_score
  FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
  WHERE
    type IN ('TRANSFER', 'CASH_OUT')
    OR amount >= 100000
    OR isFlaggedFraud = 1
)
SELECT
  step,
  transaction_type,
  amount,
  origin_account,
  destination_account,
  oldbalanceOrg,
  newbalanceOrig,
  oldbalanceDest,
  newbalanceDest,
  isFraud,
  isFlaggedFraud,
  origin_balance_drained_flag,
  high_value_flag,
  transfer_or_cashout_flag,
  sql_risk_score,
  CASE
    WHEN sql_risk_score >= 80 THEN 'Critical'
    WHEN sql_risk_score >= 60 THEN 'High'
    WHEN sql_risk_score >= 40 THEN 'Medium'
    ELSE 'Low'
  END AS sql_risk_tier,
  CASE
    WHEN sql_risk_score >= 80
      THEN 'High-priority: transfer or cashout with multiple risk signals — balance drain, high value, or flagged'
    WHEN sql_risk_score >= 60
      THEN 'Elevated risk: transfer or cashout with balance drain or high transaction value'
    WHEN sql_risk_score >= 40
      THEN 'Review required: transfer or cashout transaction'
    ELSE
      'Monitor: high-value or flagged transaction outside primary fraud channels'
  END AS sql_risk_reason
FROM scored
ORDER BY sql_risk_score DESC, amount DESC;
