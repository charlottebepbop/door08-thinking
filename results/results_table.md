| Dataset | Setting | Train/test rows | Primary metric (mean ± sd) | Accuracy or R2 | Fit s | Predict s | Total s | Est. tokens: fit cap + predict |
|---|---|---|---|---|---|---|---|---|
| credit-g | off | 700/300 | roc_auc 0.8099 ± 0.0045 | 0.7744 ± 0.0171 | 1.3 ± 0.2 | 0.8 ± 0.5 | 2.2 ± 0.4 | predict 12,000 |
| credit-g | think-micro | 700/300 | roc_auc 0.8115 ± 0.0067 | 0.7678 ± 0.0164 | 29.4 ± 0.3 | 7.7 ± 6.9 | 37.1 ± 7.2 | fit cap 247,200 + predict 12,000 (unverified) |
| bank-marketing | off | 5000/3000 | roc_auc 0.9424 ± 0.0072 | 0.9144 ± 0.0068 | 1.4 ± 0.0 | 0.8 ± 0.0 | 2.3 ± 0.1 | predict 12,000 |
| bank-marketing | think-micro | 5000/3000 | roc_auc 0.9424 ± 0.0073 | 0.9120 ± 0.0072 | 99.8 ± 0.0 | 5.9 ± 0.7 | 105.7 ± 0.7 | fit cap 247,200 + predict 12,000 (unverified) |
| california-housing | off | 4000/2000 | rmse 0.3932 ± 0.0282 | 0.8796 ± 0.0195 | 1.3 ± 0.0 | 0.6 ± 0.0 | 1.9 ± 0.0 | predict 12,000 |
| california-housing | think-micro | 4000/2000 | rmse 0.3916 ± 0.0277 | 0.8807 ± 0.0190 | 69.5 ± 0.1 | 5.4 ± 0.2 | 74.9 ± 0.2 | fit cap 247,200 + predict 12,000 (unverified) |

Thinking predict estimates are unverified. The recorded run priced every predict with operation="predict", not "thinking_predict".
Account-wide usage deltas are left out of this table because other jobs shared the account. See Limitations.

| Dataset | Thinking setting | Metric | Mean improvement vs off | Splits improved | SD of paired improvement | Mean rel. error reduction % | Runtime multiple (mean) |
|---|---|---|---|---|---|---|---|
| credit-g | think-micro | roc_auc | +0.001675 | 2/3 | 0.002196 | +0.899 | 17.5x |
| bank-marketing | think-micro | roc_auc | -0.000007 | 2/3 | 0.000133 | +0.006 | 46.3x |
| california-housing | think-micro | rmse | +0.001686 | 3/3 | 0.000763 | +0.424 | 38.5x |

Improvement is positive when Thinking is better (higher ROC AUC, lower RMSE). Relative error reduction = improvement / error with Thinking off, where error is 1 - ROC AUC for classification and RMSE for regression.
