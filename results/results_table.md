| Dataset | Setting | Train/test rows | Primary metric (mean ± sd) | Accuracy or R2 | Fit s | Predict s | Total s | Est. tokens (cap or predict) | Lowest account-wide token delta |
|---|---|---|---|---|---|---|---|---|---|
| credit-g | off | 700/300 | roc_auc 0.8099 ± 0.0045 | 0.7744 ± 0.0171 | 1.3 ± 0.2 | 0.8 ± 0.5 | 2.2 ± 0.4 | predict 12,000 | 12,000 |
| credit-g | think-micro | 700/300 | roc_auc 0.8115 ± 0.0067 | 0.7678 ± 0.0164 | 29.4 ± 0.3 | 7.7 ± 6.9 | 37.1 ± 7.2 | fit cap 247,200 + predict 12,000 | 29,054 |
| bank-marketing | off | 5000/3000 | roc_auc 0.9424 ± 0.0072 | 0.9144 ± 0.0068 | 1.4 ± 0.0 | 0.8 ± 0.0 | 2.3 ± 0.1 | predict 12,000 | 12,000 |
| bank-marketing | think-micro | 5000/3000 | roc_auc 0.9424 ± 0.0073 | 0.9120 ± 0.0072 | 99.8 ± 0.0 | 5.9 ± 0.7 | 105.7 ± 0.7 | fit cap 247,200 + predict 12,000 | 70,054 |
| california-housing | off | 4000/2000 | rmse 0.3932 ± 0.0282 | 0.8796 ± 0.0195 | 1.3 ± 0.0 | 0.6 ± 0.0 | 1.9 ± 0.0 | predict 12,000 | 12,000 |
| california-housing | think-micro | 4000/2000 | rmse 0.3916 ± 0.0277 | 0.8807 ± 0.0190 | 69.5 ± 0.1 | 5.4 ± 0.2 | 74.9 ± 0.2 | fit cap 247,200 + predict 12,000 | 56,389 |

| Dataset | Thinking setting | Metric | Mean improvement vs off | Seeds improved | Off seed sd | Rel. error reduction % | Runtime multiple | Verdict |
|---|---|---|---|---|---|---|---|---|
| credit-g | think-micro | roc_auc | +0.0017 | 2/3 | 0.0045 | +0.90 | 17.5x | no clear gain |
| bank-marketing | think-micro | roc_auc | -0.0000 | 2/3 | 0.0072 | +0.01 | 46.3x | no clear gain |
| california-housing | think-micro | rmse | +0.0017 | 3/3 | 0.0282 | +0.42 | 38.5x | no clear gain |
