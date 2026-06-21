# VaR Coverage Backtest — SPY

| method | confidence | n | expected_breaches | actual_breaches | breach_rate | lr_pof | p_pof | pass_pof | lr_cc | p_cc | pass_cc | basel_zone |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| historical | 0.9500 | 5449 | 272.4500 | 296 | 0.0543 | 2.0867 | 0.1486 | True | 35.9798 | 0.0000 | False |  |
| parametric_normal | 0.9500 | 5449 | 272.4500 | 309 | 0.0567 | 4.9563 | 0.0260 | False | 50.0260 | 0.0000 | False |  |
| parametric_t | 0.9500 | 5449 | 272.4500 | 363 | 0.0666 | 28.8173 | 0.0000 | False | 63.5414 | 0.0000 | False |  |
| historical | 0.9900 | 5449 | 54.4900 | 90 | 0.0165 | 19.5369 | 0.0000 | False | 42.3364 | 0.0000 | False | green (1) |
| parametric_normal | 0.9900 | 5449 | 54.4900 | 150 | 0.0275 | 114.4665 | 0.0000 | False | 139.2077 | 0.0000 | False | green (2) |
| parametric_t | 0.9900 | 5449 | 54.4900 | 101 | 0.0185 | 32.0370 | 0.0000 | False | 54.4873 | 0.0000 | False | green (1) |

## Verdict

At 99% confidence, no method passes conditional coverage in this sample.