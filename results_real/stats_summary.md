# Paired statistics (40 subjects)

Wilcoxon signed-rank, two-sided; Holm correction within each table. mean_a / mean_b = the two policies' means; median_diff = median of a - b with 95% bootstrap CI; rank_biserial = effect size (-1..1); share_better = share of subjects where a is better than b; share_worse = where a is worse (the rest are ties).

## Primary: subject means over all conditions (40 tests)

| model   | comparison             | outcome              |   n |   mean_a |   mean_b |   median_diff |   rank_biserial |   share_better |   share_worse | 95% CI           | p (Holm)   | sig   |
|:--------|:-----------------------|:---------------------|----:|---------:|---------:|--------------:|----------------:|---------------:|--------------:|:-----------------|:-----------|:------|
| lda     | escalate vs uniform    | bbt_success          |  40 |    0.312 |    0.275 |         0.047 |           0.487 |          0.7   |         0.25  | [0.016, 0.066]   | 0.079      |       |
| lda     | escalate vs uniform    | bbt_drop             |  40 |    0.052 |    0.193 |        -0.134 |          -1     |          1     |         0     | [-0.153, -0.113] | <0.001     | *     |
| lda     | escalate vs uniform    | bbt_stuck            |  40 |    0.086 |    0.045 |         0.025 |           0.76  |          0.15  |         0.8   | [0.019, 0.047]   | <0.001     | *     |
| lda     | escalate vs uniform    | irrev_errors_per_min |  40 |    0.42  |    2.575 |        -2.113 |          -1     |          1     |         0     | [-2.704, -1.643] | <0.001     | *     |
| lda     | escalate vs uniform    | wrongful_abandon     |  40 |    0.345 |    0.218 |         0.117 |           0.973 |          0.05  |         0.95  | [0.098, 0.156]   | <0.001     | *     |
| lda     | reversible vs uniform  | bbt_success          |  40 |    0.262 |    0.275 |         0.016 |           0.047 |          0.575 |         0.375 | [-0.009, 0.044]  | 1.000      |       |
| lda     | reversible vs uniform  | bbt_drop             |  40 |    0.05  |    0.193 |        -0.138 |          -1     |          1     |         0     | [-0.163, -0.106] | <0.001     | *     |
| lda     | reversible vs uniform  | bbt_stuck            |  40 |    0.187 |    0.045 |         0.109 |           1     |          0     |         0.95  | [0.075, 0.163]   | <0.001     | *     |
| lda     | reversible vs uniform  | irrev_errors_per_min |  40 |    0.478 |    2.575 |        -2.138 |          -0.993 |          0.975 |         0.025 | [-2.523, -1.622] | <0.001     | *     |
| lda     | reversible vs uniform  | wrongful_abandon     |  40 |    0.365 |    0.218 |         0.142 |           0.902 |          0.125 |         0.875 | [0.087, 0.196]   | <0.001     | *     |
| lda     | tentative vs uniform   | bbt_success          |  40 |    0.257 |    0.275 |         0.009 |          -0.047 |          0.55  |         0.425 | [-0.028, 0.038]  | 1.000      |       |
| lda     | tentative vs uniform   | bbt_drop             |  40 |    0.04  |    0.193 |        -0.15  |          -1     |          1     |         0     | [-0.175, -0.125] | <0.001     | *     |
| lda     | tentative vs uniform   | bbt_stuck            |  40 |    0.155 |    0.045 |         0.081 |           0.891 |          0.1   |         0.85  | [0.031, 0.100]   | <0.001     | *     |
| lda     | tentative vs uniform   | irrev_errors_per_min |  40 |    0.449 |    2.575 |        -2.124 |          -0.995 |          0.975 |         0.025 | [-2.609, -1.633] | <0.001     | *     |
| lda     | tentative vs uniform   | wrongful_abandon     |  40 |    0.416 |    0.218 |         0.178 |           1     |          0     |         1     | [0.146, 0.235]   | <0.001     | *     |
| lda     | escalate vs reversible | bbt_success          |  40 |    0.312 |    0.262 |         0.019 |           0.462 |          0.625 |         0.325 | [0.000, 0.044]   | 0.105      |       |
| lda     | escalate vs reversible | bbt_drop             |  40 |    0.052 |    0.05  |         0     |           0.143 |          0.275 |         0.425 | [0.000, 0.006]   | 1.000      |       |
| lda     | escalate vs reversible | bbt_stuck            |  40 |    0.086 |    0.187 |        -0.062 |          -0.951 |          0.95  |         0.05  | [-0.125, -0.034] | <0.001     | *     |
| lda     | escalate vs reversible | irrev_errors_per_min |  40 |    0.42  |    0.478 |         0     |          -0.269 |          0.475 |         0.35  | [-0.045, 0.000]  | 1.000      |       |
| lda     | escalate vs reversible | wrongful_abandon     |  40 |    0.345 |    0.365 |        -0.007 |          -0.156 |          0.525 |         0.475 | [-0.056, 0.025]  | 1.000      |       |
| rf      | escalate vs uniform    | bbt_success          |  40 |    0.505 |    0.437 |         0.069 |           0.775 |          0.75  |         0.2   | [0.025, 0.100]   | <0.001     | *     |
| rf      | escalate vs uniform    | bbt_drop             |  40 |    0.023 |    0.168 |        -0.137 |          -1     |          1     |         0     | [-0.163, -0.100] | <0.001     | *     |
| rf      | escalate vs uniform    | bbt_stuck            |  40 |    0.088 |    0.043 |         0.025 |           0.872 |          0.15  |         0.75  | [0.019, 0.044]   | <0.001     | *     |
| rf      | escalate vs uniform    | irrev_errors_per_min |  40 |    0.076 |    1.358 |        -1.155 |          -1     |          1     |         0     | [-1.587, -0.863] | <0.001     | *     |
| rf      | escalate vs uniform    | wrongful_abandon     |  40 |    0.378 |    0.307 |         0.069 |           0.939 |          0.1   |         0.9   | [0.055, 0.080]   | <0.001     | *     |
| rf      | reversible vs uniform  | bbt_success          |  40 |    0.348 |    0.437 |        -0.084 |          -0.683 |          0.225 |         0.725 | [-0.125, -0.031] | 0.003      | *     |
| rf      | reversible vs uniform  | bbt_drop             |  40 |    0.027 |    0.168 |        -0.138 |          -1     |          1     |         0     | [-0.156, -0.100] | <0.001     | *     |
| rf      | reversible vs uniform  | bbt_stuck            |  40 |    0.277 |    0.043 |         0.212 |           1     |          0     |         1     | [0.178, 0.275]   | <0.001     | *     |
| rf      | reversible vs uniform  | irrev_errors_per_min |  40 |    0.068 |    1.358 |        -1.109 |          -1     |          1     |         0     | [-1.602, -0.880] | <0.001     | *     |
| rf      | reversible vs uniform  | wrongful_abandon     |  40 |    0.453 |    0.307 |         0.137 |           0.968 |          0.075 |         0.925 | [0.101, 0.178]   | <0.001     | *     |
| rf      | tentative vs uniform   | bbt_success          |  40 |    0.348 |    0.437 |        -0.094 |          -0.687 |          0.225 |         0.7   | [-0.125, -0.031] | 0.003      | *     |
| rf      | tentative vs uniform   | bbt_drop             |  40 |    0.013 |    0.168 |        -0.15  |          -1     |          1     |         0     | [-0.181, -0.113] | <0.001     | *     |
| rf      | tentative vs uniform   | bbt_stuck            |  40 |    0.26  |    0.043 |         0.191 |           1     |          0     |         1     | [0.147, 0.244]   | <0.001     | *     |
| rf      | tentative vs uniform   | irrev_errors_per_min |  40 |    0.068 |    1.358 |        -1.109 |          -1     |          1     |         0     | [-1.602, -0.880] | <0.001     | *     |
| rf      | tentative vs uniform   | wrongful_abandon     |  40 |    0.487 |    0.307 |         0.157 |           1     |          0     |         1     | [0.136, 0.220]   | <0.001     | *     |
| rf      | escalate vs reversible | bbt_success          |  40 |    0.505 |    0.348 |         0.147 |           1     |          0.975 |         0     | [0.106, 0.169]   | <0.001     | *     |
| rf      | escalate vs reversible | bbt_drop             |  40 |    0.023 |    0.027 |         0     |          -0.279 |          0.35  |         0.3   | [-0.006, 0.000]  | 1.000      |       |
| rf      | escalate vs reversible | bbt_stuck            |  40 |    0.088 |    0.277 |        -0.169 |          -1     |          1     |         0     | [-0.206, -0.144] | <0.001     | *     |
| rf      | escalate vs reversible | irrev_errors_per_min |  40 |    0.076 |    0.068 |         0     |           0.627 |          0.1   |         0.325 | [0.000, 0.000]   | 0.161      |       |
| rf      | escalate vs reversible | wrongful_abandon     |  40 |    0.378 |    0.453 |        -0.062 |          -0.693 |          0.775 |         0.225 | [-0.097, -0.031] | <0.001     | *     |

## Friedman test across the 4 policies

| model   | outcome              |   n |   chi2 | p      |
|:--------|:---------------------|----:|-------:|:-------|
| lda     | bbt_success          |  40 |  15.41 | 0.001  |
| lda     | bbt_drop             |  40 |  93.35 | <0.001 |
| lda     | bbt_stuck            |  40 |  81.05 | <0.001 |
| lda     | irrev_errors_per_min |  40 |  76.35 | <0.001 |
| lda     | wrongful_abandon     |  40 |  76.94 | <0.001 |
| rf      | bbt_success          |  40 |  69.95 | <0.001 |
| rf      | bbt_drop             |  40 |  95.59 | <0.001 |
| rf      | bbt_stuck            |  40 | 108.92 | <0.001 |
| rf      | irrev_errors_per_min |  40 | 100.38 | <0.001 |
| rf      | wrongful_abandon     |  40 |  86.94 | <0.001 |

## Secondary: per condition (120 tests)

| model   | condition   | comparison             | outcome              |   n |   mean_a |   mean_b |   median_diff |   rank_biserial |   share_better |   share_worse | 95% CI           | p (Holm)   | sig   |
|:--------|:------------|:-----------------------|:---------------------|----:|---------:|---------:|--------------:|----------------:|---------------:|--------------:|:-----------------|:-----------|:------|
| lda     | clean       | escalate vs uniform    | bbt_success          |  40 |    0.661 |    0.602 |         0     |           0.349 |          0.475 |         0.2   | [0.000, 0.125]   | 1.000      |       |
| lda     | clean       | escalate vs uniform    | bbt_drop             |  40 |    0.011 |    0.159 |        -0.125 |          -0.994 |          0.625 |         0.025 | [-0.250, 0.000]  | <0.001     | *     |
| lda     | clean       | escalate vs uniform    | irrev_errors_per_min |  40 |    0.019 |    1.041 |        -0.621 |          -1     |          0.65  |         0     | [-1.176, -0.208] | <0.001     | *     |
| lda     | clean       | escalate vs reversible | bbt_success          |  40 |    0.661 |    0.573 |         0     |           0.6   |          0.325 |         0.15  | [0.000, 0.000]   | 1.000      |       |
| lda     | clean       | escalate vs reversible | bbt_drop             |  40 |    0.011 |    0.022 |         0     |          -0.667 |          0.125 |         0.075 | [0.000, 0.000]   | 1.000      |       |
| lda     | clean       | escalate vs reversible | irrev_errors_per_min |  40 |    0.019 |    0.091 |         0     |          -0.238 |          0.075 |         0.075 | [0.000, 0.000]   | 1.000      |       |
| lda     | shift_half  | escalate vs uniform    | bbt_success          |  40 |    0.197 |    0.214 |         0     |          -0.149 |          0.25  |         0.325 | [0.000, 0.000]   | 1.000      |       |
| lda     | shift_half  | escalate vs uniform    | bbt_drop             |  40 |    0.086 |    0.284 |        -0.125 |          -1     |          0.675 |         0     | [-0.250, -0.094] | <0.001     | *     |
| lda     | shift_half  | escalate vs uniform    | irrev_errors_per_min |  40 |    0.409 |    3.198 |        -2.025 |          -1     |          0.85  |         0     | [-3.730, -1.378] | <0.001     | *     |
| lda     | shift_half  | escalate vs reversible | bbt_success          |  40 |    0.197 |    0.111 |         0     |           0.737 |          0.35  |         0.125 | [0.000, 0.062]   | 0.329      |       |
| lda     | shift_half  | escalate vs reversible | bbt_drop             |  40 |    0.086 |    0.069 |         0     |           0.455 |          0.075 |         0.2   | [0.000, 0.000]   | 1.000      |       |
| lda     | shift_half  | escalate vs reversible | irrev_errors_per_min |  40 |    0.409 |    0.4   |         0     |          -0.057 |          0.15  |         0.2   | [0.000, 0.000]   | 1.000      |       |
| lda     | shift_one   | escalate vs uniform    | bbt_success          |  40 |    0.044 |    0.062 |         0     |          -0.576 |          0.05  |         0.225 | [0.000, 0.000]   | 1.000      |       |
| lda     | shift_one   | escalate vs uniform    | bbt_drop             |  40 |    0.083 |    0.231 |        -0.125 |          -1     |          0.55  |         0     | [-0.250, 0.000]  | 0.003      | *     |
| lda     | shift_one   | escalate vs uniform    | irrev_errors_per_min |  40 |    0.897 |    4.562 |        -2.971 |          -1     |          0.85  |         0     | [-4.607, -0.994] | <0.001     | *     |
| lda     | shift_one   | escalate vs reversible | bbt_success          |  40 |    0.044 |    0.038 |         0     |           0.311 |          0.175 |         0.05  | [0.000, 0.000]   | 1.000      |       |
| lda     | shift_one   | escalate vs reversible | bbt_drop             |  40 |    0.083 |    0.066 |         0     |           0.564 |          0.05  |         0.2   | [0.000, 0.000]   | 1.000      |       |
| lda     | shift_one   | escalate vs reversible | irrev_errors_per_min |  40 |    0.897 |    1.137 |         0     |          -0.614 |          0.325 |         0.125 | [0.000, 0.000]   | 1.000      |       |
| lda     | gain_drift  | escalate vs uniform    | bbt_success          |  40 |    0.439 |    0.392 |         0     |           0.3   |          0.475 |         0.225 | [0.000, 0.125]   | 1.000      |       |
| lda     | gain_drift  | escalate vs uniform    | bbt_drop             |  40 |    0.061 |    0.228 |        -0.125 |          -1     |          0.7   |         0     | [-0.188, -0.062] | <0.001     | *     |
| lda     | gain_drift  | escalate vs uniform    | irrev_errors_per_min |  40 |    0.263 |    2.856 |        -2.458 |          -1     |          0.85  |         0     | [-2.869, -1.918] | <0.001     | *     |
| lda     | gain_drift  | escalate vs reversible | bbt_success          |  40 |    0.439 |    0.389 |         0     |           0.379 |          0.275 |         0.2   | [0.000, 0.000]   | 1.000      |       |
| lda     | gain_drift  | escalate vs reversible | bbt_drop             |  40 |    0.061 |    0.056 |         0     |           0.429 |          0.025 |         0.125 | [0.000, 0.000]   | 1.000      |       |
| lda     | gain_drift  | escalate vs reversible | irrev_errors_per_min |  40 |    0.263 |    0.304 |         0     |          -0.128 |          0.15  |         0.15  | [0.000, 0.000]   | 1.000      |       |
| lda     | dropout     | escalate vs uniform    | bbt_success          |  40 |    0.097 |    0.102 |         0     |          -0.033 |          0.175 |         0.15  | [0.000, 0.000]   | 1.000      |       |
| lda     | dropout     | escalate vs uniform    | bbt_drop             |  40 |    0.047 |    0.116 |         0     |          -0.919 |          0.375 |         0.025 | [-0.125, 0.000]  | 0.067      |       |
| lda     | dropout     | escalate vs uniform    | irrev_errors_per_min |  40 |    0.913 |    4.158 |        -1.315 |          -1     |          0.85  |         0     | [-2.945, -0.601] | <0.001     | *     |
| lda     | dropout     | escalate vs reversible | bbt_success          |  40 |    0.097 |    0.086 |         0     |          -0.036 |          0.125 |         0.125 | [0.000, 0.000]   | 1.000      |       |
| lda     | dropout     | escalate vs reversible | bbt_drop             |  40 |    0.047 |    0.041 |         0     |           0.5   |          0.025 |         0.075 | [0.000, 0.000]   | 1.000      |       |
| lda     | dropout     | escalate vs reversible | irrev_errors_per_min |  40 |    0.913 |    1.023 |         0     |          -0.129 |          0.25  |         0.2   | [0.000, 0.000]   | 1.000      |       |
| lda     | liftoff     | escalate vs uniform    | bbt_success          |  40 |    0.558 |    0.467 |         0.125 |           0.619 |          0.55  |         0.225 | [0.000, 0.125]   | 0.173      |       |
| lda     | liftoff     | escalate vs uniform    | bbt_drop             |  40 |    0.069 |    0.25  |        -0.219 |          -0.992 |          0.775 |         0.025 | [-0.250, -0.125] | <0.001     | *     |
| lda     | liftoff     | escalate vs uniform    | irrev_errors_per_min |  40 |    0.338 |    2.314 |        -1.523 |          -1     |          0.9   |         0     | [-2.305, -0.966] | <0.001     | *     |
| lda     | liftoff     | escalate vs reversible | bbt_success          |  40 |    0.558 |    0.498 |         0     |           0.409 |          0.325 |         0.25  | [0.000, 0.000]   | 1.000      |       |
| lda     | liftoff     | escalate vs reversible | bbt_drop             |  40 |    0.069 |    0.072 |         0     |          -0.212 |          0.125 |         0.15  | [0.000, 0.000]   | 1.000      |       |
| lda     | liftoff     | escalate vs reversible | irrev_errors_per_min |  40 |    0.338 |    0.461 |         0     |          -0.818 |          0.2   |         0.05  | [0.000, 0.000]   | 1.000      |       |
| lda     | noise       | escalate vs uniform    | bbt_success          |  40 |    0.033 |    0.042 |         0     |          -0.321 |          0.05  |         0.125 | [0.000, 0.000]   | 1.000      |       |
| lda     | noise       | escalate vs uniform    | bbt_drop             |  40 |    0.016 |    0.05  |         0     |          -0.806 |          0.175 |         0.025 | [0.000, 0.000]   | 1.000      |       |
| lda     | noise       | escalate vs uniform    | irrev_errors_per_min |  40 |    0.26  |    1.076 |         0     |          -0.867 |          0.35  |         0.025 | [-0.208, 0.000]  | 0.226      |       |
| lda     | noise       | escalate vs reversible | bbt_success          |  40 |    0.033 |    0.028 |         0     |           1     |          0.05  |         0     | [0.000, 0.000]   | 1.000      |       |
| lda     | noise       | escalate vs reversible | bbt_drop             |  40 |    0.016 |    0.009 |         0     |           1     |          0     |         0.05  | [0.000, 0.000]   | 1.000      |       |
| lda     | noise       | escalate vs reversible | irrev_errors_per_min |  40 |    0.26  |    0.144 |         0     |           0.867 |          0.025 |         0.1   | [0.000, 0.000]   | 1.000      |       |
| lda     | motion      | escalate vs uniform    | bbt_success          |  40 |    0.569 |    0.45  |         0.125 |           0.635 |          0.575 |         0.2   | [0.000, 0.125]   | 0.139      |       |
| lda     | motion      | escalate vs uniform    | bbt_drop             |  40 |    0.062 |    0.284 |        -0.219 |          -0.997 |          0.825 |         0.025 | [-0.250, -0.125] | <0.001     | *     |
| lda     | motion      | escalate vs uniform    | irrev_errors_per_min |  40 |    0.476 |    2.194 |        -1.434 |          -1     |          0.875 |         0     | [-1.967, -0.871] | <0.001     | *     |
| lda     | motion      | escalate vs reversible | bbt_success          |  40 |    0.569 |    0.488 |         0     |           0.601 |          0.3   |         0.125 | [0.000, 0.000]   | 1.000      |       |
| lda     | motion      | escalate vs reversible | bbt_drop             |  40 |    0.062 |    0.078 |         0     |          -0.606 |          0.175 |         0.1   | [0.000, 0.000]   | 1.000      |       |
| lda     | motion      | escalate vs reversible | irrev_errors_per_min |  40 |    0.476 |    0.604 |         0     |          -0.516 |          0.25  |         0.075 | [0.000, 0.000]   | 1.000      |       |
| lda     | fatigue     | escalate vs uniform    | bbt_success          |  40 |    0.478 |    0.394 |         0.125 |           0.54  |          0.575 |         0.15  | [0.000, 0.188]   | 0.695      |       |
| lda     | fatigue     | escalate vs uniform    | bbt_drop             |  40 |    0.03  |    0.203 |        -0.125 |          -1     |          0.775 |         0     | [-0.250, -0.125] | <0.001     | *     |
| lda     | fatigue     | escalate vs uniform    | irrev_errors_per_min |  40 |    0.16  |    2.475 |        -1.712 |          -1     |          0.85  |         0     | [-2.830, -0.980] | <0.001     | *     |
| lda     | fatigue     | escalate vs reversible | bbt_success          |  40 |    0.478 |    0.394 |         0     |           0.489 |          0.375 |         0.2   | [0.000, 0.094]   | 1.000      |       |
| lda     | fatigue     | escalate vs reversible | bbt_drop             |  40 |    0.03  |    0.034 |         0     |          -0.231 |          0.15  |         0.15  | [0.000, 0.000]   | 1.000      |       |
| lda     | fatigue     | escalate vs reversible | irrev_errors_per_min |  40 |    0.16  |    0.147 |         0     |           0.333 |          0.05  |         0.1   | [0.000, 0.000]   | 1.000      |       |
| lda     | combined    | escalate vs uniform    | bbt_success          |  40 |    0.044 |    0.028 |         0     |           0.491 |          0.175 |         0.075 | [0.000, 0.000]   | 1.000      |       |
| lda     | combined    | escalate vs uniform    | bbt_drop             |  40 |    0.053 |    0.122 |         0     |          -1     |          0.375 |         0     | [-0.125, 0.000]  | 0.036      | *     |
| lda     | combined    | escalate vs uniform    | irrev_errors_per_min |  40 |    0.467 |    1.877 |        -0.996 |          -1     |          0.625 |         0     | [-1.550, 0.000]  | 0.001      | *     |
| lda     | combined    | escalate vs reversible | bbt_success          |  40 |    0.044 |    0.019 |         0     |           1     |          0.175 |         0     | [0.000, 0.000]   | 1.000      |       |
| lda     | combined    | escalate vs reversible | bbt_drop             |  40 |    0.053 |    0.05  |         0     |           0.107 |          0.075 |         0.1   | [0.000, 0.000]   | 1.000      |       |
| lda     | combined    | escalate vs reversible | irrev_errors_per_min |  40 |    0.467 |    0.466 |         0     |           0.051 |          0.125 |         0.175 | [0.000, 0.000]   | 1.000      |       |
| rf      | clean       | escalate vs uniform    | bbt_success          |  40 |    0.717 |    0.547 |         0.125 |           0.907 |          0.8   |         0.025 | [0.125, 0.250]   | <0.001     | *     |
| rf      | clean       | escalate vs uniform    | bbt_drop             |  40 |    0.023 |    0.216 |        -0.125 |          -1     |          0.875 |         0     | [-0.250, -0.125] | <0.001     | *     |
| rf      | clean       | escalate vs uniform    | irrev_errors_per_min |  40 |    0.107 |    1.7   |        -1.456 |          -1     |          0.975 |         0     | [-2.068, -0.936] | <0.001     | *     |
| rf      | clean       | escalate vs reversible | bbt_success          |  40 |    0.717 |    0.655 |         0     |           0.964 |          0.225 |         0.025 | [0.000, 0.000]   | 0.450      |       |
| rf      | clean       | escalate vs reversible | bbt_drop             |  40 |    0.023 |    0.041 |         0     |          -1     |          0.125 |         0     | [0.000, 0.000]   | 1.000      |       |
| rf      | clean       | escalate vs reversible | irrev_errors_per_min |  40 |    0.107 |    0.126 |         0     |           0.333 |          0.025 |         0.1   | [0.000, 0.000]   | 1.000      |       |
| rf      | shift_half  | escalate vs uniform    | bbt_success          |  40 |    0.486 |    0.481 |         0     |           0.075 |          0.425 |         0.325 | [0.000, 0.094]   | 1.000      |       |
| rf      | shift_half  | escalate vs uniform    | bbt_drop             |  40 |    0.022 |    0.191 |        -0.125 |          -0.963 |          0.625 |         0.025 | [-0.250, 0.000]  | 0.001      | *     |
| rf      | shift_half  | escalate vs uniform    | irrev_errors_per_min |  40 |    0.059 |    1.681 |        -1.104 |          -1     |          0.8   |         0     | [-1.853, -0.739] | <0.001     | *     |
| rf      | shift_half  | escalate vs reversible | bbt_success          |  40 |    0.486 |    0.183 |         0.281 |           0.941 |          0.775 |         0.075 | [0.125, 0.375]   | <0.001     | *     |
| rf      | shift_half  | escalate vs reversible | bbt_drop             |  40 |    0.022 |    0.028 |         0     |          -0.2   |          0.125 |         0.1   | [0.000, 0.000]   | 1.000      |       |
| rf      | shift_half  | escalate vs reversible | irrev_errors_per_min |  40 |    0.059 |    0     |         0     |           1     |          0     |         0.175 | [0.000, 0.000]   | 1.000      |       |
| rf      | shift_one   | escalate vs uniform    | bbt_success          |  40 |    0.202 |    0.2   |         0     |           0.067 |          0.25  |         0.3   | [0.000, 0.000]   | 1.000      |       |
| rf      | shift_one   | escalate vs uniform    | bbt_drop             |  40 |    0.044 |    0.141 |         0     |          -0.867 |          0.45  |         0.05  | [-0.125, 0.000]  | 0.045      | *     |
| rf      | shift_one   | escalate vs uniform    | irrev_errors_per_min |  40 |    0.115 |    1.312 |        -0.769 |          -1     |          0.65  |         0     | [-1.120, -0.104] | <0.001     | *     |
| rf      | shift_one   | escalate vs reversible | bbt_success          |  40 |    0.202 |    0.006 |         0.125 |           1     |          0.65  |         0     | [0.031, 0.250]   | <0.001     | *     |
| rf      | shift_one   | escalate vs reversible | bbt_drop             |  40 |    0.044 |    0.022 |         0     |           0.711 |          0.05  |         0.175 | [0.000, 0.000]   | 1.000      |       |
| rf      | shift_one   | escalate vs reversible | irrev_errors_per_min |  40 |    0.115 |    0.063 |         0     |           1     |          0     |         0.175 | [0.000, 0.000]   | 1.000      |       |
| rf      | gain_drift  | escalate vs uniform    | bbt_success          |  40 |    0.581 |    0.564 |         0     |           0.075 |          0.35  |         0.425 | [-0.125, 0.031]  | 1.000      |       |
| rf      | gain_drift  | escalate vs uniform    | bbt_drop             |  40 |    0.038 |    0.209 |        -0.125 |          -1     |          0.6   |         0     | [-0.250, 0.000]  | 0.001      | *     |
| rf      | gain_drift  | escalate vs uniform    | irrev_errors_per_min |  40 |    0.055 |    1.215 |        -0.774 |          -1     |          0.7   |         0     | [-1.491, -0.424] | <0.001     | *     |
| rf      | gain_drift  | escalate vs reversible | bbt_success          |  40 |    0.581 |    0.314 |         0.25  |           0.903 |          0.7   |         0.1   | [0.094, 0.344]   | <0.001     | *     |
| rf      | gain_drift  | escalate vs reversible | bbt_drop             |  40 |    0.038 |    0.044 |         0     |          -0.141 |          0.175 |         0.125 | [0.000, 0.000]   | 1.000      |       |
| rf      | gain_drift  | escalate vs reversible | irrev_errors_per_min |  40 |    0.055 |    0.079 |         0     |           0.2   |          0.025 |         0.075 | [0.000, 0.000]   | 1.000      |       |
| rf      | dropout     | escalate vs uniform    | bbt_success          |  40 |    0.569 |    0.538 |         0     |           0.214 |          0.475 |         0.325 | [0.000, 0.125]   | 1.000      |       |
| rf      | dropout     | escalate vs uniform    | bbt_drop             |  40 |    0.016 |    0.141 |        -0.125 |          -1     |          0.55  |         0     | [-0.125, 0.000]  | 0.002      | *     |
| rf      | dropout     | escalate vs uniform    | irrev_errors_per_min |  40 |    0.07  |    1.272 |        -0.91  |          -1     |          0.775 |         0     | [-1.704, -0.602] | <0.001     | *     |
| rf      | dropout     | escalate vs reversible | bbt_success          |  40 |    0.569 |    0.264 |         0.312 |           0.987 |          0.65  |         0.025 | [0.031, 0.406]   | <0.001     | *     |
| rf      | dropout     | escalate vs reversible | bbt_drop             |  40 |    0.016 |    0.019 |         0     |          -1     |          0.025 |         0     | [0.000, 0.000]   | 1.000      |       |
| rf      | dropout     | escalate vs reversible | irrev_errors_per_min |  40 |    0.07  |    0.064 |         0     |           1     |          0     |         0.025 | [0.000, 0.000]   | 1.000      |       |
| rf      | liftoff     | escalate vs uniform    | bbt_success          |  40 |    0.722 |    0.553 |         0.125 |           0.905 |          0.775 |         0.025 | [0.125, 0.250]   | <0.001     | *     |
| rf      | liftoff     | escalate vs uniform    | bbt_drop             |  40 |    0.023 |    0.222 |        -0.125 |          -1     |          0.875 |         0     | [-0.250, -0.125] | <0.001     | *     |
| rf      | liftoff     | escalate vs uniform    | irrev_errors_per_min |  40 |    0.107 |    1.651 |        -1.34  |          -1     |          0.95  |         0     | [-1.979, -0.932] | <0.001     | *     |
| rf      | liftoff     | escalate vs reversible | bbt_success          |  40 |    0.722 |    0.655 |         0     |           0.897 |          0.25  |         0.05  | [0.000, 0.000]   | 0.404      |       |
| rf      | liftoff     | escalate vs reversible | bbt_drop             |  40 |    0.023 |    0.041 |         0     |          -1     |          0.125 |         0     | [0.000, 0.000]   | 1.000      |       |
| rf      | liftoff     | escalate vs reversible | irrev_errors_per_min |  40 |    0.107 |    0.126 |         0     |           0.333 |          0.025 |         0.1   | [0.000, 0.000]   | 1.000      |       |
| rf      | noise       | escalate vs uniform    | bbt_success          |  40 |    0.228 |    0.247 |         0     |          -0.368 |          0.125 |         0.325 | [0.000, 0.000]   | 1.000      |       |
| rf      | noise       | escalate vs uniform    | bbt_drop             |  40 |    0     |    0.009 |         0     |          -1     |          0.075 |         0     | [0.000, 0.000]   | 1.000      |       |
| rf      | noise       | escalate vs uniform    | irrev_errors_per_min |  40 |    0.011 |    0.12  |         0     |          -0.905 |          0.125 |         0.025 | [0.000, 0.000]   | 1.000      |       |
| rf      | noise       | escalate vs reversible | bbt_success          |  40 |    0.228 |    0.086 |         0.125 |           0.86  |          0.575 |         0.075 | [0.000, 0.219]   | 0.010      | *     |
| rf      | noise       | escalate vs reversible | bbt_drop             |  40 |    0     |    0     |         0     |           0     |          0     |         0     | [0.000, 0.000]   | 1.000      |       |
| rf      | noise       | escalate vs reversible | irrev_errors_per_min |  40 |    0.011 |    0     |         0     |           1     |          0     |         0.025 | [0.000, 0.000]   | 1.000      |       |
| rf      | motion      | escalate vs uniform    | bbt_success          |  40 |    0.723 |    0.522 |         0.25  |           0.915 |          0.75  |         0.025 | [0.125, 0.250]   | <0.001     | *     |
| rf      | motion      | escalate vs uniform    | bbt_drop             |  40 |    0.023 |    0.247 |        -0.25  |          -1     |          0.825 |         0     | [-0.250, -0.125] | <0.001     | *     |
| rf      | motion      | escalate vs uniform    | irrev_errors_per_min |  40 |    0.118 |    1.959 |        -1.658 |          -1     |          0.95  |         0     | [-2.122, -1.178] | <0.001     | *     |
| rf      | motion      | escalate vs reversible | bbt_success          |  40 |    0.723 |    0.641 |         0     |           0.974 |          0.275 |         0.025 | [0.000, 0.000]   | 0.206      |       |
| rf      | motion      | escalate vs reversible | bbt_drop             |  40 |    0.023 |    0.044 |         0     |          -1     |          0.15  |         0     | [0.000, 0.000]   | 1.000      |       |
| rf      | motion      | escalate vs reversible | irrev_errors_per_min |  40 |    0.118 |    0.137 |         0     |           0.333 |          0.025 |         0.1   | [0.000, 0.000]   | 1.000      |       |
| rf      | fatigue     | escalate vs uniform    | bbt_success          |  40 |    0.645 |    0.5   |         0.125 |           0.751 |          0.675 |         0.175 | [0.094, 0.250]   | 0.009      | *     |
| rf      | fatigue     | escalate vs uniform    | bbt_drop             |  40 |    0.031 |    0.256 |        -0.25  |          -0.996 |          0.775 |         0.025 | [-0.281, -0.125] | <0.001     | *     |
| rf      | fatigue     | escalate vs uniform    | irrev_errors_per_min |  40 |    0.079 |    2.139 |        -2.237 |          -0.997 |          0.875 |         0.025 | [-2.506, -1.578] | <0.001     | *     |
| rf      | fatigue     | escalate vs reversible | bbt_success          |  40 |    0.645 |    0.617 |         0     |           0.19  |          0.3   |         0.2   | [0.000, 0.000]   | 1.000      |       |
| rf      | fatigue     | escalate vs reversible | bbt_drop             |  40 |    0.031 |    0.031 |         0     |           0     |          0.1   |         0.1   | [0.000, 0.000]   | 1.000      |       |
| rf      | fatigue     | escalate vs reversible | irrev_errors_per_min |  40 |    0.079 |    0.087 |         0     |          -0.048 |          0.075 |         0.075 | [0.000, 0.000]   | 1.000      |       |
| rf      | combined    | escalate vs uniform    | bbt_success          |  40 |    0.177 |    0.217 |         0     |          -0.474 |          0.075 |         0.4   | [-0.062, 0.000]  | 1.000      |       |
| rf      | combined    | escalate vs uniform    | bbt_drop             |  40 |    0.014 |    0.047 |         0     |          -0.944 |          0.175 |         0.025 | [0.000, 0.000]   | 1.000      |       |
| rf      | combined    | escalate vs uniform    | irrev_errors_per_min |  40 |    0.038 |    0.535 |         0     |          -0.974 |          0.275 |         0.025 | [0.000, 0.000]   | 0.210      |       |
| rf      | combined    | escalate vs reversible | bbt_success          |  40 |    0.177 |    0.058 |         0.062 |           0.809 |          0.525 |         0.1   | [0.000, 0.188]   | 0.031      | *     |
| rf      | combined    | escalate vs reversible | bbt_drop             |  40 |    0.014 |    0.003 |         0     |           0.6   |          0.025 |         0.1   | [0.000, 0.000]   | 1.000      |       |
| rf      | combined    | escalate vs reversible | irrev_errors_per_min |  40 |    0.038 |    0     |         0     |           1     |          0     |         0.125 | [0.000, 0.000]   | 1.000      |       |
