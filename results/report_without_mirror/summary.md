Results over 6 signer-independent fold(s), 1 seed(s). Mean +- std (percent).

| model | top-1 | top-5 | macro-F1 | params | CPU ms / clip | ECE (calibrated) |
|---|---|---|---|---|---|---|
| svm | 73.4 +- 9.0 | 86.3 +- 7.6 | 71.0 +- 11.1 | - | - | - |
| lstm | 72.7 +- 6.0 | 91.9 +- 5.6 | 69.5 +- 9.4 | 711,357 | 2.52 | 0.076 |
| transformer | 78.0 +- 8.9 | 91.1 +- 6.7 | 75.3 +- 9.5 | 458,300 | 0.89 | 0.091 |