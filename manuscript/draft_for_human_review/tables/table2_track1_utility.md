| Architecture        | Config      | Achieved epsilon   | Threshold policy   |   ROC-AUC |   PR-AUC |   Brier |   Sensitivity |   Specificity |
|:--------------------|:------------|:-------------------|:-------------------|----------:|---------:|--------:|--------------:|--------------:|
| Logistic Regression | Non-private | --                 | Fixed (0.5)        |     0.882 |    0.479 |   0.051 |         0.213 |         0.997 |
| Logistic Regression | Non-private | --                 | Youden-calibrated  |     0.882 |    0.479 |   0.051 |         0.791 |         0.821 |
| Logistic Regression | eps=1       | 0.9984             | Fixed (0.5)        |     0.851 |    0.432 |   0.063 |         0     |         1     |
| Logistic Regression | eps=1       | 0.9984             | Youden-calibrated  |     0.851 |    0.432 |   0.063 |         0.784 |         0.805 |
| Logistic Regression | eps=2       | 1.9947             | Fixed (0.5)        |     0.852 |    0.434 |   0.063 |         0     |         1     |
| Logistic Regression | eps=2       | 1.9947             | Youden-calibrated  |     0.852 |    0.434 |   0.063 |         0.799 |         0.799 |
| Logistic Regression | eps=4       | 3.9955             | Fixed (0.5)        |     0.853 |    0.435 |   0.063 |         0     |         1     |
| Logistic Regression | eps=4       | 3.9955             | Youden-calibrated  |     0.853 |    0.435 |   0.063 |         0.801 |         0.799 |
| Logistic Regression | eps=8       | 7.9936             | Fixed (0.5)        |     0.853 |    0.436 |   0.063 |         0     |         1     |
| Logistic Regression | eps=8       | 7.9936             | Youden-calibrated  |     0.853 |    0.436 |   0.063 |         0.805 |         0.799 |
| MLP                 | Non-private | --                 | Fixed (0.5)        |     0.893 |    0.526 |   0.049 |         0.232 |         0.996 |
| MLP                 | Non-private | --                 | Youden-calibrated  |     0.893 |    0.526 |   0.049 |         0.71  |         0.861 |
| MLP                 | eps=1       | 0.9984             | Fixed (0.5)        |     0.871 |    0.451 |   0.065 |         0     |         1     |
| MLP                 | eps=1       | 0.9984             | Youden-calibrated  |     0.871 |    0.451 |   0.065 |         0.851 |         0.754 |
| MLP                 | eps=2       | 1.9947             | Fixed (0.5)        |     0.872 |    0.452 |   0.065 |         0     |         1     |
| MLP                 | eps=2       | 1.9947             | Youden-calibrated  |     0.872 |    0.452 |   0.065 |         0.85  |         0.768 |
| MLP                 | eps=4       | 3.9955             | Fixed (0.5)        |     0.872 |    0.453 |   0.065 |         0     |         1     |
| MLP                 | eps=4       | 3.9955             | Youden-calibrated  |     0.872 |    0.453 |   0.065 |         0.84  |         0.781 |
| MLP                 | eps=8       | 7.9936             | Fixed (0.5)        |     0.872 |    0.453 |   0.064 |         0     |         1     |
| MLP                 | eps=8       | 7.9936             | Youden-calibrated  |     0.872 |    0.453 |   0.064 |         0.834 |         0.786 |
