"""Training-fold-only preprocessing.

Problem D/G: "Fit preprocessing only on the training fold" / "Avoid
private data-dependent preprocessing unless its privacy cost is
accounted for." The scaler is fit on X_train ONLY; X_test is only ever
.transform()-ed. This is enforced by the function's shape -- there is
no code path here through which test data can influence the fitted
statistics.
"""

from sklearn.preprocessing import StandardScaler


def fit_transform_train_test(X_train, X_test):
    """Returns (X_train_scaled, X_test_scaled, fitted_scaler)."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
