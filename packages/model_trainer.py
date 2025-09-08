from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def run_model_training(X, y):
    """Train a regressor on `X` (train set) and evaluate on `y` (test set).

    Expects `X` and `y` to be DataFrames and `Close` to be the continuous target.
    Prints dataset shapes and regression metrics (MSE, MAE, R2).
    """

    predictors = ['Volume', 'Open', 'High', 'Low']

    # debug shapes
    print('Train X shape:', X[predictors].shape)
    print('Train y shape:', X['Close'].shape)
    print('Test X shape:', y[predictors].shape)
    print('Test y shape:', y['Close'].shape)

    # use a fast, interpretable regressor; verbose=1 will show progress for large forests
    model = RandomForestRegressor(n_estimators=100, min_samples_split=200, random_state=42, verbose=1)

    # fit on training set
    model.fit(X[predictors], X['Close'])

    # predict on test set
    preds = model.predict(y[predictors])

    # regression metrics
    mse = mean_squared_error(y['Close'], preds)
    mae = mean_absolute_error(y['Close'], preds)
    r2 = r2_score(y['Close'], preds)

    print(f'Regression results on test set: MSE={mse:.4f}, MAE={mae:.4f}, R2={r2:.4f}')

    return model
