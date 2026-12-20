
from sklearn.linear_model import SGDRegressor
from sklearn.multioutput import MultiOutputRegressor
import numpy as np

def train_model(
        train_set: list[str],
        inputs: list[int],
        outputs: list[int],
        column_size: int,
        extract_reform_ecg,
        data_path: str,
        n_batches: int,
        batch_size: int,
        max_iter_per_batch: int,
        epochs: int,
        reform_mode: str = 'sigmoid',
        eta0: float = 0.01,
        random_state: int = 17,
):
    # Initialize SGDRegressor for partial fitting (using stochastic gradient descent)
    reg = SGDRegressor(eta0=eta0, random_state=random_state)
    regressor = MultiOutputRegressor(reg)

    for epoch in range(epochs):
        # Train in mini-batches
        for i in range(n_batches):
            # Gather the batch dataset
            dataset = np.empty(shape = (0,column_size))
            for j in range(batch_size):
                patient = i * batch_size + j
                if patient > len(train_set) - 1:
                    break
                ecg = extract_reform_ecg(patient, train_set, data_path, reform = reform_mode)
                dataset = np.vstack((dataset, ecg))
            
            # Divide batch into x and y       
            x_batch = dataset[:, inputs]
            y_batch = dataset[:, outputs]

            # Perform partial fitting for each mini-batch
            for k in range(max_iter_per_batch):
                regressor.partial_fit(x_batch, y_batch)
                print(f'Fitting iteration {k + 1}/{max_iter_per_batch} of batch {i + 1}/{n_batches} of epoch {epoch + 1}/{epochs} done.')

    coefficients = np.vstack([est.coef_ for est in regressor.estimators_])
    intercepts = np.array([est.intercept_[0] for est in regressor.estimators_])
    return coefficients, intercepts