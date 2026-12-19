"""
@author: Ekenedrichukwu Obianom
"""

# %%
## importing the libraries
import numpy as np
from Wave_Masking.signal_alter import Reform
from pathlib import Path
from sklearn.linear_model import SGDRegressor
from sklearn.multioutput import MultiOutputRegressor
import h5py, re, random, csv, math
import matplotlib.pyplot as plt
import argparse

# %%
## important variables
REPO_ROOT = Path(__file__).resolve().parents[0] if "__file__" in globals() else Path.cwd()
if REPO_ROOT.name == "scripts":
    REPO_ROOT = REPO_ROOT.parent

REFORM_METHODS = {
    "zero": "zero_pad",
    "sigmoid": "sigmoid_pad",
    "base": "baseline_pad",
}
DEFAULT_SOURCE_LEADS = (0, 1, 8)
DEFAULT_INPUTS = (0, 1, 8, 12, 13, 14)
DEFAULT_OUTPUTS = (6, 7, 9, 10, 11)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Wave-Masking Linear Regression (WMLR) ECG models."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data/sample",
        help="Directory containing HDF5 ECG files (default: data/sample).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Directory for CSVs, coefficients, and plots (default: outputs).",
    )
    parser.add_argument(
        "--reform",
        choices=["zero", "sigmoid", "base"],
        default="sigmoid",
        help="Wave masking/padding mode (default: sigmoid).",
    )
    parser.add_argument(
        "--source-leads",
        type=int,
        nargs=3,
        default=list(DEFAULT_SOURCE_LEADS),
        metavar=("L1", "L2", "L3"),
        help="Three distinct source lead indices (default: 0 1 8).",
    )
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-iter-per-batch", type=int, default=1)
    parser.add_argument("--eta0", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--test-start", type=float, default=0.8)
    parser.add_argument("--test-finish", type=float, default=1.0)
    parser.add_argument("--index-csv", type=Path, default=None,
        help="Optional CSV containing a precomputed dataset index permutation.",)
    parser.add_argument("--show", action="store_true", default=True,
        help="Display matplotlib window after saving the figure.",)
    
    return parser.parse_args()

def validate_source_leads(
    source_leads: list[int] | tuple[int, ...] | None,
    num_leads: int,
) -> list[int]:
    """Validate a 3-lead index list against the ECG channel count."""
    leads = list(DEFAULT_SOURCE_LEADS if source_leads is None else source_leads)

    if len(leads) != 3:
        raise ValueError(
            f"source_leads must contain exactly 3 lead indices, got {len(leads)}: {leads}"
        )

    for idx in leads:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(f"Lead indices must be integers, got {idx!r}")
        if idx < 0 or idx >= num_leads:
            raise IndexError(
                f"Lead index {idx} is out of bounds for ECG with {num_leads} leads (0..{num_leads - 1})"
            )

    if len(set(leads)) != 3:
        raise ValueError(f"source_leads should contain 3 distinct leads, got {leads}")

    return leads

def list_h5_files(data_dir: Path) -> list[Path]:
    """Return HDF5 files sorted numerically by leading ID when present."""
    files = [p for p in data_dir.iterdir() if p.is_file() and p.suffix == ".h5"]

    def sort_key(path: Path) -> tuple[int, str]:
        match = re.match(r"(\d+)", path.stem)
        if match:
            return (0, f"{int(match.group(1)):012d}_{path.name}")
        return (1, path.name)

    return sorted(files, key=sort_key)

def extract_reform_ecg(
        file_path: Path,
        reform: str | None = None,
        source_leads: list[int] | tuple[int, ...] | None = None,
        ) -> np.ndarray:
    """Load an HDF5 ECG record (in mV) and append reform-padded leads."""
    if reform not in REFORM_METHODS:
        raise ValueError(f"Unsupported reform method: {reform!r}")

    method_name = REFORM_METHODS[reform]

    with h5py.File(file_path, "r") as f:
        ecg = np.asarray(f["filtered"]).T
        baseline = np.asarray(f["baseline"]).T
        fpt = np.asarray(f["FPT"]).T

    if ecg.ndim != 2:
        raise ValueError(f"Expected 2D ECG array (samples, leads), got shape {ecg.shape}")

    leads = validate_source_leads(source_leads, num_leads=ecg.shape[1])

    sections = [
        ("PQRS", [0], None),
        ("QRST", [1], baseline),
        ("TP", [2], baseline),
    ]

    current = ecg[:, leads]
    for section, lead, section_baseline in sections:
        reform_kwargs = {"ECG": current, "FPT": fpt}
        if section_baseline is not None:
            reform_kwargs["baseline"] = section_baseline
        template = Reform(**reform_kwargs)
        current = getattr(template, method_name)(section=section, lead=lead, speech=False)

    return np.hstack((ecg, current))


# %%
def main(args: argparse.Namespace) -> None:
    # %%
    ## important variables
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = args.data_dir if args.data_dir.is_absolute() else REPO_ROOT / args.data_dir
    reform_mode = args.reform
    column_size = 15  # 12 ECG leads + 3 reformed leads
    batch_size = args.batch_size
    epochs = args.epochs
    max_iter_per_batch = args.max_iter_per_batch
    test_start = args.test_start
    test_finish = args.test_finish
    source_leads = args.source_leads
    inputs = list(DEFAULT_INPUTS)
    outputs = list(DEFAULT_OUTPUTS)

    # %%
    ## importing the dataset
    files = list_h5_files(data_dir)  # already returns list[Path]

    # Randomise the train test validation 80:20 split
    indexes = list(range(len(files)))
    random.Random(args.seed).shuffle(indexes)

    split_start = int(len(indexes) * test_start)
    split_end = int(len(indexes) * test_finish)
    test_idx = set(indexes[split_start:split_end])

    test_set = [files[i] for i in indexes[split_start:split_end]]
    train_set = [files[i] for i in indexes if i not in test_idx]

    if not train_set or not test_set:
        raise ValueError(
            f"Invalid split for {len(files)} file(s): train={len(train_set)}, test={len(test_set)}. "
            "Add more .h5 files or adjust test_start/test_finish."
        )

    # Calculate the number of mini-batches
    n_batches = math.ceil(len(train_set) / batch_size)

    # %%
    ## Training loop
    # Initialize SGDRegressor for partial fitting (using stochastic gradient descent)
    reg = SGDRegressor(eta0=args.eta0, random_state=args.seed)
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
                ecg = extract_reform_ecg(train_set[patient], reform=reform_mode, source_leads=source_leads)
                dataset = np.vstack((dataset, ecg))
            
            # Divide batch into x and y       
            x_batch = dataset[:, inputs]
            y_batch = dataset[:, outputs]

            # Perform partial fitting for each mini-batch
            for k in range(max_iter_per_batch):
                regressor.partial_fit(x_batch, y_batch)
                print(f'Fitting iteration {k + 1}/{max_iter_per_batch} of batch {i + 1}/{n_batches} of epoch {epoch + 1}/{epochs} done.')

    # %%
    ## Test results
    print("Now Testing")
    Test_results = []
    all_y_test, all_y_pred = [], []
    for i, file_path in enumerate(test_set):
        ecg = extract_reform_ecg(file_path, reform=reform_mode, source_leads=source_leads)
        # Divide batch into x and y     
        x_test = ecg[:, inputs]
        y_test = ecg[:, outputs]
        
        # Predict and calculate batch loss
        y_pred = regressor.predict(x_test)

        all_y_test.append(y_test)
        all_y_pred.append(y_pred)
        
        correlation_list = []
        rmse_list = []
        for j in range(y_pred.shape[1]):
            if np.std(y_test[:, j]) == 0 or np.std(y_pred[:, j]) == 0:
                r = np.nan
            else:
                r = float(np.corrcoef(y_test[:, j], y_pred[:, j])[0, 1])
            correlation_list.append(r)
            
            rmse = np.sqrt(np.mean((y_test[:,j] - y_pred[:,j]) ** 2))
            rmse_list.append(rmse)
            
        Test_results.append(correlation_list + rmse_list)
        print(f"Testing {i+1}/{len(test_set)} done.")

    y_test_all = np.vstack(all_y_test)
    y_pred_all = np.vstack(all_y_pred)

    output_names = [f"lead_{idx}" for idx in outputs]
    corr_headers = [f"corr_{name}" for name in output_names]
    rmse_headers = [f"rmse_{name}" for name in output_names]
    results_headers = corr_headers + rmse_headers

    # Save predicted and ground-truth output leads with headers
    with open(output_dir / f"y_pred_for_{reform_mode}.csv", mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(output_names)
        writer.writerows(y_pred_all)

    with open(output_dir / f"y_test_for_{reform_mode}.csv", mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(output_names)
        writer.writerows(y_test_all)

    # Save per-patient test metrics with headers
    with open(output_dir / f"Test_results_for_{reform_mode}.csv", mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(results_headers)
        writer.writerows(Test_results)

    # Calculate average for each column (ignoring NaNs from flat leads)
    results_arr = np.asarray(Test_results, dtype=float)
    column_averages = np.nanmean(results_arr, axis=0).tolist() if results_arr.size else []

    # Save the test averages with matching headers
    with open(output_dir / f"Test_averages_for_{reform_mode}.csv", mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(results_headers)
        if column_averages:
            writer.writerow(column_averages)

    print("Testing completed and saved.")

# Save the coefficients to a text file (with clear estimator headers)
    with open(output_dir / f"model_coefficients_for_{reform_mode}.txt", "w") as f:
        for idx, estimator in enumerate(regressor.estimators_):
            target_col = outputs[idx] if idx < len(outputs) else idx
            f.write(f"# Estimator {idx} (target_col={target_col}) - coef\n")
            np.savetxt(f, estimator.coef_.reshape(1, -1))
            f.write(f"# Estimator {idx} (target_col={target_col}) - intercept\n")
            np.savetxt(f, estimator.intercept_.reshape(1, -1))
            f.write("\n")

    # %%
    x = np.arange(len(y_test)) / 500  # 500 samples per second

    # Plot results
    plt.figure(dpi=500)
    plt.plot(x, y_test[:, 4], color='blue', label='Original')
    plt.plot(x, y_pred[:, 4], color='red', label='Predicted')
    plt.title('Lead V1')
    plt.xlabel('Time (s)')
    plt.ylabel('mV')
    plt.legend()
    plt.savefig(output_dir / f"lead_v1_{reform_mode}.png", bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main(parse_args())