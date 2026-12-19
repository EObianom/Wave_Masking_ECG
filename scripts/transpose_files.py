# %%
from pathlib import Path
import h5py, re
import numpy as np

# %%
REPO_ROOT = Path.cwd()
if REPO_ROOT.name == "scripts":
    REPO_ROOT = REPO_ROOT.parent

DATA_DIR = REPO_ROOT / "data" / "sample"
OUT_DIR = REPO_ROOT / "data" / "previous"
print(DATA_DIR)
print(OUT_DIR)

# %%
files = [p for p in DATA_DIR.iterdir() if p.is_file() and p.suffix == ".h5"]
files = sorted(files, key=lambda p: (0, f"{int(re.match(r'(\d+)', p.stem).group(1)):012d}_{p.name}")
               if re.match(r"(\d+)", p.stem) else (1, p.name))
print(len(files), "files")

# %%
# check one
with h5py.File(files[0], "r") as f:
    ecg = np.asarray(f["filtered"]).T
print(files[0].name, ecg.shape)

# %%
OUT_DIR.mkdir(parents=True, exist_ok=True)

for path in files:
    with h5py.File(path, "r") as f:
        ecg = np.asarray(f["filtered"]).T

    ecg12 = ecg[:, :12]
    assert ecg12.shape == (5000, 12), (path.name, ecg12.shape)
    print(path.name, ecg.shape, "->", ecg12.shape)

    with h5py.File(OUT_DIR / path.name, "w") as f:
        f.create_dataset("ecg", data=ecg12)

print("done")

# %%
# verify
with h5py.File(OUT_DIR / files[0].name, "r") as f:
    print(list(f.keys()), f["ecg"].shape)
# %%
