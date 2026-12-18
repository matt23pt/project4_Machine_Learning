# Project 4: projectile with air resistance, classical models vs PINN

The complete work (code, plots, results and conclusions) is in **`proyecto4_pinn_proyectil.ipynb`**.

## Files

| File | Content |
|---|---|
| `proyecto4_pinn_proyectil.ipynb` | Report and experiments |
| `simulate_projectile.py` | Simulator and generation of observations |
| `classical_models.py` | Polynomial and smoothing spline |
| `pinn_projectile.py` | Data-only neural network and PINN |
| `evaluation.py` | Metrics and classical simulator fit |
| `data/` | True trajectory and observations for seed 0, as CSV |
| `trained/` | Trained networks, reused by the notebook |

## How to run it

```
pip install numpy scipy pandas matplotlib torch nbconvert ipykernel
python simulate_projectile.py
python -m nbconvert --to notebook --execute --inplace proyecto4_pinn_proyectil.ipynb
```

The second command creates the CSV files in `data/` (the notebook does not need them: it generates the same data).
The third one runs the notebook and stores all figures and tables in it. Opening it and using "Run all" also works.

The notebook loads the networks from `trained/`, so it does not train again. To train from scratch, delete that folder:
it takes about 8 minutes on an RTX 3050 GPU. It also works without a GPU, but it is considerably slower.
If the data or the training options passed to the networks change, they are trained again automatically.

## Expected output files

| Command | Files |
|---|---|
| `simulate_projectile.py` | `data/true_trajectory.csv`, `data/obs_dense_clean.csv`, `data/obs_sparse_noisy.csv`, `data/obs_central_gap.csv`, `data/obs_early_window.csv` |
| Notebook | `trained/regimes.pt`, `trained/noise.pt`, `trained/ablation.pt`, `trained/linear_drag.pt`; figures and tables are stored inside the notebook itself |

Tested with Python 3.14, PyTorch 2.14, NumPy 2.5, SciPy 1.18 and pandas 3.0.

## Parameters

| Parameter | Value |
|---|---|
| Mass, gravity | 1 kg, 9.81 m/s² |
| True drag c | 0.02 kg/m (quadratic) |
| Launch | 30 m/s at 55° |
| Seeds | 0, 1, 2, 3 and 4 (noise and network initialization) |
| Network | 3 layers of 32 neurons, tanh |
| Training | Adam, 6000 steps, decreasing learning rate starting at 0.005 |
| Physics in the PINN | λ = 0.1, 100 instants between 0 and 5 s |
| Initial value of c (when unknown) | 0.005 kg/m |
