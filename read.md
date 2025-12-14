This is the instruction file for the code of paper "A modified projected gradient algorithm for solving quasiconvex programming over a closed convex set and applications" by Pham Thi Hoai, Nguyen Duy Hoang and Felipe Lara

1. **`SFS.py`** — Supervised Feature Selection (SFS) using mutual information.  
2. **`synthetic.py`** — The objective function is quasi-convex and does not satisfy condition (C2).


##  Project Structure
├── SFS.py                     # SFS experiment on real datasets
├── synthetic.py               # Synthetic function optimization
├── data/                      # Folder containing dataset files (e.g., parkinsons_DP.data)
├── results_SFS/               # Output results and plots from SFS.py
├── results_synthetic/         # Output results and plots from synthetic.py

## Dependencies
Install the required Python packages before running:
pip install numpy pandas matplotlib scipy npeet autograd
> `npeet` is used for mutual information estimation (kNN-based estimator)(`SFS.py`) .

##  Usage
### First, for both files, we have the following common settings:
- Adjust `n_runs` to specify the number of runs.
- `max_iters` is the maximum number of iterations.
-Adjust the stopping condition via `epsilon`.
- You need to create a folder named `results_synthetic` or `results_SFS`,respectively. The results, including the plots and the average values after `n_runs` runs, will be saved in a CSV file inside this folder.
- If you want to display the plots, set `display = True`; otherwise, set `display = False`.

The following are the specific settings for each file.
### 1. **Run Supervised Feature Selection (SFS)** - `SFS.py`
- In this file, there are two options to run:
+ Set `choice = 1` to use the existing datasets in the data folder. Loads a dataset from `data/` at the beginning of the file.
+ Set `choice = 2` to generate a random matrix `Q` (n×n) and vector `p` (n×1). The dimension n (and hence the size of Q) can be adjusted by changing the value of `n_input`.
- We use `np.random.seed()` to ensure that the matrix `Q` and the vector `p` remain consistent across runs, allowing us to reproduce and reuse the initial points `x0` from previous experiments.

### 2. **Run Synthetic Function Optimization** - `synthetic.py`
- `n` is the number of dimensions of the problem.
- The vector `a` in the objective function is randomly initialized. We also use `np.random.seed()` to keep the vector `a` consistent across runs for each corresponding `n`, and to allow the reproduction of the initial points `x0`.




