This is the instruction file for the code of paper "A Modified Projected Gradient Algorithm for
Solving Quasiconvex Programming with Applications" by Pham Thi Hoai and Nguyen Duy Hoang, Felipe Lara.

1. **`SFS.py`** — Supervised Feature Selection (SFS) using mutual information.  
2. **`synthetic.py`** — The objective function is quasi-convex and does not satisfy condition (C2).


##  Project Structure
├── SFS.py                     # SFS experiment on real datasets (Example 1 in our manuscript)
├── synthetic.py               # Synthetic function optimization (Example 2 in our manuscript)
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
+ Loads a dataset from `data/` at the beginning of the file.
- We use `np.random.seed()` to ensure that the matrix `Q` and the vector `p` remain consistent across runs, allowing us to reproduce and reuse the initial points `x0` from previous experiments.

### 2. **Run Synthetic Function Optimization** - `synthetic.py`
- `n` is the number of dimensions of the problem.
- The vector `a` in the objective function is randomly initialized. We also use `np.random.seed()` to keep the vector `a` consistent across runs for each corresponding `n`, and to allow the reproduction of the initial points `x0`.





