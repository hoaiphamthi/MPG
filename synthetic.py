import numpy as np
import time        
import pandas as pd
import os
import warnings
import matplotlib.pyplot as plt
import autograd.numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings('ignore')
import warnings
warnings.filterwarnings("ignore", message="delta_grad == 0.0")

epsilon = 1e-6
max_iters=50000
n= 60
lam0 = n/2
n_runs = 10
display = False

def plot_results(pg_res, mpg_res, gda_res, pgb_res,
                pg_stop, mpg_stop, gda_stop, pgb_stop,
                pg_val, mpg_val, gda_val, pgb_val,
                pg_steps, mpg_steps, gda_steps, pgb_steps,
                eta0PG, eta1PG, eta0MPG, eta1MPG,
                pg_times, mpg_times, gda_times,pgb_times,n,run,
                save_path=None):    
    eta0_PG = eta0PG
    eta1_PG = eta1PG
    eta0_MPG = eta0MPG
    eta1_MPG = eta1MPG
    
    f_min = min(min(pg_val), min(mpg_val), min(gda_val))
    markers = ['o', 's', 'D', '^', 's']

    # Plot 1: Objective function value
    plt.figure(figsize=(9, 6))
    plt.semilogy(np.array(pg_val)-f_min, label=f'PG-NGD [{eta0_PG},{eta1_PG}]',
                linestyle='-', linewidth=4, marker=markers[0], markevery=10, markersize=10, color='blue')
    plt.semilogy(np.array(gda_val)-f_min, label='GDA',
                linestyle='-', linewidth=4, marker=markers[1], markevery=10, markersize=10, color='green')
    plt.semilogy(np.array(mpg_val)-f_min, label=f'MPG-NGD [{eta0_MPG},{eta1_MPG}]',
                linestyle='-', linewidth=4, marker=markers[2], markevery=10, markersize=10, color='red')
    plt.semilogy(np.array(pgb_val)-f_min, label='PGB',
                linestyle='-', linewidth=4, marker=markers[3], markevery=10, markersize=10, color='yellow')
    plt.xlabel('Iterations', fontsize=16)
    plt.ylabel(r'$f(x^k) - f^*$', fontsize=16)
    plt.legend(fontsize=20)
    plt.grid(True, which='major', linestyle='--', alpha=0.7) 
    plt.minorticks_off
    plt.title(f'Synthetic - n={n} - the {run}-th run',fontsize=16)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    if save_path:
        #plt.savefig(f'{save_path}_function_value.png', dpi=300, bbox_inches='tight')
        #plt.savefig(f'{save_path}_function_value.png', dpi=300, bbox_inches='tight')
        filename = f"function_value_run_{run}.pdf"
        plt.savefig(os.path.join(save_path, filename), bbox_inches='tight')
        plt.show()
    plt.close()

    # Plot 2: Step size
    plt.figure(figsize=(9, 6))
    plt.semilogy(pg_steps, label=f'PG-NGD [{eta0_PG},{eta1_PG}]',
                linestyle='-', linewidth=4, marker=markers[0], markevery=10, markersize=10, color='blue')
    plt.semilogy(gda_steps, label='GDA',
                linestyle='-', linewidth=4, marker=markers[1], markevery=10, markersize=10, color='green')
    plt.semilogy(mpg_steps, label=f'MPG-NGD [{eta0_MPG},{eta1_MPG}]',
                linestyle='-', linewidth=4, marker=markers[2], markevery=10, markersize=10, color='red')
    plt.semilogy(pgb_steps, label='PGB',
                linestyle='-', linewidth=4, marker=markers[3], markevery=10, markersize=10, color='yellow')
    plt.xlabel('Iterations', fontsize=16)
    plt.ylabel(r'$\lambda_k$', fontsize=16)
    plt.legend(fontsize=16)
    plt.grid(True, which='major', linestyle='--', alpha=0.7)
    plt.minorticks_off()
    plt.title(f'Synthetic - n={n} - the {run}-th run ',fontsize=16)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    if save_path:
        #plt.savefig(f'{save_path}_step_size.png', dpi=300, bbox_inches='tight')
        filename = f"step_size_run_{run}.pdf"
        plt.savefig(os.path.join(save_path, filename), bbox_inches='tight')
        plt.show()
    plt.close()



    plt.figure(figsize=(9, 6))
    plt.semilogy(pg_stop, label=f'PG-NGD [{eta0_PG},{eta1_PG}]',
                linestyle='-', linewidth=4, marker=markers[0], markevery=10, markersize=10, color='blue')
    plt.semilogy(gda_stop, label='GDA',
                linestyle='-', linewidth=4, marker=markers[1], markevery=10, markersize=10, color='green' )
    plt.semilogy(mpg_stop, label=f'MPG-NGD [{eta0_MPG},{eta1_MPG}]',
                linestyle='-', linewidth=4, marker=markers[2], markevery=10, markersize=10,color='red')
    plt.semilogy(pgb_stop, label='PGB',
                linestyle='-', linewidth=4, marker=markers[3], markevery=10, markersize=10, color='yellow' )
    plt.xlabel('Iterations', fontsize=16)
    plt.ylabel(r'$||x^{k+1} - x^k|| / \lambda_k$', fontsize=16)
    plt.legend(fontsize=19)
    plt.grid(True, which='major', linestyle='--', alpha=0.7)
    plt.minorticks_off()
    plt.title(f'Synthetic - n={n} - the {run}-th run',fontsize=16)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    if save_path:
        #plt.savefig(f'{save_path}_difference_norm.png', dpi=300, bbox_inches='tight')
        filename = f"difference_norm_run_{run}.pdf"
        plt.savefig(os.path.join(save_path, filename), bbox_inches='tight')
        plt.show()
    plt.close()

    #Plot 1
    plt.figure(figsize=(9, 6))
    plt.semilogy(pg_times, np.array(pg_val)-f_min, label=f'PG-NGD [{eta0_PG},{eta1_PG}]',
                 linestyle='-', linewidth=4, marker=markers[0], markevery=10, markersize=10,color='blue')
    plt.semilogy(gda_times, np.array(gda_val)-f_min, label='GDA',
                 linestyle='-', linewidth=4, marker=markers[1], markevery=10, markersize=10,  color='green')
    plt.semilogy(mpg_times, np.array(mpg_val)-f_min, label=f'MPG-NGD [{eta0_MPG},{eta1_MPG}]',
                 linestyle='-', linewidth=4, marker=markers[2], markevery=10, markersize=10, color='red')
    plt.semilogy(pgb_times, np.array(pgb_val)-f_min, label='PGB',
                 linestyle='-', linewidth=4, marker=markers[3], markevery=10, markersize=10,  color='yellow')
    plt.xlabel('Time (s)', fontsize=16)
    plt.ylabel(r'$f(x^k) - f^*$', fontsize=16)
    plt.legend(fontsize=20)
    plt.grid(True, which='major', linestyle='--', alpha=0.7)
    plt.minorticks_off()
    plt.title(f'Synthetic - n={n} - the {run}-th run',fontsize=16)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    if save_path:
        #plt.savefig(f'{save_path}_function_value_time.png', dpi=300, bbox_inches='tight')
        filename = f"function_value_time_run_{run}.pdf"
        plt.savefig(os.path.join(save_path, filename), bbox_inches='tight')
        plt.show()
    plt.close()

    #Plot 2
    plt.figure(figsize=(9, 6))
    plt.semilogy(pg_times, pg_steps, label=f'PG-NGD [{eta0_PG},{eta1_PG}]',
                 linestyle='-', linewidth=4, marker=markers[0], markevery=10, markersize=10, color='blue')
    plt.semilogy(gda_times, gda_steps, label='GDA',
                 linestyle='-', linewidth=4, marker=markers[1], markevery=10, markersize=10, color='green')
    plt.semilogy(mpg_times, mpg_steps, label=f'MPG-NGD [{eta0_MPG},{eta1_MPG}]',
                 linestyle='-', linewidth=4, marker=markers[2], markevery=10, markersize=10, color='red')
    plt.semilogy(pgb_times, pgb_steps, label='PGB',
                 linestyle='-', linewidth=4, marker=markers[3], markevery=10, markersize=10, color='yellow')
    plt.xlabel('Time (s)', fontsize=16)
    plt.ylabel(r'$\lambda_k$', fontsize=16)
    plt.legend(fontsize=20)
    plt.grid(True, which='major', linestyle='--', alpha=0.7)
    plt.minorticks_off()
    plt.title(f'Synthetic - n={n} - the {run}-th run',fontsize=16)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    if save_path:
        #plt.savefig(f'{save_path}_step_size_time.png', dpi=300, bbox_inches='tight')
        filename = f"step_size_time_run_{run}.pdf"
        plt.savefig(os.path.join(save_path, filename), bbox_inches='tight')
        plt.show()
    plt.close()

    # Plot 3
    plt.figure(figsize=(9, 6))
    plt.semilogy(pg_times, pg_stop, label=f'PG-NGD [{eta0_PG},{eta1_PG}]',
                 linestyle='-', linewidth=4, marker=markers[0], markevery=10, markersize=10, color='blue')
    plt.semilogy(gda_times, gda_stop, label='GDA',
                 linestyle='-', linewidth=4, marker=markers[1], markevery=10, markersize=10,  color='green')
    plt.semilogy(mpg_times, mpg_stop, label=f'MPG-NGD [{eta0_MPG},{eta1_MPG}]',
                 linestyle='-', linewidth=4, marker=markers[2], markevery=10, markersize=10, color='red')
    plt.semilogy(pgb_times, pgb_stop, label='PGB',
                 linestyle='-', linewidth=4, marker=markers[3], markevery=10, markersize=10,  color='yellow')
    plt.xlabel('Time (s)', fontsize=16)
    plt.ylabel(r'$||x^{k+1} - x^k|| / \lambda_k$', fontsize=16)
    plt.legend(fontsize=20)
    plt.grid(True, which='major', linestyle='--', alpha=0.7)
    plt.minorticks_off()
    plt.title(f'Synthetic - n={n} - the {run}-th run',fontsize=16)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    if save_path:
        #plt.savefig(f'{save_path}_difference_norm_time.png', dpi=300, bbox_inches='tight')
        filename = f"difference_norm_time_run_{run}.pdf"
        plt.savefig(os.path.join(save_path, filename), bbox_inches='tight')
        plt.show()
    plt.close()

def Pc(w, set_c="box"):
    w = np.ravel(w)
    n = len(w)
    r = 1
    l, u = -1, n

    if set_c == "R_positive":
        return np.maximum(w, 0)
    elif set_c == "box":
        return np.clip(w, l, u)
    elif set_c == "ball":
        return (r / max(np.linalg.norm(w), r)) * w
    return w

def projection_simplex(v, z=n):
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(n) + 1
    cond = u - cssv / ind > 0
    if not np.any(cond):
        w = np.zeros_like(v)
        w[np.argmax(v)] = z
        return w
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    w = np.maximum(v - theta, 0)
    return w

def PGNgd(f, f_dx, x0, max_iters=max_iters, lambda0=lam0, eta0=0.5, eta1=0.49,
          epsilon=epsilon, ek=lambda k: 0.1*(np.log(k+1))**5.7/(k+1)**1.1):
    
    start = time.perf_counter()
    times = [0.0]
    x_prev = x0.copy()
    lambda_k = lambda0
    res = [x_prev.copy()]
    vals = []
    steps = [lambda_k]
    stops = []


    grad_prev = f_dx(x_prev)
    x_curr = projection_simplex(x_prev - lambda_k * grad_prev)
    f_prev = f(x_prev)
    f_curr = f(x_curr)
    res.append(x_curr.copy())
    vals.append(f_curr)
    stops.append(np.linalg.norm(x_curr - x_prev) / lambda_k)

    for t in range(max_iters):
        grad_curr = f_dx(x_curr)
        grad_diff = grad_curr - grad_prev
        x_diff = x_curr - x_prev

        if np.linalg.norm(grad_diff) > (eta0 / lambda_k) * np.linalg.norm(x_diff):
            lambda_k = eta1 * np.linalg.norm(x_diff) / np.linalg.norm(grad_diff)
        else:
            lambda_k = (1 + ek(t)) * lambda_k

        x_next = projection_simplex(x_curr - lambda_k * grad_curr)
        f_next = f(x_next)
        res.append(x_next.copy())
        vals.append(f_next)
        steps.append(lambda_k)
        stops.append(np.linalg.norm(x_next - x_curr) / lambda_k)
        times.append(time.perf_counter() - start)
        if np.linalg.norm(x_next - x_curr) / lambda_k <= epsilon:
            break

        x_prev, x_curr = x_curr, x_next
        grad_prev = grad_curr

    elapsed = time.perf_counter() - start
    return {
        'x_opt': x_next,
        'f_opt': f(x_next),
        'values': vals,
        'trajectory': res,
        'steps': steps,
        'stops': stops,
        'time': elapsed,
        'times':times,
        'iters': len(vals)-1
    }

def MPGNgd(f, f_dx, x0, max_iters=max_iters, lambda0=lam0, eta0=0.5, eta1=0.49,
          epsilon=epsilon, ek=lambda k: 0.1*(np.log(k+1))**5.7/(k+1)**1.1):
    
    start = time.perf_counter()
    times = [0.0]
    x_prev = x0.copy()
    lambda_k = lambda0
    res = [x_prev.copy()]
    vals = []
    steps = [lambda_k]
    stops = []


    grad_prev = f_dx(x_prev)
    x_curr = projection_simplex(x_prev - lambda_k * grad_prev)
    f_prev = f(x_prev)
    f_curr = f(x_curr)
    res.append(x_curr.copy())
    vals.append(f_curr)
    stops.append(np.linalg.norm(x_curr - x_prev) / lambda_k)

    for t in range(max_iters):
        grad_curr = f_dx(x_curr)
        x_diff = x_curr - x_prev

        if f(x_curr)-f(x_prev) - (grad_prev)@(x_diff) > (eta0 / lambda_k) * np.linalg.norm(x_diff)**2:
            lambda_k = eta1 * np.linalg.norm(x_diff)**2 / (f(x_curr)-f(x_prev) - (grad_prev)@(x_diff))
        else:
            lambda_k = (1 + ek(t)) * lambda_k
        x_next = projection_simplex(x_curr - lambda_k * grad_curr)
        f_next = f(x_next)
        res.append(x_next.copy())
        vals.append(f_next)
        steps.append(lambda_k)
        stops.append(np.linalg.norm(x_next - x_curr) / lambda_k)
        times.append(time.perf_counter() - start)
        if np.linalg.norm(x_next - x_curr) / lambda_k <= epsilon:
            break

        x_prev, x_curr = x_curr, x_next
        grad_prev = grad_curr

    elapsed = time.perf_counter() - start
    return {
        'x_opt': x_next,
        'f_opt': f(x_next),
        'values': vals,
        'trajectory': res,
        'steps': steps,
        'stops': stops,
        'time': elapsed,
        'times':times,
        'iters': len(vals)-1
    }

def GDA(f, f_dx, x0, max_iters=max_iters, lambda0=lam0, sigma=0.1, K=0.5, epsilon=epsilon):
    start = time.perf_counter()
    times = [0.0]
    x_prev = x0.copy()
    lambda_k = lambda0
    res = [x_prev.copy()]
    vals = []
    steps = [lambda_k]
    stops = []

    grad_prev = f_dx(x_prev)
    x_curr = projection_simplex(x_prev - lambda_k * grad_prev)
    f_prev = f(x_prev)
    f_curr = f(x_curr)
    res.append(x_curr.copy())
    vals.append(f_curr)
    stops.append(np.linalg.norm(x_curr - x_prev) / lambda_k)


    for t in range(max_iters):
        grad_curr = f_dx(x_curr)


        if f(x_curr) - f(x_prev) + sigma * np.dot(f_dx(x_prev), x_prev - x_curr) <= 0:
            lambda_k = lambda_k 
        else:
            lambda_k = K * lambda_k

        x_next = projection_simplex(x_curr - lambda_k * grad_curr)
        f_next = f(x_next)

        res.append(x_next.copy())
        vals.append(f_next)
        steps.append(lambda_k)
        stops.append(np.linalg.norm(x_next - x_curr) / lambda_k)
        times.append(time.perf_counter() - start)
        if np.linalg.norm(x_next - x_curr) / lambda_k <= epsilon:
            break
        x_prev, x_curr = x_curr, x_next

    elapsed = time.perf_counter() - start

    return {
        'x_opt': x_curr,
        'f_opt': f(x_next),
        'values': vals,
        'trajectory': res,
        'steps': steps,
        'stops': stops,
        'time': elapsed,
        'times': times,
        'iters': len(vals)-1
    }
def PGB(f, f_dx, x0, max_iters=max_iters, lambda0=lam0, beta=0.5, c=0.1,
        epsilon=epsilon):

    start = time.perf_counter()
    times = [0.0]
    x_prev = x0.copy()
    lambda_k = lambda0

    res = [x_prev.copy()]
    vals = []
    steps = [lambda_k]
    stops = []

    grad_prev = f_dx(x_prev)
    x_curr = projection_simplex(x_prev - lambda_k * grad_prev)
    f_prev = f(x_prev)
    f_curr = f(x_curr)
    res.append(x_curr.copy())
    vals.append(f_curr)
    stops.append(np.linalg.norm(x_curr - x_prev) / lambda_k)


    for t in range(max_iters):
        grad_curr = f_dx(x_curr)
        lambda_k = lambda0

        while True:
            x_trial = projection_simplex(x_curr - lambda_k * grad_curr)
            if f(x_trial) <= f(x_curr) - c * np.linalg.norm(x_trial - x_curr)**2 / lambda_k:
                break
            lambda_k *= beta
            if lambda_k <= 1e-6:
                break

        x_next = x_trial
        f_next = f(x_next)

        res.append(x_next.copy())
        vals.append(f_next)
        steps.append(lambda_k)
        stops.append(np.linalg.norm(x_next - x_curr) / lambda_k)
        times.append(time.perf_counter() - start)

        if np.linalg.norm(x_next - x_curr) / lambda_k <= epsilon:
            break

        x_prev = x_curr
        x_curr = x_next

    elapsed = time.perf_counter() - start
    return {
        'x_opt': x_next,
        'f_opt': f(x_next),
        'values': vals,
        'trajectory': res,
        'steps': steps,
        'stops': stops,
        'time': elapsed,
        'times': times,
        'iters': len(vals)-1
    }
def solver(f,f_dx,H,x0, gtol=1e-8, xtol=1e-8, verbose=0):
    n = len(x0)
    e = np.ones(n)

    f_grad = f_dx
    f_hess = H

    lin_con = LinearConstraint(e, [n], [n])

    bnds = Bounds(0, n)
    w0 = x0

    start_time = time.perf_counter()
    res = minimize(
        fun=f,
        x0=w0,
        jac=f_grad,
        hess=f_hess,
        method='trust-constr',
        constraints=[lin_con],
        bounds=bnds,
        options={'verbose': verbose, 'gtol': gtol, 'xtol': xtol}
    )
    elapsed = time.perf_counter() - start_time

    return res.fun, elapsed


np.random.seed(0)
a = np.empty(n)
a[0] = 1
a[1] = -1
for i in range(2, n - (n % 2), 2):
    val = np.random.uniform(-1, 1)
    a[i] = val
    a[i + 1] = -val
if n % 2 == 1:
    a[-1] = 0

def f(x):
    x = np.ravel(x)
    num = n + np.sum(x**2) + np.sum(np.sin(x)) - a @ x
    den = (1 + n + (a @ x))
    return num / den

def f_dx(x):
    x = np.ravel(x)
    num = n + np.sum(x**2) + np.sum(np.sin(x)) - a @ x
    den = (1 + n + (a @ x))
    grad_num = 2*x + (np.cos(x)) - a
    grad_den = a
    return (den * grad_num - num * grad_den) / (den**2)

def f_hessian(x):
    x = np.ravel(x)
    num = n + np.sum(x**2) + np.sum(np.sin(x)) - a @ x
    den = 1 + n + a @ x 
    grad_num = 2*x + np.cos(x) - a
    H_num = 2*np.eye(n) - np.diag(np.sin(x))

    term1 = den * H_num
    term2 = np.outer(grad_num, a) + np.outer(a, grad_num)
    term3 = 2 * num * np.outer(a, a)

    H = (term1 - term2) / (den**2) + term3 / (den**3)
    return H
def get_exampleSynthetic(m_iters=max_iters, e=epsilon):

    x0 = np.random.uniform(0, n, size=n)
    x0=(x0)/np.sum(x0)

    print("🔹 Running algorithms...")
    pgngd_res = PGNgd(f, f_dx, x0, max_iters=m_iters, epsilon=e)
    mpgngd_res = MPGNgd(f, f_dx, x0, max_iters=m_iters, epsilon=e)
    gda_res    = GDA(f, f_dx, x0, max_iters=m_iters, epsilon=e)
    pgb_res    = PGB(f, f_dx, x0, max_iters=m_iters, epsilon=e)
    solver_res = solver(f,f_dx,f_hessian,x0)

    results = {
        'PGNgd': pgngd_res,
        'MPGNgd': mpgngd_res,
        'GDA': gda_res,
        'PGB': pgb_res,
        'solver': solver_res
    }

    return results


if __name__ == "__main__":
    all_results = []

    for run in range(n_runs):
        print(f"\n Run {run + 1}/{n_runs}")
        results = get_exampleSynthetic() 

        summary = []
        for name, res in results.items():
            if name == 'solver':
                f_opt, t = res
                summary.append({
                    'Run': run + 1,
                    'Algorithm': name,
                    'f(x_opt)': f_opt,
                    'Iterations': np.nan,
                    'Time (s)': t,
                    'Steps': np.nan
                })
            else:
                avg_step = np.mean(res['steps']) if 'steps' in res else np.nan
                summary.append({
                    'Run': run + 1,
                    'Algorithm': name,
                    'f(x_opt)': res['f_opt'],
                    'Iterations': res['iters'],
                    'Time (s)': res['time'],
                    'Steps': avg_step
                })
        all_results.extend(summary)

        if display:
            pg_res  = results['PGNgd']
            mpg_res = results['MPGNgd']
            gda_res = results['GDA']
            pgb_res = results['PGB']

            save_dir = f"results_synthetic"
            os.makedirs(save_dir, exist_ok=True)

            plot_results(
                pg_res=pg_res['trajectory'], mpg_res=mpg_res['trajectory'],
                gda_res=gda_res['trajectory'], pgb_res=pgb_res['trajectory'],
                pg_stop=pg_res['stops'], mpg_stop=mpg_res['stops'],
                gda_stop=gda_res['stops'], pgb_stop=pgb_res['stops'],
                pg_val=pg_res['values'], mpg_val=mpg_res['values'],
                gda_val=gda_res['values'], pgb_val=pgb_res['values'],
                pg_steps=pg_res['steps'], mpg_steps=mpg_res['steps'],
                gda_steps=gda_res['steps'], pgb_steps=pgb_res['steps'],
                eta0PG=0.5, eta1PG=0.49, eta0MPG=0.5, eta1MPG=0.49,
                pg_times=pg_res['times'], mpg_times=mpg_res['times'],
                gda_times=gda_res['times'], pgb_times=pgb_res['times'],run = run + 1,
                n=n, save_path=save_dir
            )

    df_all = pd.DataFrame(all_results)
    df_mean = df_all.groupby("Algorithm").agg({
        'f(x_opt)': 'mean',
        'Iterations': 'mean',
        'Time (s)': 'mean',
        'Steps': 'mean'
    }).reset_index()
    df_mean.insert(0, 'Run', 'AVERAGE')

    df_all_with_avg = pd.concat([df_all, df_mean], ignore_index=True)

    df_all_with_avg['f(x_opt)'] = df_all_with_avg['f(x_opt)'].round(10)
    df_all_with_avg['Iterations'] = df_all_with_avg['Iterations'].round(4)
    df_all_with_avg['Time (s)'] = df_all_with_avg['Time (s)'].round(4)
    df_all_with_avg['Steps'] = df_all_with_avg['Steps'].round(4)

    output_path = os.path.join("results_synthetic", f"synthetic_n={n}.csv")
    df_all_with_avg.to_csv(output_path, index=False, na_rep='-')

    print(f"\n===== AVERAGE OVER {n_runs} RUNS - n = {n} =====")
    print(df_mean.to_string(index=False,
            formatters={
                'f(x_opt)': lambda x: f"{x:.10f}",
                'Iterations': lambda x: f"{x:.4f}",
                'Time (s)': lambda x: f"{x:.4f}",
                'Steps': lambda x: f"{x:.4f}"
            }
        ).replace("NaN", "-  "))