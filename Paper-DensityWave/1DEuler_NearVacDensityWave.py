#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1D Compressible Euler Equations Density Wave local growth analysis.
Reproduces figures from section 4.2 of the paper.

Set load_from_npz=True (and datafile) to skip all solves and only replot
from a previously saved .npz archive.

Runs baseflow and a perturbed run for 4 volume-dissipation settings:
  1) no volume dissipation  (nd)
  2) no volume dissipation + positivity enforcement
  2) dcp volume dissipation
  3) entdcp volume dissipation

Tracks:
  - H-norm of the perturbation v(t)
  - H-norm of the error against the exact solution for each run
  - maximum eigenvalue of the Jacobian J evaluated on each run
  - maximum eigenvalue of the symmetric part of the Jacobian, J_sym
  - local growth rate of v along J_sym (Rayleigh quotient)
  - minimum density and pressure in each run as functions of time
"""

import os
import gc
from sys import path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams['text.usetex'] = True
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath} \usepackage{bm}'
from Floquet_Analysis import run_floquet


n_nested_folder = 1
folder_path, _ = os.path.split(__file__)
for _ in range(n_nested_folder):
    folder_path, _ = os.path.split(folder_path)
path.append(folder_path)

from Source.DiffEq.Quasi1dEuler import Quasi1dEuler
from Source.Solvers.PdeSolverSbp import PdeSolverSbp

tm_method = "rk4"
dt = 0.0001 # 0.0001 for paper (0.0002 also works), 0.0005 for testing
tf = 500.0

xmin = -1.0
xmax = 1.0
bc = "periodic"

disc_type = "had"
disc_nodes = "circulant"
p = 8
nelem = 1
nen = 39
had_flux = "ranocha"

# If not None, save figures as PDF with suffixes:
#   {savefile}_vH.pdf for shared norms; {savefile}_eH_baseflow.pdf, ... for each run.
# The standalone legend is saved as {savefile}_legend.pdf.
savefile = None

# Compressed data archive for fast replotting. Set load_from_npz=True to skip
# all solves/Jacobians and only regenerate plots from this file.
datafile = savefile + ".npz" if savefile is not None else "1dEuler_densitywave_near0.npz"
load_from_npz = False # skip sim and use saved data files

perturbation = 2 # if 0, use Floquet mode, If 1, use random noise on density. If 2, use random noise on all variables. 
                # if 3, use singular vector of Monodromy matrix. If 4, use eigenvector of Jacobian.
ampli = 1e-10  # Initial perturbation amplitude.
plot_floquet = False

# Plot at most approximately this many intervals over the full time span [0, tf].
# Shorter runs retain the same time spacing; None plots all available points.
plot_steps = 10000
plot_legends = False  # Add a legend inside each diagnostic figure.
separate_legend = True  # Draw one standalone legend for all diagnostics.
# Select which solution to plot: "baseflow", "perturbed", or "both".
plot_solution = "perturbed"


# Font sizes shared by all figure axes.
xlabel_fontsize = 16
ylabel_fontsize = 16
tick_fontsize = 15

# Fixed canvas and graph area (in inches), with room for labels.
figure_size = (6.5, 4.5)
# Left, bottom, width, and height as fractions of the fixed canvas.
axes_position = [1.7 / 6.5, 0.8 / 4.5, 4 / 6.5, 3 / 4.5]

# Each entry controls one figure and its lower and upper y-axis limits.
# Set either bound to None to use its automatic value.
plot_options = {
    "vH":        {"enabled": False, "ymin": None, "ymax": 10},
    "vrhoH":     {"enabled": True, "ymin": 1e-10, "ymax": 2e-2},
    "vrhouH":    {"enabled": False, "ymin": None, "ymax": None},
    "vuH":       {"enabled": False, "ymin": None, "ymax": 10},
    "veH":       {"enabled": False, "ymin": None, "ymax": 10},
    "vpH":       {"enabled": False, "ymin": None, "ymax": 10},
    "acousticH": {"enabled": True, "ymin": 1e-10, "ymax": 2e-2},
    "eH":        {"enabled": False, "ymin": None, "ymax": None},
    "erhoH":     {"enabled": True, "ymin": 1e-3, "ymax": 0.3}, #1e-3 or 1e-6
    "ent":       {"enabled": False, "ymin": None, "ymax": None},
    "lambdaJ":   {"enabled": True, "ymin": 1e-2, "ymax": 10}, #1e-2, 10 or 1e-13, 0.1
    "lambdaJsym":{"enabled": True, "ymin": 3e3, "ymax": 1e6},
    "g":         {"enabled": False, "ymin": -5e4, "ymax": 5e4},
    "minrho":    {"enabled": True, "ymin": 1e-3, "ymax": 4e-1},
    "minp":      {"enabled": False, "ymin": None, "ymax": None},
}
# Shared x-axis limits for all figures.
plot_xmin = -15
plot_xmax = 515


surf_type = {"diss_type": "nd", "fluxvec": "lf", "coeff": 1.0}
test_case = "density_wave" 
cons_obj_name = ("error", "var_error", "entropy", "time")

# Volume dissipation choices
s = int(p / 2) + 1
coeff = 0.625 / 5 ** s

settings = {
    "warp_factor": 0.0,
    "warp_type": "none",
    "jac_method": "exact",
}

cases = {
    "No diss.": {
        "diss_type": "nd",
        "use_H": False,
        "bdy_fix": False,
        "jac_type": "none",
        "s": s,
        "coeff": coeff,
        "avg_half_nodes": True,
        "enforce_positivity": False,
    },
    "No diss. + pos.": {
        "diss_type": "nd",
        "use_H": False,
        "bdy_fix": False,
        "jac_type": "none",
        "s": s,
        "coeff": coeff,
        "avg_half_nodes": True,
        "enforce_positivity": True,
    },
    "Cons. diss.": {
        "diss_type": "dcp",
        "use_H": False,
        "bdy_fix": False,
        "jac_type": "matrix",
        "s": s,
        "coeff": coeff,
        "avg_half_nodes": True,
        "enforce_positivity": False,
    },
    "Ent. diss.": {
        "diss_type": "entdcp",
        "use_H": False,
        "bdy_fix": False,
        "jac_type": "matrixmatrix",
        "s": s,
        "coeff": coeff,
        "avg_half_nodes": True,
        "enforce_positivity": False,
    },
}

colors = {
    "No diss.": "tab:blue",
    "No diss. + pos.": "tab:green",
    "Cons. diss.": "tab:orange",
    "Ent. diss.": "tab:red",
}
# Line style for each case across all diagnostics. Use "-", "--", "-.", or ":".
linestyles = {
    "No diss.": "-",
    "No diss. + pos.": "--",
    "Cons. diss.": "--",
    "Ent. diss.": "-",
}
# Edit the display text on the right. The keys identify cases in the saved data.
legend_labels = {
    "No diss.": "No diss.",
    "No diss. + pos.": "No diss. + positivity filter",
    "Cons. diss.": "Conservative-diss.",
    "Ent. diss.": "Entropy-diss.",
}
# Legend / iteration order (Ent. diss. last in legend). zorder puts Ent. diss. behind.
legend_order = list(colors.keys())
zorders = {lab: 2 + i for i, lab in enumerate(legend_order)}
zorders["Ent. diss."] = 1
zorders["Cons. diss."] = 2
#zorders["No diss."] = 3


def iter_cases(results_dict):
    """Iterate cases in legend order (only labels present in results)."""
    for case_label in legend_order:
        if case_label in results_dict:
            yield case_label, results_dict[case_label]


def plot_samples(t, values):
    """Select finite samples at a spacing based on the full simulation time."""
    t = np.asarray(t)
    values = np.asarray(values)
    finite = np.isfinite(t) & np.isfinite(values)
    t, values = t[finite], values[finite]
    if plot_steps is None or len(t) < 2:
        return t, values
    if plot_steps <= 0 or tf <= 0:
        raise ValueError("plot_steps and tf must be positive")
    # Select one sample per time bin and retain the final available point.
    bins = np.floor(t / (tf / plot_steps)).astype(np.int64)
    indices = np.r_[0, np.flatnonzero(np.diff(bins)) + 1, len(t) - 1]
    indices = np.unique(indices)
    return t[indices], values[indices]


def save_results_compressed(results: dict, data_filename: str) -> str:
    """
    Save the full results dictionary to a compressed .npz file.
    Returns the path of the written file.
    """
    if not data_filename.endswith(".npz"):
        data_filename = f"{data_filename}.npz"
    # Flat arrays (no pickle) for robust round-trips across numpy versions.
    payload = {}
    case_labels = list(results.keys())
    payload["case_labels"] = np.array(case_labels, dtype=object)
    for case_label, data in results.items():
        prefix = case_label + "/"
        for key, val in data.items():
            if val is None:
                continue
            payload[prefix + key] = np.asarray(val)
    np.savez_compressed(data_filename, **payload)
    print(f"Saved results to {data_filename}")
    return data_filename


def load_results_compressed(data_filename: str) -> dict:
    """
    Load results dictionary from a compressed .npz file created by
    save_results_compressed.
    """
    if not data_filename.endswith(".npz"):
        data_filename = f"{data_filename}.npz"
    print(f"Loading results from {data_filename}")
    with np.load(data_filename, allow_pickle=True) as data:
        # Backward compatible with older object-array saves
        if "results" in data.files:
            return dict(data["results"][0])

        case_labels = [str(lab) for lab in data["case_labels"]]
        results = {}
        for case_label in case_labels:
            prefix = case_label + "/"
            case_data = {}
            for key in data.files:
                if key.startswith(prefix):
                    case_data[key[len(prefix):]] = data[key]
            # Scalar tmax_idx was saved as a 0-d array
            if "tmax_idx" in case_data:
                case_data["tmax_idx"] = int(np.asarray(case_data["tmax_idx"]))
            if "pred0" not in case_data:
                case_data["pred0"] = None
            results[case_label] = case_data
        return results


# Collect results per case (either from disk or by running the simulations)
if load_from_npz:
    results = load_results_compressed(datafile)
else:
    results = {}

    # indices for the conservation objective components
    time_idx = [name.lower() for name in cons_obj_name].index("time")
    error_idx = [name.lower() for name in cons_obj_name].index("error")
    rho_error_idx = [name.lower() for name in cons_obj_name].index("var_error")
    entropy_idx = [name.lower() for name in cons_obj_name].index("entropy")

    print("Running with flux:", had_flux)
    for case_label, vol_diss in cases.items():
        print(f"Running case: {case_label}")

        diffeq = Quasi1dEuler([287,1.4], 'density_wave', test_case, 'constant', 'periodic', nondimensionalize=False)
        solver = PdeSolverSbp(diffeq, settings,                     # Diffeq
                        tm_method, dt, tf,                    # Time marching
                        p, 'had',             # Discretization
                        surf_type, vol_diss, had_flux,
                        nelem, nen, disc_nodes,
                        'periodic', -1., 1.,         # Domain
                        cons_obj_name,              # Other
                        print_progress=True)

        #solver.tm_atol = 1e-8
        #solver.tm_rtol = 1e-8
        if vol_diss["enforce_positivity"]:
            solver.clip_positivity = True
            solver.clip_positivity_floor = 5e-4
            solver.clip_positivity_cut = 5e-2

        if (plot_floquet and perturbation != 3) or (perturbation == 0):
            T = 20.0
            K_floquet = 5000
            solver_temp = PdeSolverSbp(diffeq, settings,                     # Diffeq
                tm_method, dt, tf,                    # Time marching
                p, 'had',             # Discretization
                {"diss_type":"nd"}, {"diss_type":"nd"}, 'ranocha',
                nelem, nen, disc_nodes,
                'periodic', -1., 1.,         # Domain
                cons_obj_name,              # Other
                print_progress=True)
            floq = run_floquet(T=T, solver=solver_temp, K=K_floquet, use_H=True)
            max_growth_rate0 = float(np.max(floq["growth_rates"]))
            eigvals_M, eigvecs_M = np.linalg.eig(floq["M"])
            idx_max = int(np.argmax(eigvals_M.real))
            del eigvals_M, floq, solver_temp
            gc.collect()
        rng = np.random.default_rng(seed=0)
        if perturbation == 0:
            pert0 = ampli * eigvecs_M[:, idx_max].real.reshape(solver.qshape, order="F")
        elif perturbation == 1:
            pert0 = ampli * 2*(np.random.rand(*solver.qshape).reshape(solver.qshape, order="F")-1)
            pert0[1::3] = 0.0
            pert0[2::3] = 0.0
        elif perturbation == 2:
            pert0 = ampli * 2*(np.random.rand(*solver.qshape).reshape(solver.qshape, order="F")-1)
        elif perturbation == 3:
            T = 20.0
            K_floquet = int(1000/20*T)
            floq = run_floquet(T=T, solver=solver, K=K_floquet, use_H=True, use_exact_sol=False)
            _,S,Vh = np.linalg.svd(floq["M"])
            pert0 = ampli * Vh[0, :].reshape(solver.qshape, order="F")
            max_growth_rate0 = np.log(S[0]) / T
            del floq, S, Vh
            gc.collect()
        elif perturbation == 4:
            solver_temp = PdeSolverSbp(diffeq, settings,                     # Diffeq
                        tm_method, dt, tf,                    # Time marching
                        p, 'had',             # Discretization
                        {"diss_type":"nd"}, {"diss_type":"nd"}, 'ranocha',
                        nelem, nen, disc_nodes,
                        'periodic', -1., 1.,         # Domain
                        cons_obj_name,              # Other
                        print_progress=True)
            RHS_jac = solver_temp.calc_RHS_jac(q=diffeq.set_q0())
            eigvals_RHS_jac, eigvecs_RHS_jac = np.linalg.eig(RHS_jac)
            idx_max = int(np.argmax(eigvals_RHS_jac.real))
            pert0 = ampli * eigvecs_RHS_jac[:, idx_max].real.reshape(solver.qshape, order="F")
            del RHS_jac, eigvals_RHS_jac, eigvecs_RHS_jac, solver_temp
            gc.collect()
        else:
            raise ValueError(f"Invalid perturbation type: {perturbation}")

        # Baseflow solve
        q0 = diffeq.set_q0()
        solver.solve(q0=q0)
        base_qsol = np.copy(solver.q_sol)
        solver.q_sol = None
        base_time = np.copy(solver.cons_obj[time_idx, :])
        base_error = np.copy(solver.cons_obj[error_idx, :])
        base_rho_error = np.copy(solver.cons_obj[rho_error_idx, :])
        base_entropy = np.copy(solver.cons_obj[entropy_idx, :])
        solver.cons_obj = None
        gc.collect()

        # Keep the full perturbed solution and its own diagnostic time series.
        solver.solve(q0=q0 + pert0)
        pert_qsol = solver.q_sol
        pert_time = np.copy(solver.cons_obj[time_idx, :])
        pert_error = np.copy(solver.cons_obj[error_idx, :])
        pert_rho_error = np.copy(solver.cons_obj[rho_error_idx, :])
        pert_entropy = np.copy(solver.cons_obj[entropy_idx, :])
        solver.q_sol = None
        solver.cons_obj = None
        k_min = min(base_qsol.shape[2], pert_qsol.shape[2])

        # Track v(t) and derived perturbation quantities in H-norm
        # Vectorized computation for speed; drop intermediates as soon as done.
        pert = pert_qsol[:, :, :k_min] - base_qsol[:, :, :k_min]
        v_H = np.sqrt(solver.energy(pert))
        vrho_H = np.sqrt(solver.energy(pert[0::3, :, :], neq=1))
        vrhou_H = np.sqrt(solver.energy(pert[1::3, :, :], neq=1))
        ve_H = np.sqrt(solver.energy(pert[2::3, :, :], neq=1))

        u_base = base_qsol[1::3, :, :k_min] / base_qsol[0::3, :, :k_min]
        u_pert = pert_qsol[1::3, :, :k_min] / pert_qsol[0::3, :, :k_min]
        p_base = diffeq.calc_p(base_qsol[:, :, :k_min])
        p_pert = diffeq.calc_p(pert_qsol[:, :, :k_min])
        vu = u_pert - u_base
        vp = p_pert - p_base

        vu_H = np.sqrt(solver.energy(vu, neq=1))
        vp_H = np.sqrt(solver.energy(vp, neq=1))

        # Acoustic norm uses linearized primitive perturbations about the numerical
        # baseflow, as in 1DEuler_FloquetPerturbationGrowth.py. Integrate the
        # quadratic density directly; solver.energy would square it again.
        delta_u = (pert[1::3] - u_base * pert[::3]) / base_qsol[::3, :, :k_min]
        delta_p = (diffeq.g - 1.0) * (
            pert[2::3] - u_base * pert[1::3] + 0.5 * u_base**2 * pert[::3]
        )
        acoustic_density = (base_qsol[::3, :, :k_min] * delta_u**2
                            + delta_p**2 / (diffeq.g * diffeq.p0))
        acoustic_H = np.sqrt(solver.conservation(acoustic_density, neq=1))

        del u_base, u_pert, p_base, p_pert, vu, vp, delta_u, delta_p, acoustic_density
        gc.collect()

        # Norms of v compare the two runs and therefore are shared by both views.
        results[case_label] = {
            "tmax_idx": k_min,
            "v_H": v_H,
            "vrho_H": vrho_H,
            "vrhou_H": vrhou_H,
            "vu_H": vu_H,
            "ve_H": ve_H,
            "vp_H": vp_H,
            "acoustic_H": acoustic_H,
            "pred0": (v_H[0] * np.exp(max_growth_rate0 * base_time[:k_min])
                      if plot_floquet else None),
        }

        # Compute the same diagnostics on each full solution. The Rayleigh quotient
        # uses their shared difference v and is available only while both runs exist.
        jac_stride = 500
        for name, qsol, time, error, rho_error, entropy in (
            ("baseflow", base_qsol, base_time, base_error, base_rho_error, base_entropy),
            ("perturbed", pert_qsol, pert_time, pert_error, pert_rho_error, pert_entropy),
        ):
            rho = qsol[::3, :, :]
            u = qsol[1::3, :, :] / rho
            pressure = 0.4 * (qsol[2::3, :, :] - 0.5 * rho * u**2)
            min_rho = np.min(rho, axis=(0, 1))
            min_p = np.min(pressure, axis=(0, 1))
            del rho, u, pressure

            lambda_max_J = np.full(qsol.shape[2], np.nan)
            lambda_max_J_sym = np.full(qsol.shape[2], np.nan)
            g = np.full(k_min, np.nan)
            idxs_to_jac = list(range(0, qsol.shape[2], jac_stride))
            if idxs_to_jac[-1] != qsol.shape[2] - 1:
                idxs_to_jac.append(qsol.shape[2] - 1)
            for i in idxs_to_jac:
                J = solver.calc_RHS_jac(q=qsol[:, :, i], exact_dfdq=False)
                J_sym = 0.5 * (J + J.T)
                lambda_max_J[i] = float(np.max(np.linalg.eigvals(J).real))
                lambda_max_J_sym[i] = float(np.max(np.linalg.eigvalsh(J_sym.real)))
                if i < k_min:
                    v_vec = pert[:, :, i].flatten("F")
                    v2 = float(np.vdot(v_vec, v_vec).real)
                    if v2 >= 1e-30:
                        g[i] = float(np.vdot(v_vec, J_sym @ v_vec).real / v2)

            # The suffix distinguishes the two solutions in the saved archive.
            results[case_label].update({
                "t_" + name: time,
                "e_H_" + name: error,
                "erho_H_" + name: rho_error,
                "ent_" + name: entropy,
                "min_rho_" + name: min_rho,
                "min_p_" + name: min_p,
                "lambda_max_J_" + name: lambda_max_J,
                "lambda_max_J_sym_" + name: lambda_max_J_sym,
                "g_" + name: g,
            })
        del pert, pert_qsol, base_qsol, q0, pert0
        gc.collect()

    save_results_compressed(results, datafile)

if plot_solution not in ("baseflow", "perturbed", "both"):
    raise ValueError('plot_solution must be "baseflow", "perturbed", or "both"')
plot_solutions = ("baseflow", "perturbed") if plot_solution == "both" else (plot_solution,)
plot_results = {}
run_keys = ("t", "e_H", "erho_H", "ent", "min_rho", "min_p",
            "lambda_max_J", "lambda_max_J_sym", "g")
for solution in plot_solutions:
    plot_results[solution] = {}
    for case_label, data in results.items():
        view = data.copy()
        for key in run_keys:
            suffixed_key = key + "_" + solution
            if suffixed_key in data:
                view[key] = data[suffixed_key]
            elif solution == "baseflow" and key in data:
                view[key] = data[key]  # Archives produced before dual-run tracking.
            else:
                raise ValueError(
                    f"Archive has no {solution} {key} data for {case_label}; "
                    "rerun with load_from_npz=False to calculate both solutions."
                )
        plot_results[solution][case_label] = view

# Perturbation norms compare both runs, so each is plotted only once.
solution = plot_solutions[0]
if plot_options["vH"]["enabled"]:
    # ---- Plot 1: H-norm of perturbation v(t)
    plt.figure(figsize=figure_size)
    for case_label, data in iter_cases(plot_results[solution]):
        plt.semilogy(
            *plot_samples(data["t"][:data["tmax_idx"]], data["v_H"]),
            color=colors[case_label],
            linestyle=linestyles[case_label],
            label=legend_labels[case_label],
            linewidth=1.8,
            zorder=zorders[case_label],
        )


    # Floquet modal growth predictions (dashed, same color)
    for case_label, data in iter_cases(plot_results[solution]):
        t = data["t"][:data["tmax_idx"]]

        if plot_floquet:
            y_pred0 = data["pred0"][:data["tmax_idx"]]
            mask0 = np.isfinite(y_pred0)
            plt.semilogy(
                *plot_samples(t[mask0], y_pred0[mask0]),
                color=colors[case_label],
                linestyle="--",
                linewidth=1.2,
                zorder=zorders[case_label],
            )


    plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
    plt.ylabel(r"$\| \boldsymbol{v} \|_{\mathsf{H}}$", fontsize=ylabel_fontsize, labelpad=22, rotation=0)
    plt.tick_params(axis="both", labelsize=tick_fontsize)
    if plot_legends:
        plt.legend(fontsize=12, loc="best")
    plt.grid(True, alpha=0.3)
    plt.xlim(plot_xmin, plot_xmax)
    plt.ylim(bottom=plot_options["vH"]["ymin"], top=plot_options["vH"]["ymax"])
    plt.gca().set_position(axes_position)
    if savefile is not None:
        plt.savefig(savefile + "_vH.pdf", format="pdf")


if plot_options["vrhoH"]["enabled"]:
    # ---- Plot 1.1: H-norm of perturbation v_rho(t)
    plt.figure(figsize=figure_size)
    for case_label, data in iter_cases(plot_results[solution]):
        plt.semilogy(
            *plot_samples(data["t"][:data["tmax_idx"]], data["vrho_H"]),
            color=colors[case_label],
            linestyle=linestyles[case_label],
            label=legend_labels[case_label],
            linewidth=1.8,
            zorder=zorders[case_label],
        )
    plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
    plt.ylabel(r"$\| \boldsymbol{\rho}_1 \|_{\mathsf{H}}$", fontsize=ylabel_fontsize, labelpad=0, rotation=90)
    plt.tick_params(axis="both", labelsize=tick_fontsize)
    if plot_legends:
        plt.legend(fontsize=12, loc="best")
    plt.grid(True, alpha=0.3)
    plt.xlim(plot_xmin, plot_xmax)
    plt.ylim(bottom=plot_options["vrhoH"]["ymin"], top=plot_options["vrhoH"]["ymax"])
    plt.gca().set_position(axes_position)
    if savefile is not None:
        plt.savefig(savefile + "_vrhoH.pdf", format="pdf")


if plot_options["vrhouH"]["enabled"]:
    # ---- Plot 1.2: H-norm of perturbation v_rhou(t)
    plt.figure(figsize=figure_size)
    for case_label, data in iter_cases(plot_results[solution]):
        plt.semilogy(
            *plot_samples(data["t"][:data["tmax_idx"]], data["vrhou_H"]),
            color=colors[case_label],
            linestyle=linestyles[case_label],
            label=legend_labels[case_label],
            linewidth=1.8,
            zorder=zorders[case_label],
        )
    plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
    plt.ylabel(r"$\| \boldsymbol{v}_{\rho u} \|_{\mathsf{H}}$", fontsize=ylabel_fontsize, labelpad=22, rotation=0)
    plt.tick_params(axis="both", labelsize=tick_fontsize)
    if plot_legends:
        plt.legend(fontsize=12, loc="best")
    plt.grid(True, alpha=0.3)
    plt.xlim(plot_xmin, plot_xmax)
    plt.ylim(bottom=plot_options["vrhouH"]["ymin"], top=plot_options["vrhouH"]["ymax"])
    plt.gca().set_position(axes_position)
    if savefile is not None:
        plt.savefig(savefile + "_vrhouH.pdf", format="pdf")


if plot_options["vuH"]["enabled"]:
    # ---- Plot 1.3: H-norm of perturbation v_u(t)
    plt.figure(figsize=figure_size)
    for case_label, data in iter_cases(plot_results[solution]):
        plt.semilogy(
            *plot_samples(data["t"][:data["tmax_idx"]], data["vu_H"]),
            color=colors[case_label],
            linestyle=linestyles[case_label],
            label=legend_labels[case_label],
            linewidth=1.8,
            zorder=zorders[case_label],
        )
    plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
    plt.ylabel(r"$\| \boldsymbol{v}_{u} \|_{\mathsf{H}}$", fontsize=ylabel_fontsize, labelpad=22, rotation=0)
    plt.tick_params(axis="both", labelsize=tick_fontsize)
    if plot_legends:
        plt.legend(fontsize=12, loc="best")
    plt.grid(True, alpha=0.3)
    plt.xlim(plot_xmin, plot_xmax)
    plt.ylim(bottom=plot_options["vuH"]["ymin"], top=plot_options["vuH"]["ymax"])
    plt.gca().set_position(axes_position)
    if savefile is not None:
        plt.savefig(savefile + "_vuH.pdf", format="pdf")


if plot_options["veH"]["enabled"]:
    # ---- Plot 1.4: H-norm of perturbation v_e(t)
    plt.figure(figsize=figure_size)
    for case_label, data in iter_cases(plot_results[solution]):
        plt.semilogy(
            *plot_samples(data["t"][:data["tmax_idx"]], data["ve_H"]),
            color=colors[case_label],
            linestyle=linestyles[case_label],
            label=legend_labels[case_label],
            linewidth=1.8,
            zorder=zorders[case_label],
        )
    plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
    plt.ylabel(r"$\| \boldsymbol{v}_{e} \|_{\mathsf{H}}$", fontsize=ylabel_fontsize, labelpad=22, rotation=0)
    plt.tick_params(axis="both", labelsize=tick_fontsize)
    if plot_legends:
        plt.legend(fontsize=12, loc="best")
    plt.grid(True, alpha=0.3)
    plt.xlim(plot_xmin, plot_xmax)
    plt.ylim(bottom=plot_options["veH"]["ymin"], top=plot_options["veH"]["ymax"])
    plt.gca().set_position(axes_position)
    if savefile is not None:
        plt.savefig(savefile + "_veH.pdf", format="pdf")


if plot_options["vpH"]["enabled"]:
    # ---- Plot 1.5: H-norm of perturbation v_p(t)
    plt.figure(figsize=figure_size)
    for case_label, data in iter_cases(plot_results[solution]):
        plt.semilogy(
            *plot_samples(data["t"][:data["tmax_idx"]], data["vp_H"]),
            color=colors[case_label],
            linestyle=linestyles[case_label],
            label=legend_labels[case_label],
            linewidth=1.8,
            zorder=zorders[case_label],
        )
    plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
    plt.ylabel(r"$\| \boldsymbol{v}_{p} \|_{\mathsf{H}}$", fontsize=ylabel_fontsize, labelpad=22, rotation=0)
    plt.tick_params(axis="both", labelsize=tick_fontsize)
    if plot_legends:
        plt.legend(fontsize=12, loc="best")
    plt.grid(True, alpha=0.3)
    plt.xlim(plot_xmin, plot_xmax)
    plt.ylim(bottom=plot_options["vpH"]["ymin"], top=plot_options["vpH"]["ymax"])
    plt.gca().set_position(axes_position)
    if savefile is not None:
        plt.savefig(savefile + "_vpH.pdf", format="pdf")


if plot_options["acousticH"]["enabled"]:
    # The acoustic norm describes the difference between the two runs.
    plt.figure(figsize=figure_size)
    for case_label, data in iter_cases(plot_results[solution]):
        if "acoustic_H" not in data:
            raise ValueError(
                f"Archive has no acoustic norm for {case_label}; rerun with "
                "load_from_npz=False, or disable the acousticH plot."
            )
        plt.semilogy(
            *plot_samples(data["t"][:data["tmax_idx"]], data["acoustic_H"]),
            color=colors[case_label],
            linestyle=linestyles[case_label],
            label=legend_labels[case_label],
            linewidth=1.8,
            zorder=zorders[case_label],
        )
    plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
    plt.ylabel(r"$\|\boldsymbol{q}_1\|_{\mathrm{ac},\mathsf{H}}$", fontsize=ylabel_fontsize, labelpad=0)
    plt.tick_params(axis="both", labelsize=tick_fontsize)
    if plot_legends:
        plt.legend(fontsize=12, loc="best")
    plt.grid(True, alpha=0.3)
    plt.xlim(plot_xmin, plot_xmax)
    plt.ylim(bottom=plot_options["acousticH"]["ymin"], top=plot_options["acousticH"]["ymax"])
    plt.gca().set_position(axes_position)
    if savefile is not None:
        plt.savefig(savefile + "_acousticH.pdf", format="pdf")


for solution in plot_solutions:
    if plot_options["eH"]["enabled"]:
        # ---- Plot 2: H-norm of the selected solution error e(t)
        plt.figure(figsize=figure_size)
        for case_label, data in iter_cases(plot_results[solution]):
            plt.semilogy(
                *plot_samples(data["t"], data["e_H"]),
                color=colors[case_label],
                linestyle=linestyles[case_label],
                label=legend_labels[case_label],
                linewidth=1.8,
                zorder=zorders[case_label],
            )

        plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
        plt.ylabel(r"$\| \boldsymbol{\mathcal{E}} \|_{\mathsf{H}}$", fontsize=ylabel_fontsize, labelpad=22, rotation=0)
        plt.tick_params(axis="both", labelsize=tick_fontsize)
        if plot_legends:
            plt.legend(fontsize=12, loc="best")
        plt.grid(True, alpha=0.3)
        plt.xlim(plot_xmin, plot_xmax)
        plt.ylim(bottom=plot_options["eH"]["ymin"], top=plot_options["eH"]["ymax"])
        plt.gca().set_position(axes_position)
        if savefile is not None:
            plt.savefig(savefile + "_eH_" + solution + ".pdf", format="pdf")


for solution in plot_solutions:
    if plot_options["erhoH"]["enabled"]:
        # ---- Plot 2.1: H-norm of the selected density error e_\rho(t)
        plt.figure(figsize=figure_size)
        for case_label, data in iter_cases(plot_results[solution]):
            plt.semilogy(
                *plot_samples(data["t"], data["erho_H"]),
                color=colors[case_label],
                linestyle=linestyles[case_label],
                label=legend_labels[case_label],
                linewidth=1.8,
                zorder=zorders[case_label],
            )

        plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
        plt.ylabel(r"$\| \boldsymbol{\mathcal{E}}_{\rho} \|_{\mathsf{H}}$", fontsize=ylabel_fontsize, labelpad=4, rotation=90)
        plt.tick_params(axis="both", labelsize=tick_fontsize)
        if plot_legends:
            plt.legend(fontsize=12, loc="best")
        plt.grid(True, alpha=0.3)
        plt.xlim(plot_xmin, plot_xmax)
        plt.ylim(bottom=plot_options["erhoH"]["ymin"], top=plot_options["erhoH"]["ymax"])
        plt.gca().set_position(axes_position)
        if savefile is not None:
            plt.savefig(savefile + "_erhoH_" + solution + ".pdf", format="pdf")


for solution in plot_solutions:
    if plot_options["ent"]["enabled"]:
        # ---- Plot 2.2: H-sum of the selected solution entropy S(t)
        plt.figure(figsize=figure_size)
        for case_label, data in iter_cases(plot_results[solution]):
            plt.semilogy(
                *plot_samples(data["t"], -data["ent"]),  # take magnitude (since values are negative)
                color=colors[case_label],
                linestyle=linestyles[case_label],
                label=legend_labels[case_label],
                linewidth=1.8,
                zorder=zorders[case_label],
            )

        # Invert the y-axis so larger negative values are lower
        plt.gca().invert_yaxis()

        plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
        plt.ylabel(r"$\mathcal{S}_h$", fontsize=ylabel_fontsize, labelpad=22, rotation=0)

        # Optional: relabel ticks to show negative values instead of positive magnitudes
        from matplotlib.ticker import FuncFormatter
        plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{-y:.2e}"))

        plt.tick_params(axis="both", labelsize=tick_fontsize)
        if plot_legends:
            plt.legend(fontsize=12, loc="best")
        plt.grid(True, alpha=0.3)
        plt.xlim(plot_xmin, plot_xmax)
        plt.ylim(bottom=plot_options["ent"]["ymin"], top=plot_options["ent"]["ymax"])
        plt.gca().set_position(axes_position)

        if savefile is not None:
            plt.savefig(savefile + "_ent_" + solution + ".pdf", format="pdf")


for solution in plot_solutions:
    if plot_options["lambdaJ"]["enabled"]:
        # ---- Plot 3: lambda_max(J) over time
        plt.figure(figsize=figure_size)
        for case_label, data in iter_cases(plot_results[solution]):
                y = data["lambda_max_J"]
                x = data["t"]
                mask = np.isfinite(y)
                plt.semilogy(
                    *plot_samples(x[mask], y[mask]),
                    color=colors[case_label],
                    linestyle=linestyles[case_label],
                    label=legend_labels[case_label],
                    linewidth=1.8,
                    zorder=zorders[case_label],
                )
        plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
        plt.ylabel(r"$\max \Re(\lambda(\mathsf{J}))$", fontsize=ylabel_fontsize)
        #plt.ylim(ymin=1e-3)
        plt.tick_params(axis="both", labelsize=tick_fontsize)
        if plot_legends:
            plt.legend(fontsize=12, loc="best")
        plt.grid(True, alpha=0.3)
        plt.xlim(plot_xmin, plot_xmax)
        plt.ylim(bottom=plot_options["lambdaJ"]["ymin"], top=plot_options["lambdaJ"]["ymax"])
        plt.gca().set_position(axes_position)
        if savefile is not None:
            plt.savefig(savefile + "_lambdaJ_" + solution + ".pdf", format="pdf")


for solution in plot_solutions:
    if plot_options["lambdaJsym"]["enabled"]:
        # ---- Plot 4: lambda_max(J_sym) over time
        plt.figure(figsize=figure_size)
        for case_label, data in iter_cases(plot_results[solution]):
                y = data["lambda_max_J_sym"]
                x = data["t"]
                mask = np.isfinite(y)
                plt.semilogy(
                    *plot_samples(x[mask], y[mask]),
                    color=colors[case_label],
                    linestyle=linestyles[case_label],
                    label=legend_labels[case_label],
                    linewidth=1.8,
                    zorder=zorders[case_label],
                )
        plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
        plt.ylabel(r"$\max \lambda \left(\tfrac{1}{2}(\mathsf{J}+\mathsf{J}^\mathsf{T})\right)$", fontsize=ylabel_fontsize)
        plt.tick_params(axis="both", labelsize=tick_fontsize)
        if plot_legends:
            plt.legend(fontsize=12, loc="best")
        plt.grid(True, alpha=0.3)
        plt.xlim(plot_xmin, plot_xmax)
        plt.ylim(bottom=plot_options["lambdaJsym"]["ymin"], top=plot_options["lambdaJsym"]["ymax"])
        plt.gca().set_position(axes_position)
        if savefile is not None:
            plt.savefig(savefile + "_lambdaJsym_" + solution + ".pdf", format="pdf")


for solution in plot_solutions:
    if plot_options["g"]["enabled"]:
        # ---- Plot 5: local growth rate g(t) of v along J_sym
        plt.figure(figsize=figure_size)
        for case_label, data in iter_cases(plot_results[solution]):
                y = data["g"]
                x = data["t"][:data["tmax_idx"]]
                mask = np.isfinite(y)
                plt.plot(
                    *plot_samples(x[mask], y[mask]),
                    color=colors[case_label],
                    linestyle=linestyles[case_label],
                    label=legend_labels[case_label],
                    linewidth=1.8,
                    zorder=zorders[case_label],
                )
        plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
        plt.ylabel(r"$\frac{\boldsymbol{v}^{\mathsf{T}} \mathsf{J}_{\mathrm{sym}}\boldsymbol{v}}{\boldsymbol{v}^{\mathsf{T}}\boldsymbol{v}}$", fontsize=ylabel_fontsize)
        plt.yscale("symlog", linthresh=1e-2)
        # Reduce the number of logarithmic tick labels on both sides of zero.
        plt.gca().yaxis.get_major_locator().set_params(numticks=8)
        plt.tick_params(axis="both", labelsize=tick_fontsize)
        if plot_legends:
            plt.legend(fontsize=12, loc="best")
        plt.grid(True, alpha=0.3)
        plt.xlim(plot_xmin, plot_xmax)
        plt.ylim(bottom=plot_options["g"]["ymin"], top=plot_options["g"]["ymax"])
        plt.gca().set_position(axes_position)
        if savefile is not None:
            plt.savefig(savefile + "_g_" + solution + ".pdf", format="pdf")


for solution in plot_solutions:
    if plot_options["minrho"]["enabled"]:
        # ---- Plot 6: min(u(x,t)) over space
        plt.figure(figsize=figure_size)
        for case_label, data in iter_cases(plot_results[solution]):
            plt.plot(
                *plot_samples(data["t"][:len(data["min_rho"])], data["min_rho"]),
                color=colors[case_label],
                linestyle=linestyles[case_label],
                label=legend_labels[case_label],
                linewidth=1.8,
                zorder=zorders[case_label],
            )
        plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
        plt.ylabel(r"$\min \boldsymbol{\rho}_0$", fontsize=ylabel_fontsize)
        plt.yscale("symlog", linthresh=1e-5)
        plt.tick_params(axis="both", labelsize=tick_fontsize)
        if plot_legends:
            plt.legend(fontsize=12, loc="best")
        plt.grid(True, alpha=0.3)
        plt.xlim(plot_xmin, plot_xmax)
        plt.ylim(bottom=plot_options["minrho"]["ymin"], top=plot_options["minrho"]["ymax"])
        plt.gca().set_position(axes_position)
        if savefile is not None:
            plt.savefig(savefile + "_minu_" + solution + ".pdf", format="pdf")



for solution in plot_solutions:
    if plot_options["minp"]["enabled"]:
        # ---- Plot 7: min(p(x,t)) over space
        plt.figure(figsize=figure_size)
        for case_label, data in plot_results[solution].items():
            plt.plot(
                *plot_samples(data["t"][:len(data["min_p"])], data["min_p"]),
                color=colors[case_label],
                linestyle=linestyles[case_label],
                label=legend_labels[case_label],
                linewidth=1.8,
            )
        plt.xlabel(r"$t$", fontsize=xlabel_fontsize, labelpad=-5)
        plt.ylabel(r"$\min \boldsymbol{p}$", fontsize=ylabel_fontsize)
        plt.yscale("symlog", linthresh=1e-5)
        plt.tick_params(axis="both", labelsize=tick_fontsize)
        if plot_legends:
            plt.legend(fontsize=12, loc="best")
        plt.grid(True, alpha=0.3)
        plt.xlim(plot_xmin, plot_xmax)
        plt.ylim(bottom=plot_options["minp"]["ymin"], top=plot_options["minp"]["ymax"])
        plt.gca().set_position(axes_position)
        if savefile is not None:
            plt.savefig(savefile + "_minp_" + solution + ".pdf", format="pdf")


if separate_legend:
    # Build the legend from the available cases so it works with any plot selection.
    legend_cases = [case_label for case_label, _ in iter_cases(results)]
    if legend_cases:
        handles = [
            Line2D([], [], color=colors[case_label],
                   linestyle=linestyles[case_label], linewidth=1.8)
            for case_label in legend_cases
        ]
        labels = [legend_labels[case_label] for case_label in legend_cases]
        # Hidden axes keep the legend figure visible in Jupyter and VS Code.
        legend_fig, legend_axis = plt.subplots(figsize=(1, 1))
        legend_axis.set_axis_off()
        legend = legend_fig.legend(handles, labels, loc="center", ncol=len(labels), fontsize=12)
        legend_fig.canvas.draw()
        bounds = legend.get_window_extent().transformed(legend_fig.dpi_scale_trans.inverted())
        legend_fig.set_size_inches(bounds.width + 0.2, bounds.height + 0.2)
        if savefile is not None:
            legend_fig.savefig(savefile + "_legend.pdf", bbox_inches="tight")

plt.show()

# Minimal summary for quick comparison, in the same order as the plots.
for solution in plot_solutions:
    print(f"\nSummary ({solution}):")
    for case_label, data in plot_results[solution].items():
        lamJ_max = float(np.nanmax(data["lambda_max_J"]))
        lamJsym_max = float(np.nanmax(data["lambda_max_J_sym"]))
        print(
            f"  {case_label}: max Re(lambda(J))={lamJ_max:.6g}, "
            f"max eig(J_sym)={lamJsym_max:.6g}"
        )
