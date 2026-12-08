"""Compare frozen Euler eigenvalues and Floquet exponents on three grids.

These analysis grids are independent of the nonlinear simulation grid in
1DEuler_FloquetPerturbationGrowth.py. No perturbation-growth simulations run here.
"""

import numpy as np
import matplotlib.pyplot as plt

from Floquet_Analysis import baseflow_u, operator_L_from_u, run_floquet
from Source.DiffEq.Quasi1dEuler import Quasi1dEuler
from Source.Solvers.PdeSolverSbp import PdeSolverSbp

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "sans-serif",
    "text.latex.preamble": r"\usepackage{amsmath}",
})


# The shifted density wave travels at u0=0.1 on [-1, 1], giving a period of 20.
test_case = "density_wave_skew_shift"
floquet_period = 20.0
floquet_steps = 5000
use_exact_sol = True

# Each pair is (number of elements, nodes per element). Vary either entry to
# compare grids; these settings do not change the perturbation-growth driver.
resolutions = ((1, 39), (1, 59), (1, 99))
if len(resolutions) != 3:
    raise ValueError("Configure exactly three (nelem, nen) pairs.")
# Use the requested grids before the solver replaces nen=0 with an automatic count.
# Double LaTeX braces in f-strings so they remain literal braces in the labels.
if len({nelem for nelem, nen in resolutions}) == 1:
    resolution_labels = [rf"$N_\mathrm{{n}}={nen}$" for nelem, nen in resolutions]
elif len({nen for nelem, nen in resolutions}) == 1:
    resolution_labels = [rf"$N_\mathrm{{e}}={nelem}$" for nelem, nen in resolutions]
else:
    resolution_labels = [rf"$N_\mathrm{{e}}={nelem},\,N_\mathrm{{n}}={nen}$" for nelem, nen in resolutions]
disc_nodes = "circulant"
p = 8
had_flux = "chandrashekar_corrected"  # 'central', 'geometric', 'logarithmic', 'chandrashekar'
savefile = None  # None to skip saving figures.

symmetric_x_axes = True  # Center zero on both spectral plots when True.

settings = {
    "metric_method": "exact",
    "use_optz_metrics": False,
}
surf_diss = {
    "diss_type": "nd",
    "jac_type": "matmat",
    "average": "none",
    "entropy_fix": True,
    "P_derigs": True,
    "A_derigs": True,
}
vol_diss = {
    "diss_type": "nd",
    "use_H": False,
    "bdy_fix": False,
    "jac_type": "scalar",
    "s": p,
    "coeff": 3.125 / 5 ** (int(p / 2) + 1),
    "beta": 4,
    "fluxvec": "lf",
    "eps_type": 2,
    "D_type": "sbp",
}

print(f"Floquet analysis for {disc_nodes} p={p} operators and {had_flux} flux.")
# Retain each solver and its spectra for inspection in the interactive window.
results = []
for nelem, nen in resolutions:
    print(f"\nFloquet analysis: nelem={nelem}, nen={nen}")
    diffeq = Quasi1dEuler(
        [287, 1.4], "density_wave", test_case, "constant", "periodic",
        nondimensionalize=False,
    )
    solver = PdeSolverSbp(
        diffeq, settings,
        "rk4", 0.001, floquet_period,
        p, "had", surf_diss, vol_diss, had_flux,
        nelem, nen, disc_nodes,
        "periodic", -1.0, 1.0, None,
        print_progress=False,
    )
    solver.keep_all_ts = False
    solver.tm_print_nothing = True

    # Floquet time resolution is controlled by floquet_steps. With the exact
    # baseflow, the solver's time-marching method and dt are not used here.
    floquet = run_floquet(
        T=floquet_period, solver=solver, K=floquet_steps,
        use_H=True, use_exact_sol=use_exact_sol,
    )
    frozen_operator = operator_L_from_u(
        baseflow_u(0.0, solver, use_exact_sol=use_exact_sol), solver,
    )
    eigenvalues = np.linalg.eigvals(frozen_operator)
    # Cast to complex so negative real multipliers use the principal-log branch.
    exponents = np.log(floquet["rho"].astype(complex)) / floquet_period
    results.append({
        "solver": solver,
        "floquet": floquet,
        "eigenvalues": eigenvalues,
        "exponents": exponents,
    })
    print(f"N={solver.nn}: max Re(lambda)={np.max(eigenvalues.real):.8e}, "
          f"max Re(mu)={np.max(exponents.real):.8e}")


# Match LCE_Floquet.py: coarse red +, intermediate orange x, fine blue circles.
# Draw the finest grid first so the coarser symbols remain visible on top.
colors = ("tab:red", "tab:orange", "tab:blue")
markers = ("+", "x", "o")
fig_eigenvalues, axis = plt.subplots(figsize=(4.5, 4))
for index in (2, 1, 0):
    case = results[index]
    eigenvalues = case["eigenvalues"]
    axis.scatter(eigenvalues.real, eigenvalues.imag, s=20,
                 color=colors[index], marker=markers[index],
                 label=resolution_labels[index])
axis.set_xlabel(r"$\Re{(\lambda)}$", fontsize=14)
axis.set_ylabel(r"$\Im{(\lambda)}$", fontsize=14)
axis.tick_params(axis="both", labelsize=14)
handles, labels = axis.get_legend_handles_labels()
axis.legend(handles[::-1], labels[::-1], fontsize=14, loc="lower left")
if symmetric_x_axes:
    # Preserve the automatic margin while giving both sides the same extent.
    x_bound = max(abs(value) for value in axis.get_xlim())
    axis.set_xlim(-x_bound, x_bound)
fig_eigenvalues.tight_layout()
#if savefile is not None:
#    fig_eigenvalues.savefig(savefile + "_eigvals.pdf")

fig_exponents, axis = plt.subplots(figsize=(4.75, 4))
for index in (2, 1, 0):
    case = results[index]
    exponents = case["exponents"]
    axis.scatter(exponents.real, exponents.imag, s=20,
                 color=colors[index], marker=markers[index],
                 label=resolution_labels[index])
axis.set_xlabel(r"$\Re{(\mu)}$", fontsize=14)
# Retain the inward label placement used by the original Euler spectra plot.
axis.set_ylabel(r"$\Im{(\mu)}$", fontsize=14, labelpad=-8)
axis.tick_params(axis="both", labelsize=14)
axis.ticklabel_format(axis="x", style="sci", scilimits=(-4, 4))
axis.xaxis.get_offset_text().set_fontsize(14)
frequency_limit = np.pi / floquet_period
axis.set_ylim(-1.05 * frequency_limit, 1.05 * frequency_limit)
axis.set_yticks(frequency_limit * np.array([-1, -0.5, 0, 0.5, 1]))
axis.set_yticklabels([r"$-\pi/T$", r"$-\pi/(2T)$", r"$0$",
                      r"$\pi/(2T)$", r"$\pi/T$"])
handles, labels = axis.get_legend_handles_labels()
axis.legend(handles[::-1], labels[::-1], fontsize=14, loc="lower left")
axis.xaxis.get_offset_text().set_fontsize(14)
if symmetric_x_axes:
    x_bound = max(abs(value) for value in axis.get_xlim())
    axis.set_xlim(-x_bound, x_bound)
fig_exponents.tight_layout()
if savefile is not None:
    fig_exponents.savefig(savefile + "_floquet_exponents.pdf")

plt.show()
