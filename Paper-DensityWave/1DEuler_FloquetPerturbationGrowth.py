"""
Floquet-mode perturbation growth for the 1D Euler shifted density wave.

The driver constructs real perturbations from the leading unstable Floquet
mode families, then compares unperturbed and perturbed nonlinear solves with
Floquet growth predictions. Three-grid spectra plots are in 1DEuler_Floquet.py.
"""

import os
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig

import Floquet_Analysis  # noqa: F401  # Extends sys.path for Source.*
from Floquet_Analysis import run_floquet
from Source.DiffEq.Quasi1dEuler import Quasi1dEuler
from Source.Solvers.PdeSolverSbp import PdeSolverSbp

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "sans-serif",
    "text.latex.preamble": r"\usepackage{amsmath,bm}",
})


# ---------------------------------------------------------------------------
# User-editable configuration
# ---------------------------------------------------------------------------

test_case = "density_wave_skew_shift"

# The density wave travels at u0=0.1 on [-1, 1], so its period is 20.
floquet_period = 20.0
floquet_steps = 2000
unstable_growth_tol = 1.0e-5
conjugate_pair_rtol = 1.0e-8
n_mode_families_to_plot = 1

# Use fixed-step time marching so both nonlinear simulations save the same times.
tm_method = 'rk4' #"rk8_verner"
dt = 0.001
tf = 1500.0
n_saved_frames = 2000

# Spatial discretization and the single, easily changed Hadamard flux.
disc_nodes = "circulant"
p = 8
nelem = 1
nen = 39
had_flux = "chandrashekar"

# Scale the real Floquet perturbation in the full conservative H norm.
relative_perturbation_h_norm = 1.0e-10
# When True, override that value using the dominant Floquet family's projection
# of the initial condition, preserving its sign/phase and measuring its H norm.
use_projected_perturbation_h_norm = False

# Select density only, or all three conservative variables, for the plots.
plot_component = "density"  # "density" or "full"
separate_legend = True
plot_sqrt_acoustic_energy = True  # Plot the square root of the quadratic energy.
error_from_perturbed_run = True  # False compares the baseflow run with the exact solution.
if plot_component not in ("density", "full"):
    raise ValueError("plot_component must be 'density' or 'full'.")

# Set to a path prefix to save PDF figures, for example
# "1DEuler_FloquetPerturbationGrowth_ranocha".
savefile = None

settings = {
    "metric_method": "exact",
    "use_optz_metrics": False,
}
# set the interface dissipation
surf_diss = {'diss_type':'nd', #'ent' or 'nd, 
            'jac_type':'matmat', 
            'average':'none', 
            'entropy_fix':True, 
            'P_derigs':True, 
            'A_derigs':True}
# set the volume dissipation
vol_diss = {
    "diss_type": "nd", # 'dcp' or 'entdcp'
    "use_H": False,
    "bdy_fix": True,
    "jac_type": "matrix",
    "s": int(p / 2) + 1,
    "coeff": 3.125 / 5 ** (int(p / 2) + 1),
}


def linearized_perturbation_fields(delta_q, base_q, gamma):
    """Return conservative and linearized primitive perturbation fields."""
    delta_rho = delta_q[0::3]
    delta_momentum = delta_q[1::3]
    delta_energy = delta_q[2::3]

    base_rho = base_q[0::3]
    base_velocity = base_q[1::3] / base_rho

    # These are the exact differentials of u=m/rho and
    # p=(gamma-1)*(E-m^2/(2*rho)) at the supplied base state.
    delta_velocity = (
        delta_momentum - base_velocity * delta_rho
    ) / base_rho
    delta_pressure = (gamma - 1.0) * (
        delta_energy
        - base_velocity * delta_momentum
        + 0.5 * base_velocity**2 * delta_rho
    )

    return {
        "rho": delta_rho,
        "momentum": delta_momentum,
        "energy": delta_energy,
        "velocity": delta_velocity,
        "pressure": delta_pressure,
    }


def scalar_h_norm(solver, field):
    """Apply the scalar SBP H norm to one field at one or more times."""
    squared_norm = solver.energy(field, neq=1)
    return np.sqrt(np.maximum(squared_norm, 0.0))


def build_unstable_mode_families(
    multipliers,
    eigenvectors,
    growth_rates,
    solver,
):
    """Pair unstable conjugate modes and construct real H-normalized modes."""
    unstable_indices = np.flatnonzero(growth_rates > unstable_growth_tol)
    unstable_indices = unstable_indices[
        np.argsort(-growth_rates[unstable_indices])
    ]

    if unstable_indices.size == 0:
        leading_idx = int(np.argmax(growth_rates))
        warnings.warn(
            "No unstable Floquet multipliers were found above the growth "
            f"tolerance {unstable_growth_tol:.1e}. Continuing with the mode "
            f"of largest growth rate {growth_rates[leading_idx]:.6e} "
            f"(index {leading_idx}).",
            RuntimeWarning,
            stacklevel=2,
        )
        unstable_indices = np.array([leading_idx], dtype=int)

    used_indices = set()
    families = []
    for idx in unstable_indices:
        idx = int(idx)
        if idx in used_indices:
            continue

        multiplier = multipliers[idx]
        multiplier_scale = max(1.0, abs(multiplier))
        pair_idx = None
        pair_residual = 0.0

        # A real monodromy matrix must have conjugate multiplier pairs.
        if abs(multiplier.imag) > conjugate_pair_rtol * multiplier_scale:
            candidates = [
                candidate
                for candidate in range(len(multipliers))
                if candidate != idx and candidate not in used_indices
            ]
            if not candidates:
                raise RuntimeError(
                    "Could not find a conjugate candidate for the unstable "
                    f"multiplier {multiplier}."
                )

            errors = np.array(
                [
                    abs(multipliers[candidate] - np.conj(multiplier))
                    for candidate in candidates
                ]
            )
            pair_idx = candidates[int(np.argmin(errors))]
            pair_residual = float(np.min(errors) / multiplier_scale)
            if pair_residual > conjugate_pair_rtol:
                raise RuntimeError(
                    "The closest conjugate multiplier differs by a relative "
                    f"residual of {pair_residual:.3e}, exceeding "
                    f"{conjugate_pair_rtol:.1e}."
                )
            used_indices.add(pair_idx)

        used_indices.add(idx)

        # Eigenvectors have arbitrary complex phase. Rotate the largest entry
        # onto the positive real axis before taking the real pair combination.
        complex_mode = eigenvectors[:, idx]
        pivot = int(np.argmax(np.abs(complex_mode)))
        complex_mode = complex_mode * np.exp(-1j * np.angle(complex_mode[pivot]))
        real_mode = complex_mode.real.reshape(solver.qshape, order="F")

        mode_h_norm = float(np.sqrt(solver.energy(real_mode)))
        if not np.isfinite(mode_h_norm) or mode_h_norm <= 1.0e-14:
            raise RuntimeError(
                f"Floquet mode {idx} has an invalid real H norm "
                f"{mode_h_norm:.3e}."
            )
        real_mode /= mode_h_norm

        families.append(
            {
                "index": idx,
                "pair_index": pair_idx,
                "multiplier": multiplier,
                "growth_rate": float(growth_rates[idx]),
                "frequency": float(
                    np.angle(multiplier) / floquet_period
                ),
                "pair_residual": pair_residual,
                "mode": real_mode,
            }
        )

    return families


def component_h_norms(solver, fields, delta_q):
    """Calculate the full and componentwise perturbation H norms."""
    norms = {
        "q": np.sqrt(np.maximum(solver.energy(delta_q), 0.0)),
    }
    for name, field in fields.items():
        norms[name] = scalar_h_norm(solver, field)
    return norms


def plot_perturbation_growth(
    solver,
    times,
    base_solution,
    delta_solution,
    reduced_energy,
    *,
    component="density",
    error_solution=None,
    growth_rate=None,
    stroboscopic_times=None,
    stroboscopic_norms=None,
    stroboscopic_reduced_energy=None,
    separate_legend=True,
    sqrt_acoustic_energy=False,
    savefile=None,
):
    """Plot baseflow norm, selected-run error, perturbation norm, and acoustic energy.

    component="density" selects rho; "full" uses (rho, rho*u, E).
    error_solution selects the run compared with the exact solution; None uses the baseflow.
    The acoustic energy always retains its velocity and pressure contributions.
    sqrt_acoustic_energy=True takes the square root of every acoustic-energy curve.
    """
    if component == "density":
        rows, neq, norm_key = slice(0, None, 3), 1, "rho"
        symbol = r"\bm{\rho}"
    elif component == "full":
        rows, neq, norm_key = slice(None), 3, "q"
        symbol = r"\bm{u}"
    else:
        raise ValueError("component must be 'density' or 'full'.")

    # Apply scalar H weights to density, and repeat them across the three
    # conservative variables for the full-state norm.
    base_norm = np.sqrt(np.maximum(solver.energy(base_solution[rows], neq=neq), 0.0))
    perturbation_norm = np.sqrt(np.maximum(solver.energy(delta_solution[rows], neq=neq), 0.0))
    if error_solution is None:
        error_solution = base_solution
    solution_error = np.empty(times.size)
    for frame, time in enumerate(times):
        # Compare the selected nonlinear run with the exact travelling wave.
        exact = solver.diffeq.exact_sol(time=time)
        error = error_solution[rows, :, frame] - exact[rows]
        solution_error[frame] = np.sqrt(max(float(solver.energy(error, neq=neq)), 0.0))

    # Apply the same power to measured energy, exponential predictions, and
    # monodromy markers. Its square root grows at the modal amplitude rate.
    acoustic_power = 0.5 if sqrt_acoustic_energy else 1.0
    acoustic_to_plot = reduced_energy ** acoustic_power
    acoustic_symbol = r"\|\bm{q}_1\|_{\mathrm{ac},\mathsf{H}}"
    acoustic_initial_symbol = r"\|\bm{q}_1(0)\|_{\mathrm{ac},\mathsf{H}}"
    acoustic_exponent = r"2(\max \Re(\mu))t"
    # Energy is the squared acoustic norm; its square root is the norm itself.
    if sqrt_acoustic_energy:
        acoustic_exponent = r"(\max \Re(\mu))t"
    else:
        acoustic_symbol += r"^2"
        acoustic_initial_symbol += r"^2"

    fig, axis = plt.subplots(figsize=(5, 4))
    # Zero initial error has no logarithm; masking leaves the exact zero intact.
    axis.set_yscale("log", nonpositive="mask")
    axis.plot(times, base_norm, color="tab:blue", linewidth=2, linestyle="--",
              label=rf"$\|{symbol}_0\|_{{\mathsf{{H}}}}$")
    axis.plot(times, perturbation_norm, color="tab:red", linewidth=2,
              label=rf"$\|{symbol}_1\|_{{\mathsf{{H}}}}$")
    axis.plot(times, acoustic_to_plot, color="tab:orange", linewidth=2,
              label=rf"${acoustic_symbol}$")

    # Fix the upper limit from the measured curves, including the solution error,
    # so exponential and monodromy predictions can extend beyond the plot.
    axis.update_datalim(np.column_stack((times, solution_error)))
    axis.set_ylim(bottom=0.5 * min(acoustic_to_plot[0], perturbation_norm[0]))

    # Dotted predictions use max Re(mu), with twice that rate for quadratic energy;
    # open circles show the monodromy prediction at complete periods.
    if growth_rate is not None:
        axis.plot(times, perturbation_norm[0] * np.exp(growth_rate * times),
                  color="tab:red", linestyle=":", linewidth=2,
                  label=rf"$\|{symbol}_1(0)\|_{{\mathsf{{H}}}} \, e^{{(\max \Re(\mu))t}}$")
        axis.plot(times, acoustic_to_plot[0] * np.exp(2.0 * acoustic_power * growth_rate * times),
                  color="tab:orange", linestyle=":", linewidth=2,
                  label=rf"${acoustic_initial_symbol} \, e^{{{acoustic_exponent}}}$")
    if stroboscopic_times is not None:
        axis.plot(stroboscopic_times, stroboscopic_norms[norm_key],
                  color="tab:red", linestyle="none", marker="o",
                  markersize=4, markerfacecolor="none")
        axis.plot(stroboscopic_times, stroboscopic_reduced_energy ** acoustic_power,
                  color="tab:orange", linestyle="none", marker="o",
                  markersize=4, markerfacecolor="none")

    # Draw the error last so it remains visible above the other curves and markers.
    if component == "density":
        axis.plot(times, solution_error, color="tab:green", linestyle="-.", linewidth=2,
                      label=r"$\|\bm{\mathcal{E}}_\rho\|_{\mathsf{H}}$")
    elif component == "full":
        axis.plot(times, solution_error, color="tab:green", linestyle="-.", linewidth=2,
                      label=r"$\|\bm{\mathcal{E}}\|_{\mathsf{H}}$")

    axis.set_xlabel(r"$t$", fontsize=15)
    axis.tick_params(axis="both", which="both", labelsize=13)
    axis.grid(True, which="both", alpha=0.3)
    if separate_legend:
        # Hidden axes keep legend-only figures visible in Jupyter/VS Code.
        handles, labels = axis.get_legend_handles_labels()
        legend_fig, legend_axis = plt.subplots(figsize=(1, 1))
        legend_axis.set_axis_off()
        legend = legend_fig.legend(handles, labels, loc="center", ncol=len(labels), fontsize=12)
        legend_fig.canvas.draw()
        bounds = legend.get_window_extent().transformed(legend_fig.dpi_scale_trans.inverted())
        legend_fig.set_size_inches(bounds.width + 0.2, bounds.height + 0.2)
        if savefile is not None:
            # Fixed names distinguish density and full-state legends across operators.
            legend_path = os.path.join(os.path.dirname(savefile),
                                       f"1DEuler_perturbation_{component}_legend.pdf")
            legend_fig.savefig(legend_path, bbox_inches="tight")
        plt.sca(axis)
    else:
        axis.legend(fontsize=12)
    fig.tight_layout()
    if savefile is not None:
        fig.savefig(savefile + f"_{component}_growth.pdf")
    return fig


"""Run the Floquet analysis, nonlinear solves, diagnostics, and plots."""
diffeq = Quasi1dEuler(
    [287, 1.4],
    "density_wave",
    test_case,
    "constant",
    "periodic",
    nondimensionalize=False,
)
solver = PdeSolverSbp(
    diffeq,
    settings,
    tm_method,
    dt,
    tf,
    p,
    "had",
    surf_diss,
    vol_diss,
    had_flux,
    nelem,
    nen,
    disc_nodes,
    "periodic",
    -1.0,
    1.0,
    ("time",),
    print_progress=True,
)
solver.tm_nframes = n_saved_frames

print("\nConfiguration")
print("-------------")
print(f"Test case: {test_case}")
print(f"Hadamard flux: {had_flux}")
print(
    f"Floquet period: {floquet_period:g}, "
    f"monodromy steps: {floquet_steps}"
)
print(f"Nonlinear method: {tm_method}, dt={dt:g}, tf={tf:g}")

# Compute one Floquet operator on the simulation grid for consistent mode
# seeding and growth predictions. Resolution-comparison plots run separately.
q0 = diffeq.set_q0()

floquet = run_floquet(
    T=floquet_period,
    solver=solver,
    K=floquet_steps,
    use_H=True,
    use_exact_sol=True,
)
monodromy = floquet["M"]

# Keep left and right eigenvectors aligned for the modal projection. Left
# eigenvectors are needed because the monodromy matrix need not be normal.
multipliers, eigenvectors_left, eigenvectors = eig(monodromy, left=True, right=True)
multiplier_magnitudes = np.maximum(np.abs(multipliers), 1.0e-300)
growth_rates = np.log(multiplier_magnitudes) / floquet_period

mode_families = build_unstable_mode_families(
    multipliers,
    eigenvectors,
    growth_rates,
    solver,
)
selected_families = mode_families[:n_mode_families_to_plot]
if len(selected_families) < n_mode_families_to_plot:
    print(
        f"WARNING: Requested {n_mode_families_to_plot} unstable mode "
        f"families, but only {len(selected_families)} were found."
    )

print("\nFloquet summary")
print("----------------")
print(
    "Maximum Floquet growth rate: "
    f"{np.max(growth_rates):.8e}"
)
print(
    f"Unstable Floquet families above {unstable_growth_tol:.1e}: "
    f"{len(mode_families)}"
)
print("\nSelected unstable Floquet mode families")
print("---------------------------------------")
for rank, family in enumerate(selected_families, start=1):
    pair_label = (
        "real"
        if family["pair_index"] is None
        else f"pair {family['index']}/{family['pair_index']}"
    )
    print(
        f"{rank}: rho={family['multiplier']:.10g}, "
        f"Re(mu)={family['growth_rate']:.8e}, "
        f"omega={family['frequency']:.8e}, "
        f"{pair_label}, "
        f"pair residual={family['pair_residual']:.3e}"
    )

# Display real Floquet mode profiles in the compact VCLCE mode-plot style.
x = diffeq.x_elem.flatten(order="F")
if plot_component == "density":
    mode_plot_labels = {"rho": r"$\phi_{\rho}$"}
else:
    mode_plot_labels = {"rho": r"$\phi_{\rho}$",
                        "momentum": r"$\phi_{\rho u}$", "energy": r"$\phi_E$"}
for rank, family in enumerate(selected_families, start=1):
    mode_fields = linearized_perturbation_fields(
        family["mode"],
        q0,
        diffeq.g,
    )
    # Normalize only the displayed profile; the real H-normalized perturbation
    # used by the nonlinear simulation is unchanged.
    display_norm = max(np.max(np.abs(mode_fields[name])) for name in mode_plot_labels)
    if display_norm == 0.0:
        display_norm = 1.0
    fig_mode, axis = plt.subplots(figsize=(5, 4))
    for name, label in mode_plot_labels.items():
        axis.plot(
            x,
            mode_fields[name].flatten(order="F") / display_norm,
            linewidth=2,
            label=label,
        )
    axis.set_xlabel(r"$x$", fontsize=15)
    axis.set_ylabel(r"$\boldsymbol{\phi}$", fontsize=15, rotation=0)
    axis.set_xlim(solver.mesh.xmin, solver.mesh.xmax)
    axis.set_ylim(-1.1, 1.1)
    axis.tick_params(axis="both", labelsize=13)
    axis.legend(fontsize=14, loc="upper left")
    fig_mode.tight_layout()
    if savefile is not None:
        fig_mode.savefig(savefile + f"_{plot_component}_mode{rank}.pdf")

# Scale the dominant real Floquet mode relative to the base-state H norm.
dominant_family = selected_families[0]
base_h_norm = float(np.sqrt(solver.energy(q0)))
if use_projected_perturbation_h_norm:
    # For each mode, c_i = (w_i^H q0)/(w_i^H v_i). Summing c_i v_i over a
    # conjugate family gives a real, phase-independent projection of q0.
    projection_indices = [dominant_family["index"]]
    if dominant_family["pair_index"] is not None:
        projection_indices.append(dominant_family["pair_index"])
    projected_initial = np.zeros(q0.size, dtype=complex)
    for index in projection_indices:
        left_mode = eigenvectors_left[:, index]
        right_mode = eigenvectors[:, index]
        overlap = np.vdot(left_mode, right_mode)
        if abs(overlap) <= np.finfo(float).eps:
            raise RuntimeError(
                f"Floquet mode {index} has a numerically singular left/right projection."
            )
        coefficient = np.vdot(left_mode, q0.flatten(order="F")) / overlap
        projected_initial += coefficient * right_mode
    projected_initial = projected_initial.real.reshape(solver.qshape, order="F")
    projected_h_norm = float(np.sqrt(solver.energy(projected_initial)))
    if not np.isfinite(projected_h_norm) or projected_h_norm == 0.0:
        raise RuntimeError("The dominant Floquet family has no finite, nonzero initial-condition projection.")
    relative_perturbation_h_norm = projected_h_norm / base_h_norm
    print(
        "\nUsing projected initial-condition relative H norm: "
        f"{relative_perturbation_h_norm:.8e}"
    )
    # Use the projection itself. Replacing it with a normalized real part of
    # the eigenvector would discard its sign and its conjugate-pair phase.
    perturbation0 = np.copy(projected_initial)
else:
    perturbation0 = (
        relative_perturbation_h_norm
        * base_h_norm
        * dominant_family["mode"]
    )
perturbation_h_norm = float(np.sqrt(solver.energy(perturbation0)))
measured_relative_norm = perturbation_h_norm / base_h_norm

if not np.isrealobj(perturbation0):
    raise RuntimeError("The Floquet perturbation is not real.")
if not np.isclose(
    measured_relative_norm,
    relative_perturbation_h_norm,
    rtol=1.0e-12,
    atol=0.0,
):
    raise RuntimeError(
        "The initial perturbation has relative H norm "
        f"{measured_relative_norm:.16e}, expected "
        f"{relative_perturbation_h_norm:.16e}."
    )
print(
    "\nInitial perturbation relative H norm: "
    f"{measured_relative_norm:.8e}"
)

# Adding a tiny mode to a much larger state rounds its components. Report the
# perturbation actually represented by the two floating-point initial states.
perturbed_initial_condition = q0 + perturbation0
represented_perturbation0 = perturbed_initial_condition - q0
represented_h_norm = float(np.sqrt(solver.energy(represented_perturbation0)))
if not np.isfinite(represented_h_norm) or represented_h_norm == 0.0:
    raise RuntimeError("The perturbation is not representable when added to the initial state.")
addition_error_h_norm = float(np.sqrt(solver.energy(represented_perturbation0 - perturbation0)))
print(f"Represented initial relative H norm: {represented_h_norm / base_h_norm:.8e}")
print(f"Relative roundoff from adding the perturbation: {addition_error_h_norm / perturbation_h_norm:.8e}")

# Run the default initial condition first, then the perturbed condition.
print("\nRunning the default nonlinear initial condition...")
# Reuse exactly the initial state used for the modal projection.
solver.solve(q0=q0, t_final=tf)
base_solution = np.copy(solver.q_sol)
base_times = np.copy(solver.cons_obj[0])

print("\nRunning the Floquet-mode-perturbed initial condition...")
# An early stop in the first solve changes solver.t_final; request tf explicitly.
solver.solve(q0=perturbed_initial_condition, t_final=tf)
perturbed_solution = np.copy(solver.q_sol)
perturbed_times = np.copy(solver.cons_obj[0])

# An interrupted solve may return fewer saved frames. Compare only the common
# prefix, while still rejecting genuinely different spatial or time grids.
if base_solution.shape[:2] != perturbed_solution.shape[:2]:
    raise RuntimeError(
        "The base and perturbed solutions have different spatial shapes: "
        f"{base_solution.shape[:2]} and {perturbed_solution.shape[:2]}."
    )
common_frames = min(base_solution.shape[-1], perturbed_solution.shape[-1],
                    base_times.size, perturbed_times.size)
if common_frames == 0:
    raise RuntimeError("The nonlinear simulations have no common saved frames.")
matching_times = np.isclose(
    base_times[:common_frames],
    perturbed_times[:common_frames],
    rtol=0.0,
    atol=1.0e-14,
)
if not np.all(matching_times[:-1]):
    raise RuntimeError(
        "The base and perturbed rk8_verner time grids do not match."
    )
# The last frame of an interrupted solve may not yet have reached its target
# save time. Drop that frame rather than subtracting states at different times.
if not matching_times[-1]:
    common_frames -= 1
if common_frames == 0:
    raise RuntimeError("The nonlinear simulations have no matching saved times.")
if (common_frames < max(base_solution.shape[-1], perturbed_solution.shape[-1])
        or not np.isclose(base_times[common_frames - 1], tf, rtol=0.0, atol=1.0e-12)):
    print(
        f"\nUsing {common_frames} matching frames through "
        f"t={base_times[common_frames - 1]:.16g} (requested tf={tf:.16g})."
    )
base_solution = base_solution[:, :, :common_frames]
perturbed_solution = perturbed_solution[:, :, :common_frames]
base_times = base_times[:common_frames]
perturbed_times = perturbed_times[:common_frames]

base_density = base_solution[0::3]
base_pressure = diffeq.calc_p(base_solution)
if (
    not np.all(np.isfinite(base_density))
    or not np.all(np.isfinite(base_pressure))
    or np.min(base_density) <= 0.0
    or np.min(base_pressure) <= 0.0
):
    raise RuntimeError(
        "The nonlinear baseflow contains non-finite or non-positive "
        "density or pressure."
    )

delta_solution = perturbed_solution - base_solution
perturbation_fields = linearized_perturbation_fields(
    delta_solution,
    base_solution,
    diffeq.g,
)
measured_norms = component_h_norms(
    solver,
    perturbation_fields,
    delta_solution,
)

# Cross-check the solver's full conservative H norm against the sum of
# the three conservative-component H norms.
conservative_component_energy = (
    measured_norms["rho"] ** 2
    + measured_norms["momentum"] ** 2
    + measured_norms["energy"] ** 2
)
np.testing.assert_allclose(
    measured_norms["q"] ** 2,
    conservative_component_energy,
    rtol=2.0e-13,
    atol=1.0e-24,
)

# The acoustic energy integrand is already quadratic, so integrate it with
# the H weights rather than passing it to solver.energy and squaring again.
reduced_energy_density = (
    base_density * perturbation_fields["velocity"] ** 2
    + perturbation_fields["pressure"] ** 2
    / (diffeq.g * diffeq.p0)
)
reduced_energy = solver.conservation(
    reduced_energy_density,
    neq=1,
)
direct_reduced_energy = np.sum(
    solver.H_phys[:, :, None] * reduced_energy_density,
    axis=(0, 1),
)
np.testing.assert_allclose(
    reduced_energy,
    direct_reduced_energy,
    rtol=2.0e-14,
    atol=1.0e-30,
)
if (
    not np.all(np.isfinite(reduced_energy))
    or reduced_energy[0] <= 0.0
):
    raise RuntimeError("The acoustic perturbation energy is invalid.")

# Use the monodromy matrix itself for accurate predictions at complete
# periods. This preserves rotations within complex conjugate mode pairs.
stroboscopic_times = np.arange(
    0.0,
    base_times[-1] + 1.0e-12,
    floquet_period,
)
stroboscopic_norms = {
    name: [] for name in measured_norms
}
stroboscopic_reduced_energy = []
# Match the initial difference actually stored by the nonlinear solves, including
# roundoff from adding the mode, so the monodromy markers agree at t=0.
predicted_vector = delta_solution[:, :, 0].flatten(order="F")
base_density0 = q0[0::3]
for _ in stroboscopic_times:
    predicted_q = np.real_if_close(
        predicted_vector,
        tol=1000,
    ).real.reshape(solver.qshape, order="F")
    predicted_fields = linearized_perturbation_fields(
        predicted_q,
        q0,
        diffeq.g,
    )
    predicted_norms = component_h_norms(
        solver,
        predicted_fields,
        predicted_q,
    )
    for name in stroboscopic_norms:
        stroboscopic_norms[name].append(
            float(predicted_norms[name])
        )

    predicted_reduced_density = (
        base_density0 * predicted_fields["velocity"] ** 2
        + predicted_fields["pressure"] ** 2
        / (diffeq.g * diffeq.p0)
    )
    stroboscopic_reduced_energy.append(
        float(
            solver.conservation(
                predicted_reduced_density,
                neq=1,
            )
        )
    )
    predicted_vector = monodromy @ predicted_vector

for name in stroboscopic_norms:
    stroboscopic_norms[name] = np.asarray(
        stroboscopic_norms[name]
    )
stroboscopic_reduced_energy = np.asarray(
    stroboscopic_reduced_energy
)

# Compare the selected baseflow and perturbation fields on one time-history plot.
# Acoustic energy always uses the full physical state, with an optional square root.
fig_growth = plot_perturbation_growth(
    solver,
    base_times,
    base_solution,
    delta_solution,
    reduced_energy,
    component=plot_component,
    error_solution=perturbed_solution if error_from_perturbed_run else base_solution,
    growth_rate=dominant_family["growth_rate"],
    stroboscopic_times=stroboscopic_times,
    stroboscopic_norms=stroboscopic_norms,
    stroboscopic_reduced_energy=stroboscopic_reduced_energy,
    separate_legend=separate_legend,
    sqrt_acoustic_energy=plot_sqrt_acoustic_energy,
    savefile=savefile,
)

print("\nValidation summary")
print("------------------")
print(f"Saved nonlinear frames: {base_times.size}")
print(f"Final time: {base_times[-1]:.16g}")
print(f"Minimum base density: {np.min(base_density):.8e}")
print(f"Minimum base pressure: {np.min(base_pressure):.8e}")
print(
    "Initial acoustic perturbation energy: "
    f"{reduced_energy[0]:.8e}"
)

plt.show()
