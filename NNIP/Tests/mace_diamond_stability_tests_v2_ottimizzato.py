"""Mechanical and local-structural stability tests for diamond with MACE.

Test 1: volume-preserving anisotropic strains.
  - tetragonal strain: estimates C11-C12
  - simple shear: estimates C44
  - computes both clamped-ion and relaxed-ion energy-strain curvatures
  - cell shape/volume is prescribed; in the relaxed-ion branch only atomic
    positions are optimized, never the cell.

Test 2: random atomic displacements followed by fixed-cell FIRE relaxation.
  - uses several independent random realizations for each amplitude
  - the same displacement realizations are used for Fast and Accuracy
  - compares energy, forces, coordination and return to ideal diamond

The isotropic equilibrium lattice parameters and bulk moduli are imported
from the EOS analysis already performed; the EOS is NOT recalculated here.
"""

from __future__ import annotations

import argparse
import csv
import gc
from time import perf_counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ase.build import bulk
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list
from ase.optimize import FIRE
from mace.calculators import MACECalculator


# =============================================================================
# 1. USER PATHS AND PHYSICAL / NUMERICAL PARAMETERS
# =============================================================================

BASE_DIR = Path.home() / "Documents" / "tirocinio" / "NNIP" / "MACE"
COMMITTEE_DIRS = {
    "fast": BASE_DIR / "fast_exploration_models",
    "accuracy": BASE_DIR / "accuracy_exploration_models",
}

# Values obtained in the previous EOS calculation. Do not change them unless
# the EOS analysis is repeated with a refined fit.
A_EQ = {
    "fast": 3.569947,       # Angstrom
    "accuracy": 3.570611,   # Angstrom
}
B0_EOS_GPA = {
    "fast": 448.003,        # GPa
    "accuracy": 434.798,    # GPa
}

N_REP = 2                         # 2x2x2 conventional cells -> 64 atoms
N_ATOMS_CONVENTIONAL = 8          # diamond conventional cubic cell
DEVICE = "cpu"          # modificabile da --device
DTYPE = "float64"     # modificabile da --dtype
COMMITTEE_MEMBERS = 5  # 5 = media del comitato; 1 = singolo modello esplorativo
EV_A3_TO_GPA = 160.21766208

OUTPUT_DIR = Path.home() / "Documents" / "tirocinio" / "NNIP" / "Tests" / "stability_tests"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Test 1: dimensionless deformation amplitudes, symmetric around zero.
STRAINS = np.array([
    -0.0100, -0.0075, -0.0050, -0.0025,
     0.0000,
     0.0025,  0.0050,  0.0075,  0.0100,
], dtype=float)

# FIRE relaxation at fixed cell for the relaxed-ion branch of Test 1.
TEST1_FMAX = 0.002             # eV/Angstrom
TEST1_MAX_STEPS = 500
TEST1_MAXSTEP = 0.05            # Angstrom; limits each FIRE position step

# Test 2: standard deviation for EACH Cartesian displacement component.
PERTURBATION_SIGMAS_A = (0.01, 0.03, 0.05, 0.10)
PERTURBATION_SEEDS = (17, 29, 43)  # three independent realizations per amplitude
TEST2_FMAX = 0.01               # eV/Angstrom
TEST2_MAX_STEPS = 700
TEST2_MAXSTEP = 0.05             # Angstrom


# =============================================================================
# 2. GENERAL HELPER FUNCTIONS
# =============================================================================

def get_model_paths(folder: Path, label: str) -> list[Path]:
    """Return exactly five extracted committee-member files named pk_*.

    The files are the compiled MACE models extracted from the relevant AiiDA
    archive. We check the number before creating the calculator, so a missing
    model cannot silently lead to a smaller committee.
    """
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Cartella del comitato {label!r} non trovata: {folder}"
        )

    paths = sorted(path for path in folder.glob("pk_*") if path.is_file())
    if len(paths) != 5:
        raise RuntimeError(
            f"Il comitato {label!r} deve contenere 5 file pk_*, "
            f"ma ne ho trovati {len(paths)} in {folder}."
        )
    return paths


def make_calculator(label: str) -> MACECalculator:
    """Build the original mean-committee calculator or experimental CPU/MPS.

    CPU float64 is the reference computation. On MPS, the loaded float64
    TorchScript checkpoints must be converted on CPU before GPU transfer.
    MPS may still fail if the installed MACE version internally uses float64.
    """
    all_paths = get_model_paths(COMMITTEE_DIRS[label], label)
    model_paths = all_paths[:COMMITTEE_MEMBERS]
    print(f"\nCarico {label.upper()}: {len(model_paths)}/5 modelli "
          f"su {DEVICE} in {DTYPE}:")
    for path in model_paths:
        print(f"  - {path.name}")

    if DEVICE == "cpu" and DTYPE == "float64":
        calc = MACECalculator(
            model_paths=[str(path) for path in model_paths],
            device=DEVICE,
            default_dtype=DTYPE,
        )
    else:
        models = []
        for path in model_paths:
            model = torch.jit.load(str(path), map_location="cpu")
            model = model.float() if DTYPE == "float32" else model.double()
            models.append(model)
        calc = MACECalculator(models=models, device=DEVICE, default_dtype=DTYPE)

    print(f"Calculator: {calc.num_models} modelli; cutoff {calc.r_max:.3f} Angstrom")
    return calc


def make_diamond(a: float):
    """Build a periodic 64-atom cubic diamond supercell."""
    return bulk("C", "diamond", a=float(a), cubic=True).repeat((N_REP,) * 3)


def pressure_from_stress(stress: np.ndarray) -> float:
    """Hydrostatic pressure in GPa using ASE's stress sign convention."""
    pressure_ev_a3 = -float(np.trace(stress)) / 3.0
    return pressure_ev_a3 * EV_A3_TO_GPA


def force_statistics(forces: np.ndarray) -> tuple[float, float]:
    """Return RMS and maximum atomic force magnitudes, in eV/Angstrom."""
    magnitudes = np.linalg.norm(forces, axis=1)
    return float(np.sqrt(np.mean(magnitudes**2))), float(magnitudes.max())


def coordination_summary(atoms, cutoff: float) -> dict[str, float | int]:
    """Count neighbours inside cutoff, using periodic boundary conditions."""
    central_indices = neighbor_list("i", atoms, cutoff)
    coordination = np.bincount(central_indices, minlength=len(atoms))
    return {
        "mean": float(coordination.mean()),
        "min": int(coordination.min()),
        "max": int(coordination.max()),
        "fraction_four": float(np.mean(coordination == 4)),
    }


def fit_quadratic(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Fit y = c2*x^2 + c1*x + c0 and return coefficients and RMSE."""
    coefficients = np.polyfit(x, y, deg=2)
    c2, c1, c0 = (float(value) for value in coefficients)
    fitted = np.polyval(coefficients, x)
    rmse = float(np.sqrt(np.mean((y - fitted) ** 2)))
    return c2, c1, c0, rmse


def make_shared_perturbations(n_atoms: int) -> list[dict]:
    """Make reproducible displacement patterns shared by both committees.

    For each seed we draw one dimensionless Gaussian pattern, remove its
    centre-of-mass translation, and scale that same pattern by each sigma.
    Thus, for a given seed, different amplitudes have the same underlying
    displacement pattern and only its magnitude changes.
    """
    cases = []
    for seed in PERTURBATION_SEEDS:
        rng = np.random.default_rng(seed)
        base_pattern = rng.normal(loc=0.0, scale=1.0, size=(n_atoms, 3))
        base_pattern -= base_pattern.mean(axis=0)

        for sigma in PERTURBATION_SIGMAS_A:
            displacement = sigma * base_pattern
            cases.append({
                "seed": seed,
                "sigma": float(sigma),
                "displacement": displacement.copy(),
            })
    return cases


def save_csv(path: Path, rows: list[dict]) -> None:
    """Save a list of dictionaries to CSV."""
    if not rows:
        raise ValueError(f"Nessun dato da salvare in {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# 3. TEST 1: VOLUME-PRESERVING ANISOTROPIC DEFORMATIONS
# =============================================================================

def deformation_gradient(mode: str, strain: float) -> np.ndarray:
    """Return a deformation gradient with determinant exactly equal to one."""
    if mode == "tetragonal":
        # Stretch x by exp(delta), compress y by exp(-delta), leave z unchanged.
        return np.diag([np.exp(strain), np.exp(-strain), 1.0])

    if mode == "shear":
        # Simple shear in the xy plane: x' = x + gamma*y.
        return np.array([
            [1.0, strain, 0.0],
            [0.0, 1.0,    0.0],
            [0.0, 0.0,    1.0],
        ])

    raise ValueError(f"Modo di deformazione sconosciuto: {mode}")


def run_anisotropic_strain_test(label: str, calc: MACECalculator) -> dict:
    """Estimate clamped-ion and relaxed-ion elastic combinations for diamond.

    Clamped-ion: apply the homogeneous strain and do not relax the atomic
    positions afterwards.
    Relaxed-ion: apply the same strain, then relax positions with FIRE while
    keeping the strained cell fixed.
    """
    a_eq = A_EQ[label]
    reference = make_diamond(a_eq)
    reference.calc = calc
    n_atoms = len(reference)
    volume0 = float(reference.get_volume())
    energy0_clamped = float(reference.get_potential_energy())
    stress0 = np.asarray(reference.get_stress(voigt=False), dtype=float)
    pressure0_gpa = pressure_from_stress(stress0)

    # The ideal diamond at the equilibrium EOS lattice parameter is already
    # stationary by symmetry. We nevertheless run FIRE once to define the
    # relaxed reference energy consistently with the relaxed-ion data.
    reference_relaxed = reference.copy()
    reference_relaxed.calc = calc
    opt0 = FIRE(reference_relaxed, logfile=None, maxstep=TEST1_MAXSTEP)
    ref0_converged = bool(opt0.run(fmax=TEST1_FMAX, steps=TEST1_MAX_STEPS))
    energy0_relaxed = float(reference_relaxed.get_potential_energy())

    print("\n" + "=" * 82)
    print(f"TEST 1 — DEFORMAZIONI ANISOTROPE: {label.upper()}")
    print("=" * 82)
    print(f"a_eq dal precedente EOS: {a_eq:.6f} Angstrom")
    print(f"Volume supercella: {volume0:.6f} Angstrom^3 ({n_atoms} atomi)")
    print(f"Pressione residua alla cella di riferimento: {pressure0_gpa:+.6f} GPa")
    print(f"Rilassamento della reference convergente: {ref0_converged}")
    print("Per ogni deformazione calcolo prima il caso clamped-ion, poi rilasso")
    print("le posizioni atomiche con cella fissata (relaxed-ion).")

    elastic_results = {}

    for mode in ("tetragonal", "shear"):
        rows = []
        y_clamped = []
        y_relaxed = []

        for strain in STRAINS:
            atoms_clamped = make_diamond(a_eq)
            cell0 = atoms_clamped.cell.array.copy()
            deformation = deformation_gradient(mode, float(strain))
            determinant = float(np.linalg.det(deformation))
            if not np.isclose(determinant, 1.0, atol=1.0e-12):
                raise RuntimeError(
                    f"La deformazione {mode} non conserva il volume: det(F)={determinant}"
                )

            # ASE stores cell vectors as rows. For r_new = F @ r_old (column
            # convention), the row-cell matrix transforms as cell_new=cell_old@F.T.
            new_cell = cell0 @ deformation.T
            atoms_clamped.set_cell(new_cell, scale_atoms=True)
            atoms_clamped.calc = calc

            energy_clamped = float(atoms_clamped.get_potential_energy())
            forces_clamped = np.asarray(atoms_clamped.get_forces(), dtype=float)
            stress_clamped = np.asarray(
                atoms_clamped.get_stress(voigt=False), dtype=float
            )
            volume = float(atoms_clamped.get_volume())
            pressure_clamped = pressure_from_stress(stress_clamped)
            force_rms_clamped, force_max_clamped = force_statistics(forces_clamped)

            # Copy the already strained structure; relax internal coordinates
            # only. No cell filter is used, so the cell remains fixed.
            atoms_relaxed = atoms_clamped.copy()
            atoms_relaxed.calc = calc
            optimizer = FIRE(atoms_relaxed, logfile=None, maxstep=TEST1_MAXSTEP)
            relaxed_converged = bool(
                optimizer.run(fmax=TEST1_FMAX, steps=TEST1_MAX_STEPS)
            )
            relaxed_steps = int(optimizer.get_number_of_steps())

            energy_relaxed = float(atoms_relaxed.get_potential_energy())
            forces_relaxed = np.asarray(atoms_relaxed.get_forces(), dtype=float)
            stress_relaxed = np.asarray(
                atoms_relaxed.get_stress(voigt=False), dtype=float
            )
            pressure_relaxed = pressure_from_stress(stress_relaxed)
            force_rms_relaxed, force_max_relaxed = force_statistics(forces_relaxed)

            # Energy density changes are normalized by the undeformed reference
            # volume. det(F)=1, therefore the strained volume should equal V0.
            delta_e_density_clamped = (energy_clamped - energy0_clamped) / volume0
            delta_e_density_relaxed = (energy_relaxed - energy0_relaxed) / volume0
            y_clamped.append(delta_e_density_clamped)
            y_relaxed.append(delta_e_density_relaxed)

            rows.append({
                "mode": mode,
                "strain": float(strain),
                "det_F": determinant,
                "volume_A3": volume,
                "volume_change_A3": volume - volume0,
                "energy_clamped_eV": energy_clamped,
                "energy_relaxed_eV": energy_relaxed,
                "delta_E_clamped_meV_atom":
                    (energy_clamped - energy0_clamped) / n_atoms * 1000.0,
                "delta_E_relaxed_meV_atom":
                    (energy_relaxed - energy0_relaxed) / n_atoms * 1000.0,
                "pressure_clamped_GPa": pressure_clamped,
                "pressure_relaxed_GPa": pressure_relaxed,
                "force_rms_clamped_eV_A": force_rms_clamped,
                "force_max_clamped_eV_A": force_max_clamped,
                "fire_converged": relaxed_converged,
                "fire_steps": relaxed_steps,
                "force_rms_relaxed_eV_A": force_rms_relaxed,
                "force_max_relaxed_eV_A": force_max_relaxed,
                "stress_relaxed_xx_eV_A3": float(stress_relaxed[0, 0]),
                "stress_relaxed_yy_eV_A3": float(stress_relaxed[1, 1]),
                "stress_relaxed_zz_eV_A3": float(stress_relaxed[2, 2]),
                "stress_relaxed_xy_eV_A3": float(stress_relaxed[0, 1]),
            })

        c2_clamped, c1_clamped, c0_clamped, rmse_clamped = fit_quadratic(
            STRAINS, np.asarray(y_clamped)
        )
        c2_relaxed, c1_relaxed, c0_relaxed, rmse_relaxed = fit_quadratic(
            STRAINS, np.asarray(y_relaxed)
        )

        if mode == "tetragonal":
            # ΔE/V0 = (C11-C12)*delta^2 for infinitesimal tetragonal strain.
            factor = 1.0
            elastic_name = "C11_minus_C12"
        else:
            # ΔE/V0 = (1/2)*C44*gamma^2 for infinitesimal simple shear.
            factor = 2.0
            elastic_name = "C44"

        value_clamped_gpa = c2_clamped * factor * EV_A3_TO_GPA
        value_relaxed_gpa = c2_relaxed * factor * EV_A3_TO_GPA

        csv_path = OUTPUT_DIR / f"{label}_test1_{mode}.csv"
        save_csv(csv_path, rows)

        # Plot energy changes before and after internal-coordinate relaxation.
        strain_fine = np.linspace(STRAINS.min(), STRAINS.max(), 301)
        fit_clamped = np.polyval(
            [c2_clamped, c1_clamped, c0_clamped], strain_fine
        ) * volume0 / n_atoms * 1000.0
        fit_relaxed = np.polyval(
            [c2_relaxed, c1_relaxed, c0_relaxed], strain_fine
        ) * volume0 / n_atoms * 1000.0
        measured_clamped = np.asarray([
            row["delta_E_clamped_meV_atom"] for row in rows
        ])
        measured_relaxed = np.asarray([
            row["delta_E_relaxed_meV_atom"] for row in rows
        ])

        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        ax.plot(STRAINS, measured_clamped, "o", label="MACE, clamped-ion")
        ax.plot(strain_fine, fit_clamped, "-", label="Fit clamped-ion")
        ax.plot(STRAINS, measured_relaxed, "s", label="MACE + FIRE, relaxed-ion")
        ax.plot(strain_fine, fit_relaxed, "--", label="Fit relaxed-ion")
        ax.axvline(0.0, color="grey", linestyle=":", linewidth=0.9)
        ax.set_xlabel("Deformazione (adimensionale)")
        ax.set_ylabel("E − E(0) [meV/atomo]")
        ax.set_title(f"{label.upper()} — deformazione {mode}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        graph_path = OUTPUT_DIR / f"{label}_test1_{mode}.png"
        fig.savefig(graph_path, dpi=160)
        plt.close(fig)

        max_volume_change = max(abs(row["volume_change_A3"]) for row in rows)
        fire_converged_count = sum(bool(row["fire_converged"]) for row in rows)

        print(f"\nModo: {mode}")
        print(f"  Massima variazione volume: {max_volume_change:.3e} Angstrom^3")
        print(
            f"  FIRE convergenti sulle configurazioni deformate: "
            f"{fire_converged_count}/{len(rows)}"
        )
        print(f"  {elastic_name} clamped-ion: {value_clamped_gpa:.3f} GPa")
        print(f"  {elastic_name} relaxed-ion: {value_relaxed_gpa:.3f} GPa")
        print(
            f"  Fit relaxed-ion: c1={c1_relaxed:.3e} eV/Angstrom^3; "
            f"RMSE={rmse_relaxed:.3e} eV/Angstrom^3"
        )
        print(f"  CSV: {csv_path}")
        print(f"  Grafico: {graph_path}")

        elastic_results[mode] = {
            "clamped_GPa": float(value_clamped_gpa),
            "relaxed_GPa": float(value_relaxed_gpa),
            "c1_relaxed_eV_A3": float(c1_relaxed),
            "fit_rmse_relaxed_eV_A3": float(rmse_relaxed),
            "fire_converged_count": int(fire_converged_count),
        }

    # Reconstruct C11 and C12 from B=(C11+2*C12)/3 and D=C11-C12.
    # Use relaxed-ion D, because it includes internal-coordinate relaxation.
    bulk_modulus = B0_EOS_GPA[label]
    d_relaxed = elastic_results["tetragonal"]["relaxed_GPa"]
    c44_relaxed = elastic_results["shear"]["relaxed_GPa"]
    c11_relaxed = bulk_modulus + (2.0 / 3.0) * d_relaxed
    c12_relaxed = bulk_modulus - (1.0 / 3.0) * d_relaxed

    born = {
        "B_positive": bool(bulk_modulus > 0.0),
        "C11_minus_C12_positive": bool(d_relaxed > 0.0),
        "C44_positive": bool(c44_relaxed > 0.0),
    }

    print("\nCostanti elastiche stimate (GPa):")
    print(f"  B0 da EOS:       {bulk_modulus:.3f}")
    print(f"  C11-C12:         {d_relaxed:.3f}  (relaxed-ion)")
    print(f"  C44:             {c44_relaxed:.3f}  (relaxed-ion)")
    print(f"  C11 ricostruito: {c11_relaxed:.3f}")
    print(f"  C12 ricostruito: {c12_relaxed:.3f}")
    print("Criteri di Born cubici a pressione circa nulla:")
    print(f"  B > 0:            {born['B_positive']}")
    print(f"  C11-C12 > 0:      {born['C11_minus_C12_positive']}")
    print(f"  C44 > 0:          {born['C44_positive']}")

    return {
        "committee": label,
        "a_eq_A": a_eq,
        "reference_pressure_GPa": pressure0_gpa,
        "B0_EOS_GPa": bulk_modulus,
        "C11_minus_C12_clamped_GPa": elastic_results["tetragonal"]["clamped_GPa"],
        "C11_minus_C12_relaxed_GPa": d_relaxed,
        "C44_clamped_GPa": elastic_results["shear"]["clamped_GPa"],
        "C44_relaxed_GPa": c44_relaxed,
        "C11_relaxed_reconstructed_GPa": c11_relaxed,
        "C12_relaxed_reconstructed_GPa": c12_relaxed,
        **born,
    }


# =============================================================================
# 4. TEST 2: RANDOM ATOMIC PERTURBATIONS AND FIRE RELAXATION
# =============================================================================

def run_atomic_perturbation_test(
    label: str,
    calc: MACECalculator,
    perturbation_cases: list[dict],
) -> list[dict]:
    """Perturb diamond positions and relax them with the cell held fixed."""
    a_eq = A_EQ[label]
    ideal = make_diamond(a_eq)
    ideal.calc = calc
    energy_ideal = float(ideal.get_potential_energy())
    n_atoms = len(ideal)

    d_nn = a_eq * np.sqrt(3.0) / 4.0
    coordination_cutoff = 1.20 * d_nn
    ideal_coord = coordination_summary(ideal, coordination_cutoff)

    ideal_forces = np.asarray(ideal.get_forces(), dtype=float)
    ideal_force_rms, ideal_force_max = force_statistics(ideal_forces)

    print("\n" + "=" * 82)
    print(f"TEST 2 — PERTURBAZIONI ATOMICHE: {label.upper()}")
    print("=" * 82)
    print(f"a_eq fissato: {a_eq:.6f} Angstrom")
    print(f"Energia ideale: {energy_ideal / n_atoms:.10f} eV/atomo")
    print(
        f"Forze sul diamante ideale: RMS={ideal_force_rms:.3e}; "
        f"max={ideal_force_max:.3e} eV/Angstrom"
    )
    print(f"Distanza primi vicini: {d_nn:.5f} Angstrom")
    print(f"Cutoff coordinazione: {coordination_cutoff:.5f} Angstrom")
    print(
        f"Coordinazione ideale: media={ideal_coord['mean']:.3f}; "
        f"frazione con 4 vicini={ideal_coord['fraction_four']:.1%}"
    )
    print(
        f"FIRE: fmax={TEST2_FMAX:.3f} eV/Angstrom; "
        f"maxstep={TEST2_MAXSTEP:.3f} Angstrom; max {TEST2_MAX_STEPS} passi"
    )
    print("La cella resta fissa: vengono rilassate soltanto le posizioni atomiche.")

    rows = []

    for case in perturbation_cases:
        sigma = float(case["sigma"])
        seed = int(case["seed"])
        displacement = np.asarray(case["displacement"], dtype=float)

        atoms = make_diamond(a_eq)
        atoms.positions += displacement
        atoms.calc = calc

        energy_initial = float(atoms.get_potential_energy())
        forces_initial = np.asarray(atoms.get_forces(), dtype=float)
        force_rms_initial, force_max_initial = force_statistics(forces_initial)
        coord_initial = coordination_summary(atoms, coordination_cutoff)
        initial_displacement_rms = float(
            np.sqrt(np.mean(np.sum(displacement**2, axis=1)))
        )

        optimizer = FIRE(atoms, logfile=None, maxstep=TEST2_MAXSTEP)
        converged = bool(optimizer.run(fmax=TEST2_FMAX, steps=TEST2_MAX_STEPS))
        optimizer_steps = int(optimizer.get_number_of_steps())

        energy_final = float(atoms.get_potential_energy())
        forces_final = np.asarray(atoms.get_forces(), dtype=float)
        force_rms_final, force_max_final = force_statistics(forces_final)
        coord_final = coordination_summary(atoms, coordination_cutoff)

        # Compare each atom with its original lattice site using the minimum
        # image convention, so crossing a periodic boundary is not misread as
        # a large physical displacement.
        displacement_from_ideal = atoms.positions - ideal.positions
        mic_vectors, mic_lengths = find_mic(
            displacement_from_ideal,
            cell=atoms.cell,
            pbc=atoms.pbc,
        )
        final_rms_from_ideal = float(
            np.sqrt(np.mean(np.sum(mic_vectors**2, axis=1)))
        )
        final_max_from_ideal = float(np.max(mic_lengths))

        delta_e_initial = (energy_initial - energy_ideal) / n_atoms * 1000.0
        delta_e_final = (energy_final - energy_ideal) / n_atoms * 1000.0

        row = {
            "committee": label,
            "seed": seed,
            "sigma_per_cartesian_component_A": sigma,
            "initial_displacement_rms_A": initial_displacement_rms,
            "initial_delta_E_meV_atom": delta_e_initial,
            "initial_force_rms_eV_A": force_rms_initial,
            "initial_force_max_eV_A": force_max_initial,
            "initial_coordination_mean": coord_initial["mean"],
            "initial_fraction_coordination_4": coord_initial["fraction_four"],
            "fire_converged": converged,
            "fire_steps": optimizer_steps,
            "final_delta_E_meV_atom": delta_e_final,
            "final_force_rms_eV_A": force_rms_final,
            "final_force_max_eV_A": force_max_final,
            "final_rms_displacement_from_ideal_A": final_rms_from_ideal,
            "final_max_displacement_from_ideal_A": final_max_from_ideal,
            "final_coordination_mean": coord_final["mean"],
            "final_coordination_min": coord_final["min"],
            "final_coordination_max": coord_final["max"],
            "final_fraction_coordination_4": coord_final["fraction_four"],
        }
        rows.append(row)

        print(
            f"\nSigma={sigma:.3f} Angstrom per componente; seed={seed}; "
            f"spostamento RMS={initial_displacement_rms:.5f} Angstrom"
        )
        print(
            f"  Iniziale: ΔE={delta_e_initial:+.5f} meV/atomo; "
            f"F_RMS={force_rms_initial:.5f}; F_max={force_max_initial:.5f} eV/Angstrom"
        )
        print(
            f"  FIRE: convergente={converged}; passi={optimizer_steps}; "
            f"F_max finale={force_max_final:.4e} eV/Angstrom"
        )
        print(
            f"  Finale: ΔE={delta_e_final:+.5f} meV/atomo; "
            f"RMS dal diamante ideale={final_rms_from_ideal:.5f} Angstrom"
        )
        print(
            f"  Coordinazione finale: media={coord_final['mean']:.3f}; "
            f"frazione con 4 vicini={coord_final['fraction_four']:.1%}"
        )

    csv_path = OUTPUT_DIR / f"{label}_test2_atomic_perturbations.csv"
    save_csv(csv_path, rows)

    # Plot mean and standard deviation across the three random realizations.
    sigmas = np.asarray(PERTURBATION_SIGMAS_A, dtype=float)

    def grouped_mean_std(key: str) -> tuple[np.ndarray, np.ndarray]:
        means = []
        stds = []
        for sigma in sigmas:
            values = np.asarray([
                row[key] for row in rows
                if np.isclose(row["sigma_per_cartesian_component_A"], sigma)
            ], dtype=float)
            means.append(float(values.mean()))
            stds.append(float(values.std(ddof=1)) if len(values) > 1 else 0.0)
        return np.asarray(means), np.asarray(stds)

    e_initial_mean, e_initial_std = grouped_mean_std("initial_delta_E_meV_atom")
    e_final_mean, e_final_std = grouped_mean_std("final_delta_E_meV_atom")
    f_initial_mean, f_initial_std = grouped_mean_std("initial_force_rms_eV_A")
    f_final_mean, f_final_std = grouped_mean_std("final_force_rms_eV_A")
    residual_mean, residual_std = grouped_mean_std(
        "final_rms_displacement_from_ideal_A"
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].errorbar(
        sigmas, e_initial_mean, yerr=e_initial_std,
        fmt="o-", capsize=3, label="Prima di FIRE"
    )
    axes[0].errorbar(
        sigmas, e_final_mean, yerr=e_final_std,
        fmt="s-", capsize=3, label="Dopo FIRE"
    )
    axes[0].axhline(0.0, color="grey", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("σ dello spostamento per componente [Å]")
    axes[0].set_ylabel("E − E(diamante ideale) [meV/atomo]")
    axes[0].set_title("Variazione energetica")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].errorbar(
        sigmas, f_initial_mean, yerr=f_initial_std,
        fmt="o-", capsize=3, label="Prima di FIRE"
    )
    axes[1].errorbar(
        sigmas, f_final_mean, yerr=f_final_std,
        fmt="s-", capsize=3, label="Dopo FIRE"
    )
    axes[1].axhline(TEST2_FMAX, color="grey", linestyle="--", linewidth=0.8,
                    label="Soglia fmax")
    axes[1].set_xlabel("σ dello spostamento per componente [Å]")
    axes[1].set_ylabel("Forza RMS [eV/Å]")
    axes[1].set_title("Forze atomiche")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].errorbar(
        sigmas, residual_mean, yerr=residual_std,
        fmt="o-", capsize=3
    )
    axes[2].set_xlabel("σ dello spostamento per componente [Å]")
    axes[2].set_ylabel("Spostamento RMS finale dal diamante [Å]")
    axes[2].set_title("Recupero della geometria")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"{label.upper()} — perturbazioni atomiche (media ± deviazione standard)")
    fig.tight_layout()
    graph_path = OUTPUT_DIR / f"{label}_test2_atomic_perturbations.png"
    fig.savefig(graph_path, dpi=160)
    plt.close(fig)

    converged_count = sum(bool(row["fire_converged"]) for row in rows)
    print(f"\nRilassamenti FIRE convergenti: {converged_count}/{len(rows)}")
    print(f"CSV: {csv_path}")
    print(f"Grafico: {graph_path}")
    return rows


# =============================================================================
# 5. MAIN: RUN BOTH TESTS FOR BOTH COMMITTEES
# =============================================================================

def main() -> None:
    global DEVICE, DTYPE, COMMITTEE_MEMBERS, OUTPUT_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--threads", type=int, default=4,
                        help="Thread CPU PyTorch (testato con 1,2,4,6,8)")
    parser.add_argument("--models", type=int, choices=(1, 5), default=5,
                        help="1 solo per prova veloce; 5 per risultati veri")
    parser.add_argument("--committee", choices=("fast", "accuracy", "both"),
                        default="both")
    parser.add_argument("--test", choices=("1", "2", "both"), default="both",
                        help="Permette di evitare test già eseguiti")
    args = parser.parse_args()

    if args.device == "mps" and args.dtype == "float64":
        parser.error("Apple MPS non supporta float64: usa --dtype float32")
    if args.threads < 1 or int(args.threads)!=args.threads:
        parser.error("--threads deve essere intero e >= 1")
    if args.models == 1 and args.test in ("1", "both"):
        parser.error(
            "Per il Test 1 occorre l'intero comitato: il B0 e a_eq forniti "
            "provengono dall'EOS del comitato. Per una prova veloce del singolo "
            "modello usa --models 1 --test 2; non e' una verifica equivalente."
        )
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch non rileva una GPU MPS disponibile")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    DEVICE, DTYPE, COMMITTEE_MEMBERS = args.device, args.dtype, args.models

    # Keep the original directory only for the unmodified reference workflow.
    if (DEVICE, DTYPE, COMMITTEE_MEMBERS, args.committee, args.test) == (
        "cpu", "float64", 5, "both", "both"
    ):
        OUTPUT_DIR = BASE_DIR / "stability_tests"
    else:
        OUTPUT_DIR = (
            BASE_DIR / "stability_tests_v2_runs" /
            f"{DEVICE}_{DTYPE}_{COMMITTEE_MEMBERS}models_{args.committee}_test{args.test}"
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("TEST DI STABILITÀ DEL DIAMANTE CON I COMITATI MACE — VERSIONE CONFIGURABILE")
    print(f"Dispositivo: {DEVICE}; precisione: {DTYPE}; thread CPU: {args.threads}")
    print(f"Modelli: {COMMITTEE_MEMBERS}/5; test: {args.test}; cartella: {OUTPUT_DIR}")
    if COMMITTEE_MEMBERS < 5:
        print("ATTENZIONE: un solo modello NON è equivalente alla media del comitato.")
    if DTYPE == "float32":
        print("ATTENZIONE: precisione float32 sperimentale; confrontare con CPU float64.")
    print("EOS precedente: non viene ricalcolata.")

    labels = ("fast", "accuracy") if args.committee == "both" else (args.committee,)
    n_atoms = N_ATOMS_CONVENTIONAL * N_REP**3
    perturbation_cases = make_shared_perturbations(n_atoms)
    summaries = []

    for label in labels:
        start = perf_counter()
        calc = make_calculator(label)
        row = {"committee": label, "device": DEVICE, "dtype": DTYPE,
               "num_models": COMMITTEE_MEMBERS}

        if args.test in ("1", "both"):
            row.update(run_anisotropic_strain_test(label, calc))

        if args.test in ("2", "both"):
            # Recent MACE versions can skip stress for fixed-cell force
            # calculations; older versions always compute it.
            if hasattr(calc, "compute_stress"):
                calc.compute_stress = False
                print("Calcolo dello stress disabilitato per il Test 2 (cella fissa).")
            test2 = run_atomic_perturbation_test(label, calc, perturbation_cases)
            row.update({
                "test2_fire_converged": sum(bool(r["fire_converged"]) for r in test2),
                "test2_fire_total": len(test2),
                "test2_max_final_force_eV_A": max(
                    r["final_force_max_eV_A"] for r in test2
                ),
                "test2_max_final_rms_from_ideal_A": max(
                    r["final_rms_displacement_from_ideal_A"] for r in test2
                ),
            })
        if DEVICE == "mps":
            torch.mps.synchronize()
        row["runtime_s"] = perf_counter() - start
        summaries.append(row)
        print(f"\n{label.upper()} — tempo totale: {row['runtime_s']:.1f} s")
        del calc
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()

    summary_path = OUTPUT_DIR / "stability_test_summary.csv"
    save_csv(summary_path, summaries)
    print("\n" + "=" * 82)
    print("RIEPILOGO FINALE")
    print("=" * 82)
    for result in summaries:
        label = result["committee"]
        print(f"{label.upper()}: {result['runtime_s']:.1f} s")
        if args.test in ("1", "both"):
            print(f"  C11-C12 clamped / relaxed: "
                  f"{result['C11_minus_C12_clamped_GPa']:.2f} / "
                  f"{result['C11_minus_C12_relaxed_GPa']:.2f} GPa")
            print(f"  C44 clamped / relaxed: "
                  f"{result['C44_clamped_GPa']:.2f} / "
                  f"{result['C44_relaxed_GPa']:.2f} GPa")
            print(f"  Born: {result['B_positive']}, "
                  f"{result['C11_minus_C12_positive']}, {result['C44_positive']}")
        if args.test in ("2", "both"):
            print(f"  FIRE: {result['test2_fire_converged']}/"
                  f"{result['test2_fire_total']} convergenti")
    print(f"\nRiepilogo CSV: {summary_path}")
    print("Non confrontare risultati con numero di modelli o precisioni diverse "
          "come se provenissero dallo stesso potenziale.")


if __name__ == "__main__":
    main()