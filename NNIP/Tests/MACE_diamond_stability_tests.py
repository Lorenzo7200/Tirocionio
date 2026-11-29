#!/usr/bin/env python3
"""Stability tests for diamond using the Fast and Accuracy MACE committees.

TEST 1
    Volume-preserving anisotropic strains:
      * tetragonal strain -> estimates C11 - C12 (clamped-ion)
      * simple shear      -> estimates C44 (clamped-ion)
    Fractional coordinates are kept fixed during these homogeneous strains.

TEST 2
    Random atomic displacements followed by position-only relaxation with FIRE.
    The simulation cell is held fixed throughout each relaxation.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ase.build import bulk
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list
from ase.optimize import FIRE
from mace.calculators import MACECalculator


# =============================================================================
# 1. PATHS AND PARAMETERS
# =============================================================================

BASE_DIR = Path.home() / "Documents" / "tirocinio" / "NNIP" / "MACE"
COMMITTEE_DIRS = {
    "fast": BASE_DIR / "fast_exploration_models",
    "accuracy": BASE_DIR / "accuracy_exploration_models",
}

OUTPUT_DIR = Path.home() / "Documents" / "tirocinio" / "NNIP" / "Tests" / "stability_tests"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Equilibrium lattice parameters obtained from the previous EOS fits [Angstrom].
# Update these two values if you repeat/refine the EOS calculations.
A_EQ = {
    "fast": 3.569947,
    "accuracy": 3.570611,
}

# Bulk moduli from the previous EOS fits [GPa], used for the cubic stability check.
B0_EOS_GPA = {
    "fast": 448.003,
    "accuracy": 434.798,
}

N_REP = 2                         # 2 x 2 x 2 conventional cells -> 64 atoms
N_ATOMS_CONVENTIONAL = 8          # diamond conventional cubic cell
DEVICE = "cpu"
EV_A3_TO_GPA = 160.21766208


# Test 1: dimensionless strain values around zero to limit non-linear responses.
STRAINS = np.linspace(-0.01, 0.01, 9)

# Test 2: Gaussian standard deviation for EACH Cartesian component [Angstrom].
PERTURBATION_SIGMAS_A = (0.01, 0.03, 0.05, 0.10)
RANDOM_SEED = 4
OPT_FMAX = 0.01                    # convergence threshold [eV/Angstrom]
OPT_MAX_STEPS = 500


# =============================================================================
# 2. GENERAL FUNCTIONS
# =============================================================================

def get_model_paths(folder: Path, label: str) -> list[Path]:
    """Find exactly five extracted committee-member files (named pk_*)."""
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


def make_diamond(a: float):
    """Build a periodic 64-atom cubic diamond supercell."""
    return bulk("C", "diamond", a=float(a), cubic=True).repeat((N_REP,) * 3)


def make_calculator(label: str) -> MACECalculator:
    """Load the five MACE models belonging to the selected committee."""
    model_paths = get_model_paths(COMMITTEE_DIRS[label], label)
    print(f"\nCarico il comitato {label.upper()} ({len(model_paths)} modelli):")
    for path in model_paths:
        print(f"  {path.name}")

    calc = MACECalculator(
        model_paths=[str(path) for path in model_paths],
        device=DEVICE,
    )
    print(f"Calculator pronto: {calc.num_models} modelli; cutoff {calc.r_max:.3f} Å")
    return calc


def pressure_from_stress(stress: np.ndarray) -> float:
    """Hydrostatic pressure in GPa, using ASE's stress sign convention."""
    pressure_ev_a3 = -float(np.trace(stress)) / 3.0
    return pressure_ev_a3 * EV_A3_TO_GPA


def coordination_summary(atoms, cutoff: float) -> dict:
    """Coordination statistics using a fixed first-neighbour cutoff."""
    central_indices = neighbor_list("i", atoms, cutoff)
    coordination = np.bincount(central_indices, minlength=len(atoms))
    return {
        "mean": float(coordination.mean()),
        "min": int(coordination.min()),
        "max": int(coordination.max()),
        "fraction_four": float(np.mean(coordination == 4)),
    }


def make_shared_perturbations(n_atoms: int) -> dict[float, np.ndarray]:
    """Make identical zero-centre-of-mass random displacements for both committees."""
    rng = np.random.default_rng(RANDOM_SEED)
    perturbations = {}

    for sigma in PERTURBATION_SIGMAS_A:
        displacement = rng.normal(
            loc=0.0,
            scale=sigma,
            size=(n_atoms, 3),
        )
        # Remove the mean displacement: do not translate the whole crystal.
        displacement -= displacement.mean(axis=0)
        perturbations[sigma] = displacement

    return perturbations


# =============================================================================
# 3. TEST 1: VOLUME-PRESERVING ANISOTROPIC STRAINS
# =============================================================================

def deformation_gradient(mode: str, strain: float) -> np.ndarray:
    """Build a deformation gradient F with det(F) = 1.

    tetragonal: x is stretched by exp(strain), y compressed by exp(-strain).
    shear:      simple shear in the xy plane.
    """
    if mode == "tetragonal":
        return np.diag([np.exp(strain), np.exp(-strain), 1.0])

    if mode == "shear":
        return np.array([
            [1.0, strain, 0.0],
            [0.0, 1.0,    0.0],
            [0.0, 0.0,    1.0],
        ])

    raise ValueError(f"Modo di deformazione sconosciuto: {mode}")


def run_anisotropic_strain_test(label: str, calc: MACECalculator) -> dict:
    """Estimate cubic elastic-stability combinations near the EOS equilibrium.

    Atomic fractional coordinates are NOT relaxed after applying strain.
    The result is therefore a clamped-ion (frozen-internal-coordinate) estimate.
    """
    a_eq = A_EQ[label]
    reference = make_diamond(a_eq)
    reference.calc = calc
    energy0 = float(reference.get_potential_energy())
    volume0 = float(reference.get_volume())
    n_atoms = len(reference)

    print("\n" + "=" * 78)
    print(f"TEST 1 — DEFORMAZIONI ANISOTROPE: {label.upper()}")
    print("=" * 78)
    print(f"a_eq utilizzato: {a_eq:.6f} Å")
    print(f"Volume di riferimento: {volume0:.6f} Å^3")
    print(f"Energia di riferimento: {energy0 / n_atoms:.10f} eV/atomo")
    print("Le deformazioni mantengono il volume costante e le coordinate frazionarie fisse.")

    results = {}

    for mode in ("tetragonal", "shear"):
        rows = []
        energy_density_changes = []

        for strain in STRAINS:
            atoms = make_diamond(a_eq)
            cell0 = atoms.cell.array.copy()
            F = deformation_gradient(mode, float(strain))

            # ASE stores lattice vectors as rows. If column positions transform
            # as r_new = F @ r_old, the row-cell matrix transforms as cell @ F.T.
            new_cell = cell0 @ F.T
            atoms.set_cell(new_cell, scale_atoms=True)
            atoms.calc = calc

            energy = float(atoms.get_potential_energy())
            forces = np.asarray(atoms.get_forces(), dtype=float)
            stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
            volume = float(atoms.get_volume())

            pressure_gpa = pressure_from_stress(stress)
            max_force = float(np.linalg.norm(forces, axis=1).max())
            delta_energy_density = (energy - energy0) / volume0
            delta_energy_mev_atom = (energy - energy0) / n_atoms * 1000.0
            energy_density_changes.append(delta_energy_density)

            rows.append({
                "mode": mode,
                "strain": float(strain),
                "volume_A3": volume,
                "energy_total_eV": energy,
                "energy_per_atom_eV": energy / n_atoms,
                "delta_energy_meV_per_atom": delta_energy_mev_atom,
                "pressure_GPa": pressure_gpa,
                "stress_xx_eV_A3": float(stress[0, 0]),
                "stress_yy_eV_A3": float(stress[1, 1]),
                "stress_zz_eV_A3": float(stress[2, 2]),
                "stress_xy_eV_A3": float(stress[0, 1]),
                "max_force_eV_A": max_force,
            })

        # Fit ΔE/V = c2*strain^2 + c1*strain + c0.
        # c2 is an energy density (eV/Å^3).
        c2, c1, c0 = np.polyfit(STRAINS, np.asarray(energy_density_changes), deg=2)

        if mode == "tetragonal":
            # For infinitesimal ε = diag(δ, -δ, 0):
            # ΔE/V ≈ (C11 - C12) δ^2.
            elastic_combination = float(c2 * EV_A3_TO_GPA)
            elastic_label = "C11-C12"
        else:
            # For simple shear γ in xy: ΔE/V ≈ (1/2) C44 γ^2.
            elastic_combination = float(2.0 * c2 * EV_A3_TO_GPA)
            elastic_label = "C44"

        csv_path = OUTPUT_DIR / f"{label}_test1_{mode}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        # Plot numerical energies and their quadratic fit.
        strain_fine = np.linspace(STRAINS.min(), STRAINS.max(), 201)
        fit_density = np.polyval([c2, c1, c0], strain_fine)
        fit_mev_atom = fit_density * volume0 / n_atoms * 1000.0
        measured_mev_atom = np.array([r["delta_energy_meV_per_atom"] for r in rows])

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(STRAINS, measured_mev_atom, "o", label="Calcoli MACE")
        ax.plot(strain_fine, fit_mev_atom, "-", label="Fit quadratico")
        ax.axvline(0.0, color="grey", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Deformazione (adimensionale)")
        ax.set_ylabel("E − E(0) [meV/atomo]")
        ax.set_title(f"{label.upper()} — deformazione {mode}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{label}_test1_{mode}.png", dpi=160)
        plt.close(fig)

        max_volume_change = max(abs(r["volume_A3"] - volume0) for r in rows)
        print(f"\nModo: {mode}")
        print(f"  Massima variazione del volume: {max_volume_change:.3e} Å^3")
        print(f"  Coefficiente quadratico c2: {c2:.8e} eV/Å^3")
        print(f"  Coefficiente lineare c1:    {c1:.8e} eV/Å^3")
        print(f"  {elastic_label} stimato: {elastic_combination:.3f} GPa")
        print(f"  Curvatura positiva: {elastic_combination > 0.0}")
        print(f"  Dati: {csv_path}")

        results[mode] = elastic_combination

    bulk_stable = B0_EOS_GPA[label] > 0.0
    tetragonal_stable = results["tetragonal"] > 0.0
    shear_stable = results["shear"] > 0.0

    print("\nCriteri cubici di stabilità locale controllati:")
    print(f"  B > 0 (da EOS):    {bulk_stable}")
    print(f"  C11-C12 > 0:       {tetragonal_stable}")
    print(f"  C44 > 0:           {shear_stable}")

    return {
        "committee": label,
        "a_eq_A": a_eq,
        "B0_EOS_GPa": B0_EOS_GPA[label],
        "C11_minus_C12_clamped_GPa": results["tetragonal"],
        "C44_clamped_GPa": results["shear"],
        "B_positive": bulk_stable,
        "C11_minus_C12_positive": tetragonal_stable,
        "C44_positive": shear_stable,
    }


# =============================================================================
# 4. TEST 2: RANDOM DISPLACEMENTS AND POSITION-ONLY RELAXATION
# =============================================================================

def run_atomic_perturbation_test(
    label: str,
    calc: MACECalculator,
    perturbations: dict[float, np.ndarray],
) -> list[dict]:
    """Perturb the atoms, then relax positions at fixed cell using ASE FIRE."""
    a_eq = A_EQ[label]
    ideal = make_diamond(a_eq)
    ideal.calc = calc
    energy_ideal = float(ideal.get_potential_energy())
    n_atoms = len(ideal)

    # Diamond first-neighbour distance and a cutoff between first and second shells.
    d_nn = a_eq * np.sqrt(3.0) / 4.0
    coordination_cutoff = 1.20 * d_nn
    ideal_coord = coordination_summary(ideal, coordination_cutoff)

    print("\n" + "=" * 78)
    print(f"TEST 2 — PERTURBAZIONI ATOMICHE: {label.upper()}")
    print("=" * 78)
    print(f"a_eq fissato: {a_eq:.6f} Å")
    print(f"Energia del diamante ideale: {energy_ideal / n_atoms:.10f} eV/atomo")
    print(f"Distanza primi vicini: {d_nn:.5f} Å")
    print(f"Cutoff per coordinazione: {coordination_cutoff:.5f} Å")
    print(
        f"Coordinazione ideale: media {ideal_coord['mean']:.3f}; "
        f"frazione con coordinazione 4 {ideal_coord['fraction_four']:.1%}"
    )
    print(f"FIRE: fmax={OPT_FMAX:.3f} eV/Å; massimo {OPT_MAX_STEPS} passi")
    print("La cella resta fissa: FIRE modifica soltanto le posizioni atomiche.")

    rows = []

    for sigma in PERTURBATION_SIGMAS_A:
        displacement = perturbations[sigma]
        atoms = make_diamond(a_eq)
        atoms.positions += displacement
        atoms.calc = calc

        # Properties immediately after the random displacement.
        energy_initial = float(atoms.get_potential_energy())
        forces_initial = np.asarray(atoms.get_forces(), dtype=float)
        force_rms_initial = float(np.sqrt(np.mean(np.sum(forces_initial**2, axis=1))))
        force_max_initial = float(np.linalg.norm(forces_initial, axis=1).max())
        coord_initial = coordination_summary(atoms, coordination_cutoff)
        displacement_rms_initial = float(np.sqrt(np.mean(np.sum(displacement**2, axis=1))))

        # FIRE minimises atomic positions only. No UnitCellFilter is used.
        optimizer = FIRE(atoms, logfile=None)
        converged = bool(optimizer.run(fmax=OPT_FMAX, steps=OPT_MAX_STEPS))
        optimizer_steps = int(getattr(optimizer, "nsteps", -1))

        # Properties after relaxation.
        energy_final = float(atoms.get_potential_energy())
        forces_final = np.asarray(atoms.get_forces(), dtype=float)
        force_rms_final = float(
            np.sqrt(np.mean(np.sum(forces_final**2, axis=1)))
        )
        force_max_final = float(np.linalg.norm(forces_final, axis=1).max())
        coord_final = coordination_summary(atoms, coordination_cutoff)

        # Compare relaxed positions with ideal diamond using minimum-image vectors.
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

        delta_energy_initial = (energy_initial - energy_ideal) / n_atoms * 1000.0
        delta_energy_final = (energy_final - energy_ideal) / n_atoms * 1000.0

        row = {
            "committee": label,
            "sigma_cartesian_A": sigma,
            "initial_rms_displacement_A": displacement_rms_initial,
            "initial_delta_energy_meV_atom": delta_energy_initial,
            "initial_force_rms_eV_A": force_rms_initial,
            "initial_force_max_eV_A": force_max_initial,
            "initial_coordination_mean": coord_initial["mean"],
            "initial_coordination_min": coord_initial["min"],
            "initial_coordination_max": coord_initial["max"],
            "initial_fraction_coordination_4": coord_initial["fraction_four"],
            "relaxation_converged": converged,
            "relaxation_steps": optimizer_steps,
            "final_delta_energy_meV_atom": delta_energy_final,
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

        print(f"\nSigma per componente cartesiana: {sigma:.3f} Å")
        print(f"  Spostamento RMS iniziale: {displacement_rms_initial:.5f} Å")
        print(f"  ΔE iniziale: {delta_energy_initial:+.6f} meV/atomo")
        print(f"  Forza RMS iniziale: {force_rms_initial:.5f} eV/Å")
        print(f"  Forza massima iniziale: {force_max_initial:.5f} eV/Å")
        print(
            f"  Coordinazione iniziale: media {coord_initial['mean']:.3f}; "
            f"atomi con 4 vicini {coord_initial['fraction_four']:.1%}"
        )
        print(f"  FIRE convergente: {converged}; passi: {optimizer_steps}")
        print(f"  ΔE finale: {delta_energy_final:+.6f} meV/atomo")
        print(f"  Forza massima finale: {force_max_final:.5e} eV/Å")
        print(f"  RMS finale rispetto al diamante ideale: {final_rms_from_ideal:.5f} Å")
        print(
            f"  Coordinazione finale: media {coord_final['mean']:.3f}; "
            f"atomi con 4 vicini {coord_final['fraction_four']:.1%}"
        )

    csv_path = OUTPUT_DIR / f"{label}_test2_atomic_perturbations.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot the energetic response, force reduction and structural recovery.
    x = np.array([row["initial_rms_displacement_A"] for row in rows])
    e_initial = np.array([row["initial_delta_energy_meV_atom"] for row in rows])
    e_final = np.array([row["final_delta_energy_meV_atom"] for row in rows])
    f_initial = np.array([row["initial_force_rms_eV_A"] for row in rows])
    f_final = np.array([row["final_force_rms_eV_A"] for row in rows])
    residual = np.array([
        row["final_rms_displacement_from_ideal_A"] for row in rows
    ])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(x, e_initial, "o-", label="Prima del rilassamento")
    axes[0].plot(x, e_final, "s-", label="Dopo il rilassamento")
    axes[0].axhline(0.0, color="grey", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Spostamento RMS iniziale [Å]")
    axes[0].set_ylabel("E − E(diamante ideale) [meV/atomo]")
    axes[0].set_title("Variazione energetica")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, f_initial, "o-", label="Prima del rilassamento")
    axes[1].plot(x, f_final, "s-", label="Dopo il rilassamento")
    axes[1].set_xlabel("Spostamento RMS iniziale [Å]")
    axes[1].set_ylabel("Forza RMS [eV/Å]")
    axes[1].set_title("Forze atomiche")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x, residual, "o-")
    axes[2].set_xlabel("Spostamento RMS iniziale [Å]")
    axes[2].set_ylabel("Spostamento RMS finale [Å]")
    axes[2].set_title("Ritorno alla geometria ideale")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"{label.upper()} — perturbazioni atomiche")
    fig.tight_layout()
    graph_path = OUTPUT_DIR / f"{label}_test2_atomic_perturbations.png"
    fig.savefig(graph_path, dpi=160)
    plt.close(fig)

    print(f"\nCSV: {csv_path}")
    print(f"Grafico: {graph_path}")
    return rows


# =============================================================================
# 5. MAIN
# =============================================================================

def main() -> None:
    print("TEST DI STABILITÀ DEL DIAMANTE CON I COMITATI MACE")
    print(f"Cartella dei risultati: {OUTPUT_DIR}")
    print("Parametri reticolari di equilibrio derivati dall'EOS precedente:")
    for label in ("fast", "accuracy"):
        print(
            f"  {label:8s}: a_eq = {A_EQ[label]:.6f} Å; "
            f"B0 = {B0_EOS_GPA[label]:.3f} GPa"
        )

    # Use the same random atomic displacements for Fast and Accuracy, so the
    # comparison is not biased by two different random geometries.
    perturbations = make_shared_perturbations(8 * N_REP**3)

    summaries = []
    for label in ("fast", "accuracy"):
        calc = make_calculator(label)

        test1_results = run_anisotropic_strain_test(label, calc)
        test2_rows = run_atomic_perturbation_test(label, calc, perturbations)

        summaries.append({
            **test1_results,
            "perturbation_cases_converged": sum(
                bool(row["relaxation_converged"]) for row in test2_rows
            ),
            "perturbation_cases_total": len(test2_rows),
            "maximum_final_force_eV_A": max(
                row["final_force_max_eV_A"] for row in test2_rows
            ),
            "maximum_final_rms_displacement_A": max(
                row["final_rms_displacement_from_ideal_A"] for row in test2_rows
            ),
        })

    summary_path = OUTPUT_DIR / "stability_test_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print("\n" + "=" * 78)
    print("RIEPILOGO FINALE")
    print("=" * 78)
    print("Comitato    C11-C12 [GPa]    C44 [GPa]    B0 EOS [GPa]    FIRE convergenti")
    for result in summaries:
        print(
            f"{result['committee']:10s}"
            f"{result['C11_minus_C12_clamped_GPa']:15.3f}"
            f"{result['C44_clamped_GPa']:13.3f}"
            f"{result['B0_EOS_GPa']:15.3f}"
            f"{result['perturbation_cases_converged']:10d}/"
            f"{result['perturbation_cases_total']}"
        )
        print(
            f"  Criteri positivi: B>0 {result['B_positive']}; "
            f"C11-C12>0 {result['C11_minus_C12_positive']}; "
            f"C44>0 {result['C44_positive']}"
        )
        print(
            f"  Massima forza finale: {result['maximum_final_force_eV_A']:.4e} eV/Å; "
            f"massimo scostamento RMS: {result['maximum_final_rms_displacement_A']:.5f} Å"
        )

    print(f"\nRiepilogo CSV: {summary_path}")
    print("Nota: Test 1 mantiene fisse le coordinate frazionarie (clamped-ion).")
    print("Nota: Test 2 rilassa le posizioni atomiche, mantenendo fissa la cella.")


if __name__ == "__main__":
    main()