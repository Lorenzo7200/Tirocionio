#!/usr/bin/env python3
"""Stress and equation-of-state test for the Fast and Accuracy MACE committees.

The script evaluates a 64-atom cubic diamond supercell, measures the stress at
A_REF, then scans the lattice parameter and fits a Birch-Murnaghan EOS.
"""

from pathlib import Path
import csv
import sys

import numpy as np
import matplotlib.pyplot as plt

from ase.build import bulk
from ase.eos import EquationOfState
from mace.calculators import MACECalculator


# -----------------------------------------------------------------------------
# User paths and numerical settings
# -----------------------------------------------------------------------------
BASE_DIR = Path.home() / "Documents" / "tirocinio" / "NNIP" / "MACE"
COMMITTEE_DIRS = {
    "fast": BASE_DIR / "fast_exploration_models",
    "accuracy": BASE_DIR / "accuracy_exploration_models",
}

A_REF = 3.567  # reference diamond lattice parameter [Angstrom]
A_SCAN = np.linspace(3.48, 3.66, 13)  # EOS scan [Angstrom]
N_REP = 2  # 2x2x2 conventional cells: 8*8 = 64 atoms
N_ATOMS_CONVENTIONAL = 8
DEVICE = "cpu"
EV_A3_TO_GPA = 160.21766208

OUTPUT_DIR = Path.home() / "Documents" / "tirocinio" / "NNIP" / "Tests" / "eos_tests"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_model_paths(folder: Path, label: str) -> list[Path]:
    """Return exactly five extracted committee members from a folder."""
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Cartella {label!r} non trovata: {folder}\n"
            "Controlla COMMITTEE_DIRS all'inizio dello script."
        )

    paths = sorted(p for p in folder.glob("pk_*") if p.is_file())
    if len(paths) != 5:
        raise RuntimeError(
            f"Il comitato {label!r} dovrebbe contenere 5 file pk_*, "
            f"ma ne ho trovati {len(paths)} in {folder}."
        )
    return paths


def make_diamond(a: float):
    """Build a periodic 64-atom cubic diamond supercell at lattice parameter a."""
    return bulk("C", "diamond", a=float(a), cubic=True).repeat((N_REP,) * 3)


def evaluate_committee(label: str, folder: Path) -> dict:
    model_paths = get_model_paths(folder, label)
    print("\n" + "=" * 76)
    print(f"COMITATO: {label.upper()}")
    print("=" * 76)
    print(f"Modelli trovati: {len(model_paths)}")
    for p in model_paths:
        print(f"  - {p.name}")

    # One MACE calculator averages predictions from all five models.
    calc = MACECalculator(
        model_paths=[str(p) for p in model_paths],
        device=DEVICE,
    )
    print(f"Modelli caricati: {calc.num_models}; cutoff: {calc.r_max:.3f} Å")

    # -------------------------------------------------------------------------
    # A) Stress and forces at the reference lattice parameter
    # -------------------------------------------------------------------------
    atoms_ref = make_diamond(A_REF)
    atoms_ref.calc = calc

    energy_ref = atoms_ref.get_potential_energy()
    forces_ref = atoms_ref.get_forces()
    stress_ref = atoms_ref.get_stress(voigt=False)  # eV / Å^3, 3x3 tensor

    pressure_ref = -np.trace(stress_ref) / 3.0  # eV / Å^3
    pressure_ref_gpa = pressure_ref * EV_A3_TO_GPA
    force_max_ref = np.linalg.norm(forces_ref, axis=1).max()

    energy_var_ref = calc.results.get("energy_var")
    energy_sigma_per_atom = (
        np.sqrt(max(float(energy_var_ref), 0.0)) / len(atoms_ref)
        if energy_var_ref is not None
        else float("nan")
    )

    print(f"\nConfigurazione di riferimento: a = {A_REF:.6f} Å")
    print(f"Energia per atomo: {energy_ref / len(atoms_ref):.10f} eV/atomo")
    print(f"Forza massima: {force_max_ref:.4e} eV/Å")
    print("Tensore degli stress [eV/Å^3]:")
    print(np.array2string(stress_ref, precision=8, suppress_small=False))
    print(f"Stress idrostatico medio: {np.trace(stress_ref) / 3.0:.8e} eV/Å^3")
    print(f"Pressione (convenzione ASE): {pressure_ref_gpa:.6f} GPa")
    if np.isfinite(energy_sigma_per_atom):
        print(
            "Disaccordo energetico del comitato: "
            f"{energy_sigma_per_atom * 1000:.6f} meV/atomo (1 sigma)"
        )

    # -------------------------------------------------------------------------
    # B) Energy-volume scan
    # -------------------------------------------------------------------------
    volumes = []
    energies = []
    pressures_gpa = []
    force_max_values = []
    committee_sigma_mev = []

    print("\nScansione EOS:")
    print(" a [Å]       E/N [eV]       pressione [GPa]    max|F| [eV/Å]")

    for a in A_SCAN:
        atoms = make_diamond(a)
        atoms.calc = calc

        energy = atoms.get_potential_energy()
        stress = atoms.get_stress(voigt=False)
        forces = atoms.get_forces()

        volume = atoms.get_volume()
        pressure_gpa = (-np.trace(stress) / 3.0) * EV_A3_TO_GPA
        max_force = np.linalg.norm(forces, axis=1).max()

        energy_var = calc.results.get("energy_var")
        sigma_mev = (
            np.sqrt(max(float(energy_var), 0.0)) / len(atoms) * 1000.0
            if energy_var is not None
            else float("nan")
        )

        volumes.append(volume)
        energies.append(energy)
        pressures_gpa.append(pressure_gpa)
        force_max_values.append(max_force)
        committee_sigma_mev.append(sigma_mev)

        print(
            f"{a:8.5f}  {energy / len(atoms):14.8f}  "
            f"{pressure_gpa:14.6f}  {max_force:14.4e}"
        )

    volumes = np.asarray(volumes)
    energies = np.asarray(energies)
    pressures_gpa = np.asarray(pressures_gpa)
    force_max_values = np.asarray(force_max_values)
    committee_sigma_mev = np.asarray(committee_sigma_mev)

    # Save raw scan data so it can be examined independently of the fit.
    csv_path = OUTPUT_DIR / f"{label}_diamond_eos.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "a_A", "volume_A3", "energy_total_eV", "energy_per_atom_eV",
            "pressure_GPa", "max_force_eV_per_A",
            "committee_energy_sigma_meV_per_atom",
        ])
        for a, v, e, p, fm, sig in zip(
            A_SCAN, volumes, energies, pressures_gpa,
            force_max_values, committee_sigma_mev,
        ):
            writer.writerow([a, v, e, e / 64.0, p, fm, sig])

    # -------------------------------------------------------------------------
    # C) Birch-Murnaghan fit
    # -------------------------------------------------------------------------
    min_index = int(np.argmin(energies))
    a_equilibrium = float("nan")
    e0_per_atom = float("nan")
    bulk_modulus_gpa = float("nan")
    fit_ok = False

    if min_index in (0, len(A_SCAN) - 1):
        print(
            "\nATTENZIONE: il minimo dell'energia cade a un estremo della scansione. "
            "L'intervallo A_SCAN va ampliato; non considero affidabile un fit EOS."
        )
    else:
        eos = EquationOfState(volumes, energies, eos="birchmurnaghan")
        v0, e0, bulk_modulus = eos.fit(warn=False)

        # The 2x2x2 supercell contains eight conventional cubic cells.
        n_conventional_cells = len(make_diamond(A_REF)) / N_ATOMS_CONVENTIONAL
        a_equilibrium = (v0 / n_conventional_cells) ** (1.0 / 3.0)
        e0_per_atom = e0 / 64.0
        bulk_modulus_gpa = bulk_modulus * EV_A3_TO_GPA

        if volumes.min() < v0 < volumes.max():
            fit_ok = True
            print("\nFit Birch-Murnaghan:")
            print(f"Parametro reticolare di equilibrio: {a_equilibrium:.6f} Å")
            print(f"Energia minima: {e0_per_atom:.10f} eV/atomo")
            print(f"Modulo di comprimibilità: {bulk_modulus_gpa:.3f} GPa")
        else:
            print(
                "\nATTENZIONE: il volume ottimale del fit è fuori dall'intervallo "
                "campionato. Amplia A_SCAN e ripeti il test."
            )

        # ASE provides the fitted EOS curve for plotting.
        fig_eos = plt.figure(figsize=(7, 5))
        eos.plot(show=False, ax=fig_eos.add_subplot(111))
        fig_eos.tight_layout()
        fig_eos.savefig(OUTPUT_DIR / f"{label}_birch_murnaghan.png", dpi=160)
        plt.close(fig_eos)

    # Plot the raw energy scan and pressure scan.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(A_SCAN, (energies - energies.min()) * 1000.0 / 64.0, "o-")
    axes[0].set_xlabel("Parametro reticolare a [Å]")
    axes[0].set_ylabel("E - Emin [meV/atomo]")
    axes[0].set_title(f"{label}: scansione energetica")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(A_SCAN, pressures_gpa, "o-")
    axes[1].axhline(0.0, linestyle="--", linewidth=1)
    axes[1].set_xlabel("Parametro reticolare a [Å]")
    axes[1].set_ylabel("Pressione [GPa]")
    axes[1].set_title(f"{label}: pressione idrostatica")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{label}_diamond_scan.png", dpi=160)
    plt.close(fig)

    print(f"\nDati CSV salvati in: {csv_path}")
    print(f"Grafici salvati in: {OUTPUT_DIR}")

    return {
        "label": label,
        "energy_ref_per_atom": energy_ref / len(atoms_ref),
        "pressure_ref_gpa": pressure_ref_gpa,
        "force_max_ref": force_max_ref,
        "a_equilibrium": a_equilibrium,
        "e0_per_atom": e0_per_atom,
        "bulk_modulus_gpa": bulk_modulus_gpa,
        "fit_ok": fit_ok,
    }


def main() -> int:
    print("Test MACE: stress e curva energia-volume del diamante")
    print(f"Cartella risultati: {OUTPUT_DIR}")
    print(f"Intervallo di scansione: {A_SCAN[0]:.3f}–{A_SCAN[-1]:.3f} Å")

    summaries = []
    for label, folder in COMMITTEE_DIRS.items():
        summaries.append(evaluate_committee(label, folder))

    print("\n" + "=" * 76)
    print("CONFRONTO FINALE")
    print("=" * 76)
    print("Comitato       P(a=3.567) [GPa]    a_eq [Å]       B0 [GPa]")
    for result in summaries:
        aeq = f"{result['a_equilibrium']:.6f}" if result["fit_ok"] else "non stimato"
        b0 = f"{result['bulk_modulus_gpa']:.3f}" if result["fit_ok"] else "non stimato"
        print(
            f"{result['label']:<14} "
            f"{result['pressure_ref_gpa']:>14.6f}    "
            f"{aeq:>12}    {b0:>10}"
        )

    print("\nInterpretazione:")
    print("- Forze quasi nulle sul diamante perfetto sono attese per simmetria.")
    print("- La pressione a a=3.567 Å dice se la cella è idrostaticamente compressa/tirata.")
    print("- a_eq dal fit EOS stima il parametro reticolare che minimizza E(V).")
    print("- Se il minimo non è interno alla scansione, ampliare A_SCAN e ripetere.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERRORE: {exc}", file=sys.stderr)
        raise
