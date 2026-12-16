#!/usr/bin/env python3
"""Validazione preliminare della dinamica del carbonio con comitati MACE.

Comandi:
  forcecheck : confronto forze analitiche con differenze finite di energia (CPU64)
  nve       : dinamica microcanonica, controllo energia totale
  nve-scan  : confronto NVE tra diversi passi temporali e IDENTICO stato iniziale
  nvt       : dinamica Langevin a temperatura nominale controllata

Gli output sono sempre sotto ~/Documents/tirocinio/NNIP/Tests/stability_tests.
Non esegue melt-quench, non pretende che un NVT caldo produca un liquido.
Il comitato completo di cinque reti è obbligatorio.
Versione CPU64: default CPU float64; --workers parallelizza nve-scan.
Energia NVE registrata a ogni passo, diagnostica strutturale a intervalli.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import csv
import json
import math
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from ase import units
from ase.build import bulk
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from ase.neighborlist import neighbor_list
from mace.calculators import MACECalculator

# ---------------------------------------------------------------------------
# PERCORSI — separiamo i modelli dai risultati dei test
# ---------------------------------------------------------------------------
MODEL_DIR = Path.home() / "Documents" / "tirocinio" / "NNIP" / "MACE"
OUTPUT_DIR = Path.home() / "Documents" / "tirocinio" / "NNIP" / "Tests" / "stability_tests"
SUITE_DIR = OUTPUT_DIR / "pre_meltquench_tests"
MODEL_FOLDERS = {
    "fast": MODEL_DIR / "fast_exploration_models",
    "accuracy": MODEL_DIR / "accuracy_exploration_models",
}
A_EQ = {"fast": 3.569947, "accuracy": 3.570611}  # Angstrom
EV_A3_TO_GPA = 160.21766208


def model_paths(committee: str) -> list[Path]:
    folder = MODEL_FOLDERS[committee]
    if not folder.is_dir():
        raise FileNotFoundError(f"Cartella dei modelli inesistente: {folder}")
    paths = sorted(x for x in folder.glob("pk_*") if x.is_file())
    if len(paths) != 5:
        raise RuntimeError(f"Servono esattamente 5 modelli, trovati {len(paths)} in {folder}")
    return paths


def calculator(committee: str, device: str, dtype: str) -> MACECalculator:
    """Comitato completo CPU64 da checkpoint originali, senza conversioni."""
    paths = model_paths(committee)
    if (device, dtype) != ("cpu", "float64"):
        raise ValueError("Il calcolatore richiede CPU float64")
    calc = MACECalculator(
        model_paths=[str(p) for p in paths], device="cpu", default_dtype="float64"
    )
    if calc.num_models != 5:
        raise RuntimeError("Il calcolatore non contiene tutti e cinque i modelli")
    print(f"Comitato {committee}: {calc.num_models}/5 modelli, cutoff={calc.r_max:.3f} Å")
    return calc


def initial_atoms(args):
    """Inizializzazione identica per tutti i dt del medesimo nve-scan."""
    if args.state:
        if args.density_g_cm3 is not None:
            raise ValueError("Non usare --density-g-cm3 insieme a --state: lo stato verrebbe modificato")
        atoms = read(str(args.state), index=-1)
        atoms.calc = None
        if not bool(np.all(atoms.pbc)):
            raise ValueError("Lo stato esterno non ha PBC nelle tre direzioni")
        if not np.array_equal(atoms.numbers, np.full(len(atoms), 6)):
            raise ValueError("Lo stato esterno deve contenere soltanto carbonio")
        if not atoms.has("momenta"):
            raise ValueError("Lo stato esterno deve contenere momenti atomici (momenta)")
        return atoms

    atoms = bulk("C", "diamond", a=A_EQ[args.committee], cubic=True).repeat((args.rep,) * 3)
    if args.density_g_cm3 is not None:
        if args.density_g_cm3 <= 0:
            raise ValueError("La densità deve essere positiva")
        # 1 u = 1.66053906660e-24 g; 1 Å³ = 1e-24 cm³.
        desired_volume_a3 = 1.66053906660 * np.sum(atoms.get_masses()) / args.density_g_cm3
        isotropic_scale = (desired_volume_a3 / atoms.get_volume()) ** (1.0 / 3.0)
        atoms.set_cell(atoms.cell * isotropic_scale, scale_atoms=True)
    rng = np.random.default_rng(args.seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature, rng=rng)
    # Elimina la traslazione globale senza alterare le posizioni.
    Stationary(atoms, preserve_temperature=False)
    # Riporta la temperatura iniziale a T, contando 3N-3 gradi di libertà.
    t_actual = kinetic_temperature(atoms)
    if t_actual <= 0.0:
        raise RuntimeError("Impossibile inizializzare una temperatura cinetica positiva")
    atoms.set_momenta(atoms.get_momenta() * np.sqrt(args.temperature / t_actual))
    return atoms


def kinetic_temperature(atoms) -> float:
    """Temperatura cinetica di moti interni: sottratta energia del centro di massa."""
    masses = atoms.get_masses()
    p = atoms.get_momenta()
    kinetic_total = float(atoms.get_kinetic_energy())
    kinetic_cm = float(np.sum(np.sum(p, axis=0) ** 2) / (2.0 * np.sum(masses)))
    dof = 3 * len(atoms) - 3
    return 2.0 * max(kinetic_total - kinetic_cm, 0.0) / (dof * units.kB)


def saved_atoms(atoms):
    """Evita di serializzare i parametri del calculator TorchScript in ASE .traj."""
    result = atoms.copy()
    result.calc = None
    return result


def unique_directory(parent: Path, label: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + label
    for suffix in range(1000):
        dest = parent / (stem if suffix == 0 else f"{stem}_{suffix}")
        try:
            dest.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return dest
    raise RuntimeError("Impossibile scegliere una directory unica")


def write_csv(path: Path, records: list[dict]):
    if not records:
        raise ValueError("Nessuna osservazione da scrivere")
    keys = list(dict.fromkeys(k for row in records for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def write_json(path: Path, data: dict):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)


def finite_or_none(value):
    value = float(value)
    return value if math.isfinite(value) else None


def committee_dispersion(calc, n_atoms: int):
    """Se MACE espone forces_comm [5,N,3], misura dispersione tra reti.

    L'assenza dei risultati dei singoli membri NON viene sostituita con zero.
    """
    members = calc.results.get("forces_comm")
    if members is None:
        return float("nan"), float("nan")
    members = np.asarray(members, dtype=float)
    if members.shape != (5, n_atoms, 3):
        return float("nan"), float("nan")
    spread_per_atom = np.sqrt(np.sum(np.var(members, axis=0, ddof=1), axis=1))
    return float(np.sqrt(np.mean(spread_per_atom**2))), float(np.max(spread_per_atom))


def minimum_separation(atoms):
    """Distanza minima in presenza di PBC, contando i vicini entro 3 Å."""
    distances = neighbor_list("d", atoms, 3.0)
    return float(np.min(distances)) if len(distances) else float("nan")


def coordination(atoms, cutoff):
    i = neighbor_list("i", atoms, cutoff)
    counts = np.bincount(i, minlength=len(atoms))
    return float(counts.mean()), float(np.mean(counts == 4))


def diagnostics(atoms, calc, step: int, dt_fs: float, coord_cutoff: float,
                *, measure_stress: bool, e0: float):
    """Un punto del log: energia, T interna, forze, geometria, incertezza comitato."""
    epot = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    ekin = float(atoms.get_kinetic_energy())
    etot = epot + ekin
    force_norms = np.linalg.norm(forces, axis=1)
    mean_z, frac_z4 = coordination(atoms, coord_cutoff)
    min_dist = minimum_separation(atoms)
    sprms, spmax = committee_dispersion(calc, len(atoms))
    pressure = float("nan")
    if measure_stress:
        # Include lo stress cinetico oltre a quello configurazionale.
        stress = np.asarray(atoms.get_stress(voigt=False, include_ideal_gas=True))
        pressure = -float(np.trace(stress)) / 3.0 * EV_A3_TO_GPA
    return {
        "step": step,
        "time_ps": step * dt_fs / 1000.0,
        "potential_energy_eV": epot,
        "kinetic_energy_eV": ekin,
        "total_energy_eV": etot,
        "delta_total_meV_atom": (etot - e0) / len(atoms) * 1000.0,
        "temperature_internal_K": kinetic_temperature(atoms),
        "max_force_eV_A": float(force_norms.max()),
        "rms_force_eV_A": float(np.sqrt(np.mean(force_norms**2))),
        "min_pair_distance_A": min_dist,
        "mean_coordination": mean_z,
        "fraction_fourfold": frac_z4,
        "committee_force_spread_rms_eV_A": sprms,
        "committee_force_spread_max_eV_A": spmax,
        "pressure_GPa": pressure,
    }


def check_observation(row, args):
    """Interrompe dinamiche evidentemente patologiche, senza etichettare i warning come errori DFT."""
    required = ["potential_energy_eV", "kinetic_energy_eV", "total_energy_eV",
                "temperature_internal_K", "max_force_eV_A", "min_pair_distance_A"]
    for key in required:
        if not np.isfinite(row[key]):
            raise RuntimeError(f"Valore non finito in {key}, passo {row['step']}")
    if row["min_pair_distance_A"] < args.abort_min_distance:
        raise RuntimeError(
            f"Atomi troppo vicini: d_min={row['min_pair_distance_A']:.3f} Å "
            f"< {args.abort_min_distance:.3f} Å; passo {row['step']}"
        )
    if row["max_force_eV_A"] > args.abort_max_force:
        raise RuntimeError(f"Forze eccessive al passo {row['step']}: {row['max_force_eV_A']:.2f} eV/Å")
    if row["temperature_internal_K"] > args.abort_max_temperature:
        raise RuntimeError(f"Temperatura eccessiva al passo {row['step']}: {row['temperature_internal_K']:.1f} K")


def plot_md(records, kind: str, path: Path, target_temperature: float):
    tt = np.array([r["time_ps"] for r in records])
    delta = np.array([r["delta_total_meV_atom"] for r in records])
    temperatures = np.array([r["temperature_internal_K"] for r in records])
    distances = np.array([r["min_pair_distance_A"] for r in records])
    spreads = np.array([r["committee_force_spread_rms_eV_A"] for r in records])

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    axs[0, 0].plot(tt, delta, marker=".", ms=2)
    axs[0, 0].set_ylabel(r"$[E_{tot}(t)-E_{tot}(0)]/N$ [meV/atomo]")
    axs[0, 0].set_title("Energia totale (in NVT non conservata)")
    axs[0, 1].plot(tt, temperatures, marker=".", ms=2)
    axs[0, 1].axhline(target_temperature, ls="--", lw=1, color="grey")
    axs[0, 1].set_ylabel("T cinetica interna [K]")
    axs[0, 1].set_title("Temperatura (3N-3 gradi di libertà)")
    axs[1, 0].plot(tt, distances, marker=".", ms=2)
    axs[1, 0].set_ylabel("Distanza minima [Å]")
    axs[1, 0].set_title("Controllo sovrapposizioni atomiche")
    axs[1, 1].plot(tt, spreads, marker=".", ms=2)
    axs[1, 1].set_ylabel("Disaccordo RMS forze [eV/Å]")
    axs[1, 1].set_title("Dispersione tra le cinque reti")
    for ax in axs.flat:
        ax.set_xlabel("Tempo [ps]")
        ax.grid(alpha=0.3)
    fig.suptitle(kind)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)



def rdf_from_trajectory(traj_path: Path, csv_path: Path, png_path: Path,
                        discard_fraction: float, n_bins: int = 70):
    """RDF isotropa grezza su frame salvati, escludendo la prima frazione.

    g(r)=n_coppie_orientate/[N*rho*volume_del_guscio]. Il cutoff è metà
    del più corto vettore di cella (per le celle cubiche utilizzate qui).
    Non è una caratterizzazione strutturale convergente con traiettorie brevi.
    """
    trajectory = Trajectory(str(traj_path), mode="r")
    if len(trajectory) < 2:
        trajectory.close()
        return
    start = int(len(trajectory) * discard_fraction)
    start = min(start, len(trajectory) - 1)
    first = trajectory[start]
    rmax = float(np.min(first.cell.lengths()) * 0.499)
    if rmax <= 0.0:
        trajectory.close()
        return
    edges = np.linspace(0.0, rmax, n_bins + 1)
    volume_shell = 4.0 * np.pi / 3.0 * (edges[1:]**3 - edges[:-1]**3)
    counts = np.zeros(n_bins, dtype=float)
    expected = np.zeros(n_bins, dtype=float)
    frames = 0
    for i in range(start, len(trajectory)):
        atoms = trajectory[i]
        distances = neighbor_list("d", atoms, rmax)
        counts += np.histogram(distances, bins=edges)[0]
        expected += len(atoms) * (len(atoms) / atoms.get_volume()) * volume_shell
        frames += 1
    trajectory.close()
    values = counts / np.maximum(expected, 1e-30)
    centers = 0.5 * (edges[:-1] + edges[1:])
    write_csv(csv_path, [{"r_A": float(r), "g_r": float(g), "frames_averaged": frames}
                         for r, g in zip(centers, values)])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(centers, values)
    ax.set_xlabel("Distanza r [Å]")
    ax.set_ylabel("g(r) (stima preliminare)")
    ax.set_title(f"RDF — {frames} frame, r max = {rmax:.2f} Å")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    plt.close(fig)


def analyze_md(records, mode: str, args, actual_duration_ps: float):
    n = len(records)
    time_ps = np.asarray([r["time_ps"] for r in records], dtype=float)
    deviations = np.asarray([r["delta_total_meV_atom"] for r in records], dtype=float)
    temps = np.asarray([r["temperature_internal_K"] for r in records], dtype=float)
    dists = np.asarray([r["min_pair_distance_A"] for r in records], dtype=float)
    spreads = np.asarray([r["committee_force_spread_rms_eV_A"] for r in records], dtype=float)
    pres = np.asarray([r["pressure_GPa"] for r in records], dtype=float)
    cut = max(0, min(n - 1, int(n * args.discard_fraction)))
    slope = float(np.polyfit(time_ps, deviations, 1)[0]) if n >= 3 else float("nan")
    summary = {
        "mode": mode,
        "samples": n,
        "duration_ps": actual_duration_ps,
        "delta_E_final_meV_atom": float(deviations[-1]),
        "delta_E_maxabs_meV_atom": float(np.max(np.abs(deviations))),
        "delta_E_peak_to_peak_meV_atom": float(np.ptp(deviations)),
        "delta_E_std_meV_atom": float(np.std(deviations)),
        "delta_E_slope_meV_atom_ps": finite_or_none(slope),
        "temperature_average_after_discard_K": float(np.mean(temps[cut:])),
        "temperature_std_after_discard_K": float(np.std(temps[cut:], ddof=1)) if len(temps[cut:]) > 1 else 0.0,
        "temperature_min_K": float(np.min(temps)),
        "temperature_max_K": float(np.max(temps)),
        "minimum_separation_A": float(np.min(dists)),
        "max_force_eV_A": float(np.max([r["max_force_eV_A"] for r in records])),
        "committee_spread_max_observed_eV_A": finite_or_none(max(r["committee_force_spread_max_eV_A"] for r in records if np.isfinite(r["committee_force_spread_max_eV_A"]))) if any(np.isfinite(r["committee_force_spread_max_eV_A"]) for r in records) else None,
        "committee_spread_mean_observed_eV_A": finite_or_none(np.nanmean(spreads)) if np.isfinite(spreads).any() else None,
        "pressure_mean_GPa": (float(np.mean(pres[cut:][np.isfinite(pres[cut:])])))
        if np.isfinite(pres[cut:]).any() else None,
    }
    if mode == "nve":
        # Parametro adimensionale su scala energetica cinetica, non rispetto a |Epot|.
        thermal_energy_meV_atom = 1.5 * units.kB * records[0]["temperature_internal_K"] * 1000.0
        summary["maximum_energy_error_over_thermal_scale"] = (
            summary["delta_E_maxabs_meV_atom"] / thermal_energy_meV_atom if thermal_energy_meV_atom > 0 else None
        )
    return summary


def run_md(args, calc, base_atoms, mode: str, dt_fs: float, duration_ps: float,
           out: Path, *, extra: dict | None = None):
    """Integratore su stato iniziale copiato, con osservazioni iniziali e finali."""
    out.mkdir(parents=True, exist_ok=False)
    atoms = saved_atoms(base_atoms)
    atoms.calc = calc
    nsteps = int(round(duration_ps * 1000.0 / dt_fs))
    if nsteps < 1:
        raise ValueError("La durata richiesta è inferiore a un singolo passo MD")
    actual_duration_ps = nsteps * dt_fs / 1000.0

    # Salva uno stato con posizioni, cella, momenti, SENZA calculator MACE.
    write(str(out / "initial_state.traj"), saved_atoms(atoms))
    target = float(args.temperature)
    if mode == "nve":
        dyn = VelocityVerlet(atoms, timestep=dt_fs * units.fs)
    elif mode == "nvt":
        if args.friction_fs <= 0.0:
            raise ValueError("La frizione di Langevin deve essere strettamente positiva")
        dyn = Langevin(
            atoms,
            timestep=dt_fs * units.fs,
            temperature_K=target,
            friction=args.friction_fs / units.fs,
            rng=np.random.default_rng(args.seed + 881),
            fixcm=False,  # termostato non vincolato; T interna esclude il moto CM
        )
    else:
        raise ValueError(f"Integratore non supportato: {mode}")

    # Cutoff di coordinazione relativo alla scala reticolare alla DENSITÀ corrente.
    # V/N=a^3/8 per il diamante convenzionale; non è un cutoff universale per liquidi.
    a_reference = (8.0 * atoms.get_volume() / len(atoms)) ** (1.0 / 3.0)
    coord_cutoff = a_reference * np.sqrt(3.0) / 4.0 * 1.20
    e0 = float(atoms.get_potential_energy()) + float(atoms.get_kinetic_energy())
    rows: list[dict] = []
    energy_rows: list[dict] = []
    logged: set[int] = set()
    written_steps: set[int] = set()
    traj = None if args.no_trajectory else Trajectory(str(out / "trajectory.traj"), mode="w")
    start = time.perf_counter()
    err = None

    def observe():
        step = int(dyn.nsteps)
        if step in logged:
            return
        if args.stress_every > 0:
            stress_flag = (len(rows) % args.stress_every == 0)
        else:
            stress_flag = False
        row = diagnostics(atoms, calc, step, dt_fs, coord_cutoff,
                          measure_stress=stress_flag, e0=e0)
        rows.append(row)
        logged.add(step)
        check_observation(row, args)
        if traj is not None and (step % args.traj_every == 0 or step == nsteps):
            if step not in written_steps:
                traj.write(saved_atoms(atoms))
                written_steps.add(step)
        if len(rows) % args.progress_every == 0:
            print(f"  step={step:6d}/{nsteps}  t={row['time_ps']:.3f} ps  "
                  f"T={row['temperature_internal_K']:.0f} K  "
                  f"ΔEtot/N={row['delta_total_meV_atom']:+.4f} meV/at  "
                  f"min d={row['min_pair_distance_A']:.3f} Å", flush=True)

    def observe_energy():
        step = int(dyn.nsteps)
        if energy_rows and energy_rows[-1]["step"] == step:
            return
        epot = float(atoms.get_potential_energy())
        ekin = float(atoms.get_kinetic_energy())
        if not np.isfinite(epot + ekin):
            raise RuntimeError(f"Energia non finita al passo {step}")
        energy_rows.append({"step": step, "time_ps": step * dt_fs / 1000.0,
                            "potential_energy_eV": epot, "kinetic_energy_eV": ekin,
                            "total_energy_eV": epot + ekin,
                            "delta_total_meV_atom": (epot + ekin - e0) / len(atoms) * 1000.0})

    def write_frame():
        step = int(dyn.nsteps)
        if traj is not None and step not in written_steps:
            traj.write(saved_atoms(atoms))
            written_steps.add(step)

    if mode == "nve":
        dyn.attach(observe_energy, interval=1)
    dyn.attach(observe, interval=args.log_every)
    if traj is not None:
        dyn.attach(write_frame, interval=args.traj_every)
    try:
        # Gli observer ASE vengono richiamati a nsteps=0 prima del primo passo.
        dyn.run(nsteps)
        observe()  # registra anche ultimo passo, se non multiplo di log_every
        write_frame()
        if mode == "nve":
            observe_energy()
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        print("ARRESTO CAUTELATIVO:", err, flush=True)
    finally:
        if traj is not None:
            traj.close()
        write(str(out / "last_state.traj"), saved_atoms(atoms))
        if rows:
            write_csv(out / "observations.csv", rows)
        if energy_rows:
            write_csv(out / "energy_every_step.csv", energy_rows)
        if traj is not None and len(written_steps) >= 1:
            try:
                rdf_from_trajectory(out / "trajectory.traj", out / "rdf.csv",
                                    out / "rdf.png", discard_fraction=args.discard_fraction)
            except Exception as rdf_exc:
                print(f"RDF non disponibile ({rdf_exc}); gli altri risultati restano validi")
        config = {
            "committee": args.committee, "n_models": 5, "device": args.device,
            "dtype": args.dtype, "threads": args.threads,
            "temperature_target_K": target, "initial_temperature_K": kinetic_temperature(base_atoms),
            "dt_fs": dt_fs, "duration_requested_ps": duration_ps,
            "duration_actual_ps": int(dyn.nsteps) * dt_fs / 1000.0, "steps_requested": nsteps,
            "steps_completed": int(dyn.nsteps), "seed": args.seed,
            "rep": args.rep, "num_atoms": len(atoms),
            "density_g_cm3": float(1.66053906660 * np.sum(atoms.get_masses()) / atoms.get_volume()),
            "coordination_cutoff_A": coord_cutoff,
            "friction_per_fs": args.friction_fs if mode == "nvt" else None,
            "stress_every_log_sample": args.stress_every,
            "log_every": args.log_every, "traj_every": args.traj_every,
            "langevin_fixcm": False if mode == "nvt" else None,
            "model_paths": [str(p) for p in model_paths(args.committee)],
            "error": err, "source_state": str(args.state) if args.state else None,
        }
        if extra:
            config.update(extra)
        write_json(out / "config.json", config)

    result = {
        "mode": mode, "dt_fs": dt_fs, "steps_completed": int(dyn.nsteps),
        "completed": err is None and int(dyn.nsteps) == nsteps, "error": err,
        "walltime_s": time.perf_counter() - start,
    }
    valid_rows = [r for r in rows if all(np.isfinite(r[k]) for k in (
        "potential_energy_eV", "kinetic_energy_eV", "total_energy_eV", "temperature_internal_K",
        "max_force_eV_A", "min_pair_distance_A"))]
    if valid_rows:
        result.update(analyze_md(valid_rows, mode, args, int(dyn.nsteps) * dt_fs / 1000.0))
        if energy_rows:
            t = np.asarray([r["time_ps"] for r in energy_rows])
            d = np.asarray([r["delta_total_meV_atom"] for r in energy_rows])
            result.update(delta_E_final_meV_atom=float(d[-1]),
                          delta_E_maxabs_meV_atom=float(np.max(np.abs(d))),
                          delta_E_peak_to_peak_meV_atom=float(np.ptp(d)),
                          delta_E_std_meV_atom=float(np.std(d)),
                          delta_E_slope_meV_atom_ps=float(np.polyfit(t,d,1)[0]) if len(t)>=3 else None,
                          energy_samples_every_step=len(d))
            scale = 1.5 * units.kB * valid_rows[0]["temperature_internal_K"] * 1000
            result["maximum_energy_error_over_thermal_scale"] = float(np.max(np.abs(d))/scale) if scale>0 else None
        plot_md(valid_rows, f"{mode.upper()} · {args.committee} · {args.device}/{args.dtype} · dt={dt_fs:g} fs",
                out / "diagnostics.png", target)
    write_json(out / "summary.json", result)
    return result, rows


def forcecheck(args, calc, atoms, out):
    if (args.device, args.dtype) != ("cpu", "float64"):
        raise ValueError("forcecheck richiede CPU float64 per differenze finite affidabili")
    # Configurazione leggermente distorta, così le forze non sono tutte nulle per simmetria.
    atoms = saved_atoms(atoms)
    rng = np.random.default_rng(args.seed + 37)
    atoms.positions += rng.normal(scale=0.025, size=atoms.positions.shape)
    atoms.calc = calc
    analytic = np.asarray(atoms.get_forces(), dtype=float)
    choices = rng.choice(3 * len(atoms), size=min(args.components, 3 * len(atoms)), replace=False)
    rows = []
    for idx in choices:
        i, axis = divmod(int(idx), 3)
        baseline = float(atoms.positions[i, axis])
        h = args.h_A
        atoms.positions[i, axis] = baseline + h
        eplus = float(atoms.get_potential_energy())
        atoms.positions[i, axis] = baseline - h
        eminus = float(atoms.get_potential_energy())
        atoms.positions[i, axis] = baseline
        fd_force = -(eplus - eminus) / (2.0 * h)
        value = float(analytic[i, axis])
        rows.append({
            "atom_index": i, "axis_index": axis, "h_A": h,
            "analytical_force_eV_A": value,
            "finite_difference_force_eV_A": float(fd_force),
            "absolute_error_eV_A": abs(fd_force - value),
            "relative_error_with_0p1_floor": abs(fd_force - value) / max(abs(value), 0.1),
        })
    write_csv(out / "forcecheck.csv", rows)
    summary = {
        "committee": args.committee, "mode": "forcecheck", "device": args.device,
        "dtype": args.dtype, "n_models": 5, "num_components": len(rows),
        "h_A": args.h_A,
        "mean_abs_error_eV_A": float(np.mean([r["absolute_error_eV_A"] for r in rows])),
        "max_abs_error_eV_A": float(np.max([r["absolute_error_eV_A"] for r in rows])),
    }
    write_json(out / "summary.json", summary)
    print(f"Forze: errore medio {summary['mean_abs_error_eV_A']:.3e}, "
          f"massimo {summary['max_abs_error_eV_A']:.3e} eV/Å")
    return summary


def scan_worker(args, state_path, dt, out):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    base = read(str(state_path), index=-1)
    base.calc = None
    calc = calculator(args.committee, "cpu", "float64")
    result, _ = run_md(args, calc, base, "nve", dt, args.duration_ps, out)
    return result


def nve_scan(args, calc, base_atoms, parent):
    dts = [float(v) for v in args.dt_list.split(",")]
    if not dts or any(v <= 0 or not math.isfinite(v) for v in dts):
        raise ValueError("--dt-list richiede una lista di valori positivi in fs")
    if len(set(dts)) != len(dts):
        raise ValueError("Passi temporali duplicati")
    rows = []
    if args.workers > 1:
        # spawn evita fork di PyTorch su macOS; ogni processo carica 5 modelli.
        with ProcessPoolExecutor(max_workers=min(args.workers, len(dts)),
                                 mp_context=mp.get_context("spawn")) as pool:
            futures = [(dt, pool.submit(scan_worker, args, parent / "shared_initial_state.traj",
                                        dt, parent / f"dt_{str(dt).replace('.', 'p')}fs"))
                       for dt in dts]
            for dt, future in futures:
                try:
                    rows.append(future.result())
                except Exception as exc:
                    rows.append({"mode": "nve", "dt_fs": dt, "completed": False,
                                 "error": f"{type(exc).__name__}: {exc}"})
    else:
        for dt in dts:
            name = f"dt_{str(dt).replace('.', 'p')}fs"
            print(f"\n=== NVE dt={dt:g} fs, durata {args.duration_ps} ps ===", flush=True)
            summary, _ = run_md(args, calc, base_atoms, "nve", dt,
                                args.duration_ps, parent / name)
            rows.append(summary)
    write_csv(parent / "nve_scan_summary.csv", rows)
    write_json(parent / "nve_scan_summary.json", {"runs": rows})
    fig, ax = plt.subplots(figsize=(8, 5))
    for row in rows:
        dt = row["dt_fs"]
        name = f"dt_{str(dt).replace('.', 'p')}fs"
        path = parent / name / "energy_every_step.csv"
        if not path.exists():
            continue
        t, e = [], []
        with path.open(newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                t.append(float(r["time_ps"]))
                e.append(float(r["delta_total_meV_atom"]))
        ax.plot(t, e, label=f"dt={dt:g} fs")
    ax.axhline(0.0, color="grey", lw=0.8)
    ax.set_xlabel("Tempo [ps]")
    ax.set_ylabel(r"$[E_{tot}(t)-E_{tot}(0)]/N$ [meV/atomo]")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(parent / "nve_scan_comparison.png", dpi=160)
    plt.close(fig)
    return rows


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--committee", choices=tuple(MODEL_FOLDERS), default="fast")
        p.add_argument("--device", choices=("cpu",), default="cpu")
        p.add_argument("--dtype", choices=("float64",), default="float64")
        p.add_argument("--threads", type=int, default=4, help="Thread PyTorch per processo")
        p.add_argument("--seed", type=int, default=17)
        p.add_argument("--rep", type=int, default=2, help="Ripetizioni della cella convenzionale lungo ogni asse")
        p.add_argument("--density-g-cm3", type=float, default=None,
                       help="Densità desiderata [g/cm³], tramite ridimensionamento isotropo iniziale; non con --state")
        p.add_argument("--temperature", type=float, default=300.0,
                       help="T iniziale in NVE; T di bagno in NVT [K]")
        p.add_argument("--state", type=Path, default=None,
                       help="File .traj ASE con posizioni, PBC e momenti per ripartire dallo STESSO stato")
        p.add_argument("--log-every", type=int, default=10, help="Intervallo fra campioni dei dati [passi]")
        p.add_argument("--traj-every", type=int, default=50, help="Intervallo fra frame .traj [passi]")
        p.add_argument("--no-trajectory", action="store_true", help="Non salvare la traiettoria; conserva stati iniziale/finale")
        p.add_argument("--stress-every", type=int, default=5,
                       help="Pressione ogni N campioni, 0 per disattivare")
        p.add_argument("--progress-every", type=int, default=10,
                       help="Stampa ogni N campioni")
        p.add_argument("--abort-min-distance", type=float, default=0.95, help="Arresta se r_min < valore [Å]")
        p.add_argument("--abort-max-force", type=float, default=300.0, help="Arresta se max F > valore [eV/Å]")
        p.add_argument("--abort-max-temperature", type=float, default=15000.0, help="Arresta se T cinetica supera valore [K]")
        p.add_argument("--discard-fraction", type=float, default=0.30,
                       help="Prima frazione di campioni esclusa dalle medie T e pressione")

    a = sub.add_parser("forcecheck", help="Verifica F = -grad E mediante differenze finite su CPU64")
    common(a)
    a.add_argument("--components", type=int, default=6)
    a.add_argument("--h-A", type=float, default=0.001)

    a = sub.add_parser("nve", help="Una NVE con dt e durata assegnati")
    common(a)
    a.add_argument("--dt-fs", type=float, default=0.5)
    a.add_argument("--duration-ps", type=float, default=0.2)

    a = sub.add_parser("nve-scan", help="Confronta diversi dt sullo STESSO stato iniziale")
    common(a)
    a.add_argument("--dt-list", type=str, default="0.25,0.5,1.0")
    a.add_argument("--workers", type=int, default=1, help="Processi indipendenti per i diversi dt (solo CPU64)")
    a.add_argument("--duration-ps", type=float, default=0.2)

    a = sub.add_parser("nvt", help="Langevin NVT, cella fissa, comitato completo")
    common(a)
    a.add_argument("--dt-fs", type=float, default=0.5)
    a.add_argument("--duration-ps", type=float, default=0.5)
    a.add_argument("--friction-fs", type=float, default=0.005,
                   help="Coeff. attrito γ in 1/fs (tempo caratteristico 1/γ)")
    return parser


def main():
    args = build_parser().parse_args()
    if (args.device, args.dtype) != ("cpu", "float64"):
        raise ValueError("Questa versione è dedicata a CPU float64")
    if args.threads < 1 or args.rep < 1 or args.log_every < 1 or args.traj_every < 1:
        raise ValueError("threads, rep, log-every e traj-every devono essere >=1")
    if args.progress_every < 1 or args.stress_every < 0:
        raise ValueError("progress-every >=1, stress-every >=0")
    if not 0 <= args.discard_fraction < 1:
        raise ValueError("discard-fraction deve essere in [0,1)")
    if args.density_g_cm3 is not None and (not math.isfinite(args.density_g_cm3) or args.density_g_cm3 <= 0):
        raise ValueError("--density-g-cm3 deve essere una densità finita positiva")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("Temperatura in kelvin positiva richiesta")
    if args.command == "forcecheck" and (args.device != "cpu" or args.dtype != "float64"):
        raise ValueError("forcecheck deve usare --device cpu --dtype float64")
    if args.command == "forcecheck" and (args.components < 1 or not math.isfinite(args.h_A) or args.h_A <= 0):
        raise ValueError("components e h-A devono essere positivi")
    if args.command == "nvt" and (not math.isfinite(args.friction_fs) or args.friction_fs <= 0):
        raise ValueError("La frizione NVT deve essere positiva")
    if args.command in ("nve", "nvt") and (not math.isfinite(args.dt_fs) or not math.isfinite(args.duration_ps) or args.dt_fs <= 0 or args.duration_ps <= 0):
        raise ValueError("dt-fs e duration-ps devono essere positivi")
    if args.command == "nve-scan" and (not math.isfinite(args.duration_ps) or args.duration_ps <= 0):
        raise ValueError("duration-ps deve essere positivo")

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(args.threads)  # inherited by spawned workers
    workers = getattr(args, "workers", 1)
    if args.threads * workers > (os.cpu_count() or 1):
        warnings.warn("workers * threads exceeds available logical CPUs: possible oversubscription")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    base = initial_atoms(args)
    print(f"Sistema: {len(base)} atomi, V={base.get_volume():.3f} Å³, "
          f"T0={kinetic_temperature(base):.2f} K; 5 reti obbligatorie")
    if args.command == "nve-scan" and args.workers < 1:
        raise ValueError("--workers deve essere >= 1")
    if args.command == "nve-scan" and args.workers > 1 and (args.device, args.dtype) != ("cpu", "float64"):
        raise ValueError("Scansione parallela disponibile solo su CPU64")
    calc = None if args.command == "nve-scan" and args.workers > 1 else calculator(args.committee, args.device, args.dtype)
    parent = SUITE_DIR / args.command / args.committee / f"{args.device}_{args.dtype}"
    label = f"T{args.temperature:g}_seed{args.seed}_N{len(base)}"
    dest = unique_directory(parent, label)
    print("Output:", dest, flush=True)
    write(str(dest / "shared_initial_state.traj"), saved_atoms(base))
    if args.command == "forcecheck":
        forcecheck(args, calc, base, dest)
    elif args.command == "nve-scan":
        scan = nve_scan(args, calc, base, dest)
        if not all(row["completed"] for row in scan):
            raise SystemExit("Scan NVE interrotto; vedere summary e osservazioni")
    elif args.command in ("nve", "nvt"):
        summary, _ = run_md(args, calc, base, args.command, args.dt_fs,
                            args.duration_ps, dest / "run")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if not summary["completed"]:
            raise SystemExit("Dinamica interrotta; dati parziali salvati")
    print("Fine. Output salvati in:", dest)


if __name__ == "__main__":
    main()
