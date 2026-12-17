#!/usr/bin/env python3
"""Benchmark CPU64 del comitato completo, non modifica i test precedenti.

Esempi (dalla root tirocinio):
 python NNIP/Tests/mace_cpu_benchmark.py --sizes 64
 python NNIP/Tests/mace_cpu_benchmark.py --sizes 64,128,216
 python NNIP/Tests/mace_cpu_benchmark.py --state /path/last_state.traj

Confronta MACE standard e ParallelMACECalculator (sempre cinque modelli).
Misura energia/forze, costo supplementare dello stress e equivalenza numerica.
NVE breve: confronto del vincitore valido e del miglior standard, sul primo N.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import platform
import time
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import torch
from ase import units
from ase.build import bulk
from ase.io import read, write
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from mace.calculators import MACECalculator
from mace_parallel_calculator import (ParallelMACECalculator, configure_threads,
                                      model_paths, MODEL_DIR, OUTPUT_DIR, A_EQ)

# nome, backend, processi, thread per processo, politica stress
DEFAULT_CASES = [(f'standard_t{t}', 'standard', 1, t, 'always') for t in (1, 2, 4, 6, 8, 12)] + [
    *[(f'local_t{t}_lazy', 'parallel', 1, t, 'on-demand') for t in (2, 4, 8, 12)],
    ('parallel_2x6', 'parallel', 2, 6, 'always'),
    ('parallel_3x4', 'parallel', 3, 4, 'always'),
    ('parallel_5x1', 'parallel', 5, 1, 'always'),
    ('parallel_5x2', 'parallel', 5, 2, 'always'),
    ('parallel_3x4_lazy', 'parallel', 3, 4, 'on-demand'),
    ('parallel_5x1_lazy', 'parallel', 5, 1, 'on-demand'),
    ('parallel_5x2_lazy', 'parallel', 5, 2, 'on-demand'),
]
SIZES = {64: (2, 2, 2), 128: (2, 2, 4), 216: (3, 3, 3)}
# Tolleranze assolute conservative per equivalenza CPU64, non accuratezza DFT.
TOLS = {'energy': 1e-6, 'energies': 1e-6, 'forces': 1e-7, 'forces_comm': 1e-7,
        'energy_var': 1e-6, 'stress': 1e-8, 'stress_var': 1e-8}


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def save_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def pkg_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return 'unknown'


def make_calc(case, paths):
    _, backend, workers, threads, mode = case
    configure_threads(threads)
    if backend == 'standard':
        calc = MACECalculator(model_paths=paths, device='cpu', default_dtype='float64')
        if calc.num_models != 5:
            raise RuntimeError('Comitato standard incompleto')
        return calc
    return ParallelMACECalculator(paths, workers=workers, threads=threads, stress_mode=mode)


def close_calc(calc):
    if hasattr(calc, 'close'):
        calc.close()


def snapshot(calc, keys):
    result = {}
    for key in keys:
        if key not in calc.results:
            raise RuntimeError(f'Risultato mancante: {key}')
        value = np.array(calc.results[key], dtype=np.float64, copy=True)
        if not np.all(np.isfinite(value)):
            raise RuntimeError(f'Risultato non finito: {key}')
        result[key] = value
    return result


def compare(actual, reference, errors):
    for key, a in actual.items():
        b = reference[key]
        if a.shape != b.shape:
            raise RuntimeError(f'Shape diversa per {key}: {a.shape} vs {b.shape}')
        errors[key] = max(errors.get(key, 0.0), float(np.max(np.abs(a - b))))


def geometries(args, n):
    if args.state:
        base = read(str(args.state), index=-1)
    else:
        base = bulk('C', 'diamond', a=A_EQ[args.committee], cubic=True).repeat(SIZES[n])
    base.calc = None
    if not np.all(base.pbc) or not np.all(base.numbers == 6):
        raise ValueError('Serve una struttura periodica di solo carbonio')
    rng = np.random.default_rng(args.seed + n)
    frames = []
    for i in range(args.warmup + args.repeats):
        a = base.copy()
        # Configurazioni identiche per tutti i backend; non riusare la cache.
        displacement = rng.normal(0.0, args.sigma_A, size=(len(a), 3))
        displacement -= displacement.mean(axis=0)
        a.positions += displacement
        frames.append(a)
    # Stato comune per NVE, incluso eventuale momento salvato nella NVT.
    initial = base.copy()
    if not args.state or not initial.has('momenta'):
        MaxwellBoltzmannDistribution(initial, temperature_K=args.temperature,
                                    rng=np.random.default_rng(args.seed))
        Stationary(initial, preserve_temperature=False)
    return frames, initial


def evaluate(atoms, calc, stress):
    atoms.calc = calc
    forces = atoms.get_forces()
    energy = atoms.get_potential_energy()
    if stress:
        atoms.get_stress()
    if forces.shape != (len(atoms), 3) or not np.isfinite(energy):
        raise RuntimeError('Output energia/forze invalido')


def references(paths, frames):
    calc = make_calc(('reference', 'standard', 1, 4, 'always'), paths)
    refs = []
    try:
        for frame in frames:
            a = frame.copy()
            evaluate(a, calc, True)
            refs.append(snapshot(calc, TOLS))
    finally:
        close_calc(calc)
    return refs


def benchmark_case(case, paths, frames, refs, args):
    name, backend, workers, threads, mode = case
    row = dict(case=name, backend=backend, workers=workers, threads=threads,
               stress_mode=mode, atoms=len(frames[0]), valid=False)
    details, errors = [], {}
    start = time.perf_counter()
    calc = make_calc(case, paths)
    row['load_s'] = time.perf_counter() - start
    try:
        force_times, extra_times = [], []
        basic_keys = [k for k in TOLS if k not in ('stress', 'stress_var')]
        for i, (frame, ref) in enumerate(zip(frames, refs)):
            a = frame.copy()
            a.calc = calc
            t = time.perf_counter()
            evaluate(a, calc, False)
            elapsed = time.perf_counter() - t
            # Test anche il percorso senza stress, prima di richiederlo.
            compare(snapshot(calc, basic_keys), ref, errors)
            if mode == 'on-demand' and 'stress' in calc.results:
                raise RuntimeError('Stress inatteso in cache dopo una nuova geometria')
            # Stress su ogni configurazione per validazione, ma il suo costo
            # viene misurato separatamente dal normale passo MD.
            t = time.perf_counter()
            a.get_stress()
            extra = time.perf_counter() - t
            compare(snapshot(calc, TOLS), ref, errors)
            if backend == 'parallel':
                count = calc.evaluations
                a.get_stress(); a.get_forces(); a.get_potential_energy()
                if count != calc.evaluations:
                    raise RuntimeError('Cache ASE non riutilizzata')
                if calc.results['forces_comm'].shape != (5, len(a), 3):
                    raise RuntimeError('forces_comm incompleto')
                if not np.allclose(calc.results['forces'], calc.results['forces_comm'].mean(axis=0), rtol=0, atol=1e-12):
                    raise RuntimeError('Media del comitato incoerente')
                # Controlla coerenza del disaccordo (deviazione vettoriale).
                spread = np.sqrt(np.var(calc.results['forces_comm'], axis=0, ddof=1).sum(axis=1))
                expected = np.sqrt(np.var(ref['forces_comm'], axis=0, ddof=1).sum(axis=1))
                errors['spread'] = max(errors.get('spread', 0.), float(np.max(np.abs(spread-expected))))
            if i >= args.warmup:
                force_times.append(elapsed)
                extra_times.append(extra)
                details.append(dict(case=name, atoms=len(a), sample=i-args.warmup,
                                    force_energy_s=elapsed, stress_extra_s=extra))
        # Esempio: uno stress ogni 50 passi, richiesto DOPO energia/forze.
        # Per lazy equivale a una valutazione aggiuntiva ogni 50 passi.
        row.update(force_energy_mean_s=float(np.mean(force_times)),
                   force_energy_median_s=float(np.median(force_times)),
                   force_energy_min_s=float(np.min(force_times)),
                   force_energy_max_s=float(np.max(force_times)),
                   stress_extra_mean_s=float(np.mean(extra_times)),
                   estimated_step_s=float(np.mean(force_times) + np.mean(extra_times)/args.stress_every))
        if backend == 'parallel':
            row.update(committee_evaluations=calc.evaluations, stress_evaluations=calc.stress_evaluations)
        row.update({f'max_abs_diff_{key}': val for key, val in errors.items()})
        row['valid'] = all(errors[k] <= tol for k, tol in TOLS.items()) and errors.get('spread', 0.) <= 1e-7
        if not row['valid']:
            row['error'] = 'Differenze superiori alle tolleranze di equivalenza'
    finally:
        close_calc(calc)
    return row, details


def nve(case, paths, initial, args):
    calc = make_calc(case, paths)
    try:
        a = initial.copy(); a.calc = calc
        dyn = VelocityVerlet(a, timestep=args.dt_fs*units.fs)
        n = len(a)
        records, positions, momenta, forces = [], [], [], []
        e0 = a.get_potential_energy() + a.get_kinetic_energy()
        start = time.perf_counter()
        for step in range(args.nve_steps+1):
            if step:
                dyn.run(1)
            e = float(a.get_potential_energy() + a.get_kinetic_energy())
            records.append(dict(step=step, time_fs=step*args.dt_fs, total_energy_eV=e,
                                delta_total_meV_atom=(e-e0)*1000/n))
            positions.append(a.positions.copy()); momenta.append(a.get_momenta().copy())
            forces.append(a.get_forces().copy())
        return records, np.array(positions), np.array(momenta), np.array(forces), time.perf_counter()-start
    finally:
        close_calc(calc)


def nve_validation(out, paths, initial, baseline, winner, args):
    ref = nve(baseline, paths, initial, args)
    test = nve(winner, paths, initial, args)
    save_csv(out/'nve_standard.csv', ref[0]); save_csv(out/'nve_selected.csv', test[0])
    d1 = np.array([r['delta_total_meV_atom'] for r in ref[0]])
    d2 = np.array([r['delta_total_meV_atom'] for r in test[0]])
    result = dict(standard=baseline[0], selected=winner[0], atoms=len(initial), steps=args.nve_steps,
                  dt_fs=args.dt_fs, standard_walltime_s=ref[4], selected_walltime_s=test[4],
                  standard_max_energy_error_meV_atom=float(np.max(np.abs(d1))),
                  selected_max_energy_error_meV_atom=float(np.max(np.abs(d2))),
                  max_energy_trace_diff_meV_atom=float(np.max(np.abs(d1-d2))),
                  max_position_diff_A=float(np.max(np.abs(ref[1]-test[1]))),
                  max_momentum_diff_ASE=float(np.max(np.abs(ref[2]-test[2]))),
                  max_force_diff_eV_A=float(np.max(np.abs(ref[3]-test[3]))))
    # Breve controllo di regressione, non prova di convergenza di una lunga MD.
    result['valid'] = (result['max_energy_trace_diff_meV_atom'] <= 1e-4 and
                       result['max_position_diff_A'] <= 1e-6 and
                       result['max_momentum_diff_ASE'] <= 1e-5 and
                       result['max_force_diff_eV_A'] <= 1e-6)
    save_json(out/'nve_validation.json', result)
    print('NVE equivalenza:', json.dumps(result, indent=2), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--committee', choices=tuple(A_EQ), default='fast')
    p.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    p.add_argument('--sizes', default='64', help='64,128,216; 128 = cella 2x2x4')
    p.add_argument('--state', type=Path, help='Usa una struttura .traj esistente al posto delle sizes')
    p.add_argument('--cases', default='all', help='Nomi separati da virgola; --list-cases per elenco')
    p.add_argument('--list-cases', action='store_true')
    p.add_argument('--max-threads', type=int, default=12, help='Limite workers*threads per i casi scelti')
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--repeats', type=int, default=8)
    p.add_argument('--sigma-A', type=float, default=0.035)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--stress-every', type=int, default=50)
    p.add_argument('--temperature', type=float, default=300.)
    p.add_argument('--dt-fs', type=float, default=.5)
    p.add_argument('--nve-steps', type=int, default=20, help='0 disabilita NVE di regressione')
    args = p.parse_args()
    if args.list_cases:
        for case in DEFAULT_CASES:
            print(case)
        return
    if (args.warmup < 1 or args.repeats < 2 or args.max_threads < 1 or args.stress_every < 1 or
        args.nve_steps < 0 or any(not math.isfinite(v) or v <= 0 for v in (args.sigma_A, args.temperature, args.dt_fs))):
        p.error('Parametri non validi')
    names = {c[0] for c in DEFAULT_CASES} if args.cases == 'all' else set(args.cases.split(','))
    if names - {c[0] for c in DEFAULT_CASES}:
        p.error('Caso sconosciuto; usare --list-cases')
    cases = [c for c in DEFAULT_CASES if c[0] in names and c[2]*c[3] <= args.max_threads]
    if not any(c[1] == 'standard' for c in cases):
        p.error('Includere almeno un caso standard come riferimento prestazionale')
    sizes = [len(read(str(args.state), index=-1))] if args.state else [int(v) for v in args.sizes.split(',')]
    if not args.state and (len(set(sizes)) != len(sizes) or any(n not in SIZES for n in sizes)):
        p.error('sizes deve contenere valori distinti fra 64,128,216')
    paths = model_paths(args.committee, args.model_dir)
    out = OUTPUT_DIR/'cpu_benchmarks'/f'{datetime.now():%Y%m%d_%H%M%S_%f}_{args.committee}'
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/'config.json', dict(args=vars(args) | {'model_dir':str(args.model_dir), 'state':str(args.state) if args.state else None},
              models=paths, cases=cases, tolerances=TOLS, platform=platform.platform(), cpu_count=os.cpu_count(),
              torch=str(torch.__version__), ase=pkg_version('ase'), mace=pkg_version('mace-torch')))
    print('Output:', out, flush=True)
    rows, timings, selections = [], [], []
    for j, n in enumerate(sizes):
        frames, initial = geometries(args, n)
        folder = out/f'N{n}'; folder.mkdir()
        write(str(folder/'benchmark_geometries.traj'), frames)
        write(str(folder/'nve_initial.traj'), initial)
        print(f'\nN={n}: riferimento standard', flush=True)
        refs = references(paths, frames)
        np.savez_compressed(folder/'reference_predictions.npz', **{k: np.stack([r[k] for r in refs]) for k in TOLS})
        current = []
        for case in cases:
            print(f'  {case[0]} ...', flush=True)
            try:
                row, details = benchmark_case(case, paths, frames, refs, args)
                timings.extend(details)
            except Exception as exc:
                row = dict(case=case[0], backend=case[1], workers=case[2], threads=case[3],
                           stress_mode=case[4], atoms=n, valid=False, error=f'{type(exc).__name__}: {exc}')
            rows.append(row); current.append(row)
            save_csv(out/'benchmark_summary.csv', rows); save_csv(out/'timings.csv', timings)
            print('   ', f"{row['estimated_step_s']:.4f} s/step, valid={row['valid']}" if 'estimated_step_s' in row else row['error'], flush=True)
            gc.collect()
        standards = [r for r in current if r['valid'] and r['backend']=='standard']
        valid = [r for r in current if r['valid']]
        if not standards or not valid:
            print('Nessun riferimento standard valido: non seleziono un vincitore.', flush=True)
            continue
        baseline = min(standards, key=lambda r:r['estimated_step_s'])
        winner = min(valid, key=lambda r:r['estimated_step_s'])
        for r in current:
            if r['valid']:
                r['speedup_vs_best_standard'] = baseline['estimated_step_s']/r['estimated_step_s']
        choice = dict(atoms=n, best_standard=baseline['case'], fastest_valid=winner['case'],
                      estimated_speedup=baseline['estimated_step_s']/winner['estimated_step_s'], nve_valid=None)
        if j==0 and args.nve_steps:
            try:
                lookup = {c[0]:c for c in cases}
                result = nve_validation(folder, paths, initial, lookup[baseline['case']], lookup[winner['case']], args)
                choice['nve_valid'] = result['valid']
            except Exception as exc:
                choice.update(nve_valid=False, nve_error=f'{type(exc).__name__}: {exc}')
        # Non promuovere automaticamente un calcolatore non validato in MD.
        choice['recommended_case_after_nve'] = winner['case'] if choice['nve_valid'] is True else None
        selections.append(choice)
        save_csv(out/'benchmark_summary.csv', rows)
        save_json(out/'selection.json', selections)
        print('  Selezione:', choice, flush=True)
    print('Fine. Risultati:', out, flush=True)


if __name__ == '__main__':
    main()
