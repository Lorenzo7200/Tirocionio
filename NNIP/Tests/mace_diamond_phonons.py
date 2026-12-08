#!/usr/bin/env python3
"""Fononi armonici del diamante (ASE + 5 reti MACE, CPU float64).

Finite differences sulla cella primitiva FCC a due atomi. Processi spawn
indipendenti per le valutazioni delle forze; un comitato completo per processo.
Le frequenze sono firmate: negative = modo immaginario, non frequenza fisica negativa.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import ase
from ase.build import bulk
from ase.phonons import Phonons
from mace.calculators import MACECalculator

MODEL_DIR = Path.home() / 'Documents' / 'tirocinio' / 'NNIP' / 'MACE'
OUTPUT_DIR = Path.home() / 'Documents' / 'tirocinio' / 'NNIP' / 'Tests' / 'stability_tests'
MODEL_FOLDERS = {'fast': MODEL_DIR / 'fast_exploration_models',
                 'accuracy': MODEL_DIR / 'accuracy_exploration_models'}
A_EQ = {'fast': 3.569947, 'accuracy': 3.570611}
# ASE band_structure restituisce hbar*omega in eV (con segno per modi immaginari).
EV_TO_CM1 = 8065.543937
EV_TO_THZ = 241.7989242  # E=h*nu, nu frequenza ordinaria (non omega)
RAMAN_REFERENCE_CM1 = 1332.7  # estrapolazione sperimentale verso 0 K

_CALC = None
_BASE = None


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_paths(label):
    paths = sorted(p for p in MODEL_FOLDERS[label].glob('pk_*') if p.is_file())
    if len(paths) != 5:
        raise RuntimeError(f'{MODEL_FOLDERS[label]}: attesi 5 modelli, trovati {len(paths)}')
    return paths


def configure_threads(n):
    torch.set_num_threads(n)
    torch.set_num_interop_threads(1)


def init_worker(paths, primitive, size, threads):
    """Chiamata una volta in ogni processo; riutilizza le 5 reti per tutti i task."""
    global _CALC, _BASE
    configure_threads(threads)
    _CALC = MACECalculator(model_paths=[str(p) for p in paths], device='cpu', default_dtype='float64')
    if _CALC.num_models != 5:
        raise RuntimeError('Comitato incompleto')
    _BASE = primitive.repeat((size,) * 3)


def displacement_jobs(delta):
    # ASE Phonons con center_refcell=False sposta gli atomi 0 e 1 della prima cella.
    yield ('eq', None, None, 0.0)
    for i, axis, sign in itertools.product(range(2), range(3), (-1, 1)):
        yield (f'{i}{"xyz"[axis]}{"+" if sign > 0 else "-"}', i, axis, sign * delta)


def evaluate(job):
    key, atom_index, axis, displacement = job
    atoms = _BASE.copy()
    if atom_index is not None:
        atoms.positions[atom_index, axis] += displacement
    atoms.calc = _CALC
    start = time.perf_counter()
    forces = np.asarray(atoms.get_forces(), dtype=np.float64).copy()
    if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
        raise RuntimeError(f'Forze non valide nel task {key}')
    return key, forces, time.perf_counter() - start


def get_force_constants(ph):
    if hasattr(ph, 'get_force_constants'):
        return np.asarray(ph.get_force_constants()).copy()
    return np.asarray(ph.get_force_constant()).copy()


def freqs(ph, q):
    result = np.asarray(ph.band_structure(np.asarray(q, dtype=float), verbose=False), dtype=float)
    if not np.isfinite(result).all() or result.shape != (len(q), 6):
        raise RuntimeError('Spettro non valido o numero di bande diverso da 6')
    return result


def sampled_grid(n):
    """Coordinate frazionarie reciproche; comprende Gamma e punti commensurati."""
    return np.asarray(list(itertools.product(np.arange(n) / n, repeat=3)))


def freq_rows(q, raw, corrected, coordinate=None):
    rows = []
    for iq, point in enumerate(q):
        for branch in range(6):
            row = {'q_index': iq, 'q1': float(point[0]), 'q2': float(point[1]),
                   'q3': float(point[2]), 'branch': branch + 1,
                   'raw_sym_cm1': float(raw[iq, branch] * EV_TO_CM1),
                   'asr_cm1': float(corrected[iq, branch] * EV_TO_CM1),
                   'asr_THz': float(corrected[iq, branch] * EV_TO_THZ),
                   'asr_meV': float(corrected[iq, branch] * 1000)}
            if coordinate is not None:
                row['path_distance'] = float(coordinate[iq])
            rows.append(row)
    return rows


def force_diagnostics(forces, delta):
    """Derivative centrale in eV/Å² prima delle correzioni di ASE.
    Somma sulle forze di tutti gli atomi: deve essere ~0 per ogni spostamento.
    """
    columns = []
    for i, axis in itertools.product(range(2), range(3)):
        key = f'{i}{"xyz"[axis]}'
        column = (forces[key + '-'] - forces[key + '+']) / (2 * delta)
        columns.append(column)
    array = np.asarray(columns)
    return array, float(np.max(np.abs(array.sum(axis=1))))


def record_force(ph, key, forces):
    # Stesso formato della cache scritta da Phonons.run() (ASE 3.x).
    # Un solo processo (il principale) scrive la cache, evitando race sul filesystem.
    with ph.cache.lock(key) as handle:
        if handle is None:
            raise RuntimeError(f'Cache inattesa già presente: {key}')
        handle.save({'forces': forces})


def run_case(args, primitive, paths, size, delta, case_dir):
    case_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    ph = Phonons(primitive, calc=None, supercell=(size,) * 3,
                 name=str(case_dir / 'ase_force_cache'), delta=delta, center_refcell=False)
    jobs = list(displacement_jobs(delta))
    forces = {}
    timing = []
    print(f'\nSupercella {size}³, N={2*size**3}, delta={delta:g} Å', flush=True)
    # Anche workers=1 usa spawn per evitare di modificare più volte i thread interop
    # nel processo principale quando si confrontano più taglie/delta.
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)),
                             mp_context=mp.get_context('spawn'),
                             initializer=init_worker,
                             initargs=(paths, primitive, size, args.threads)) as pool:
        futures = {pool.submit(evaluate, job): job[0] for job in jobs}
        for future in as_completed(futures):
            key, f, elapsed = future.result()
            forces[key] = f
            timing.append({'displacement': key, 'walltime_s': elapsed})
            record_force(ph, key, f)
            print(f'  {key:>4}: {elapsed:.2f} s ({len(forces)}/{len(jobs)})', flush=True)
    write_csv(case_dir / 'force_timings.csv', sorted(timing, key=lambda x: x['displacement']))
    columns, sum_resid = force_diagnostics(forces, delta)
    np.savez_compressed(case_dir / 'raw_forces.npz', **forces,
                        hessian_columns_eV_A2=columns)
    # Griglia densa comune a tutte le supercelle per il confronto e griglia esatta
    # q commensurati con questa supercella. La seconda non richiede interpolazione.
    path = primitive.cell.bandpath(npoints=args.path_points)
    x, xticks, labels = path.get_linear_kpoint_axis()
    mesh = sampled_grid(args.mesh)
    comm = sampled_grid(size)
    gamma = np.zeros((1, 3))
    # Raw sym: simmetria di reciprocità imposta, senza regola di somma acustica.
    ph.read(method='standard', symmetrize=3, acoustic=False)
    raw_fc = get_force_constants(ph)
    raw = {name: freqs(ph, q) for name, q in [('gamma', gamma), ('path', path.kpts),
                                               ('mesh', mesh), ('commensurate', comm)]}
    # Stessi dati di forza, con ASR. Non eliminare artificialmente modi immaginari.
    ph.read(method='standard', symmetrize=5, acoustic=True)
    corrected_fc = get_force_constants(ph)
    corr = {name: freqs(ph, q) for name, q in [('gamma', gamma), ('path', path.kpts),
                                                ('mesh', mesh), ('commensurate', comm)]}
    np.savez_compressed(case_dir / 'force_constants.npz', raw_sym=raw_fc, asr=corrected_fc,
                        primitive_cell_A=primitive.cell.array,
                        primitive_positions_A=primitive.positions,
                        supercell=np.array([size]*3), delta_A=delta)
    for name, q in [('gamma', gamma), ('path', path.kpts), ('mesh', mesh), ('commensurate', comm)]:
        write_csv(case_dir / f'{name}_frequencies.csv',
                  freq_rows(q, raw[name], corr[name], x if name == 'path' else None))
    # Salviamo anche autovettori a Gamma (normalizzazione ASE, 1/sqrt(amu)).
    _, modes = ph.band_structure(gamma, modes=True, verbose=False)
    np.savez_compressed(case_dir / 'gamma_modes.npz', q=gamma, modes=modes,
                        signed_energy_eV=corr['gamma'])
    fig, ax = plt.subplots(figsize=(8, 5))
    for b in range(6):
        ax.plot(x, corr['path'][:, b] * EV_TO_CM1, color='C0', lw=1.3)
        ax.plot(x, raw['path'][:, b] * EV_TO_CM1, color='C1', lw=.8, ls='--', alpha=.7)
    for v in xticks:
        ax.axvline(v, color='0.8', lw=.7)
    ax.axhline(0, color='0.4', lw=.8)
    ax.set_xticks(xticks, labels=[s.replace('G', 'Γ') for s in labels])
    ax.set_ylabel('Numero d’onda firmato [cm⁻¹]')
    ax.set_title(f'Diamante {args.committee} · {size}³ · δ={delta:g} Å')
    ax.plot([], [], color='C0', label='ASR')
    ax.plot([], [], color='C1', ls='--', label='Senza ASR (simmetrizzato)')
    ax.legend()
    fig.tight_layout(); fig.savefig(case_dir / 'dispersion.png', dpi=160); plt.close(fig)
    eq_fmax = float(np.linalg.norm(forces['eq'], axis=1).max())
    g = corr['gamma'][0] * EV_TO_CM1
    graw = raw['gamma'][0] * EV_TO_CM1
    # Le tre bande inferiori a Gamma sono acustiche per un diamante stabile.
    # Se ci sono instabilità a Gamma, il semplice ordinamento non basta per assegnarle.
    summary = {'committee': args.committee, 'backend': 'cpu64', 'models': 5,
               'primitive_repeats': size, 'num_atoms': 2*size**3, 'delta_A': delta,
               'equilibrium_force_max_eV_A': eq_fmax,
               'raw_force_sum_derivative_max_eV_A2': sum_resid,
               'asr_relative_force_constant_change': float(np.linalg.norm(corrected_fc-raw_fc) / max(np.linalg.norm(raw_fc), 1e-30)),
               'gamma_raw_signed_cm1': graw.tolist(), 'gamma_asr_signed_cm1': g.tolist(),
               'gamma_low_three_maxabs_cm1': float(np.max(np.abs(g[:3]))),
               'gamma_upper_three_mean_cm1': float(np.mean(g[3:])),
               'gamma_upper_three_splitting_cm1': float(np.ptp(g[3:])),
               'gamma_upper_three_minus_Raman_cm1': float(np.mean(g[3:])-RAMAN_REFERENCE_CM1),
               'imaginary_flag_threshold_cm1': args.imag_tol_cm1,
               'walltime_s': time.perf_counter()-start}
    for name in ('path','mesh','commensurate'):
        for tag, values in [('raw_sym',raw[name]), ('asr',corr[name])]:
            cm = values * EV_TO_CM1
            iq, ib = np.unravel_index(np.argmin(cm), cm.shape)
            q = {'path':path.kpts,'mesh':mesh,'commensurate':comm}[name]
            summary[f'{name}_{tag}_minimum_cm1'] = float(cm[iq,ib])
            summary[f'{name}_{tag}_minimum_q'] = np.asarray(q[iq]).tolist()
            summary[f'{name}_{tag}_count_below_minus_threshold'] = int(np.sum(cm < -args.imag_tol_cm1))
            summary[f'{name}_{tag}_maximum_THz'] = float(values.max() * EV_TO_THZ)
    write_json(case_dir / 'summary.json', summary)
    print(f'  Gamma ASR [cm^-1]: {np.round(g, 3)}; minimo mesh={summary["mesh_asr_minimum_cm1"]:.3f}', flush=True)
    return summary, corr['mesh'] * EV_TO_CM1, corr['path'] * EV_TO_CM1


def parse_list(text, fn):
    vals = [fn(v.strip()) for v in text.split(',') if v.strip()]
    if not vals or len(vals) != len(set(vals)) or any(not np.isfinite(v) or v <= 0 for v in vals):
        raise argparse.ArgumentTypeError('Lista positiva, finita, senza duplicati richiesta')
    return vals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--committee', choices=('fast','accuracy'), default='fast')
    p.add_argument('--supercells', type=lambda s:parse_list(s,int), default=[3], help='Ripetizioni cella primitiva, es. 3,5')
    p.add_argument('--deltas', type=lambda s:parse_list(s,float), default=[0.01], help='Spostamenti [Å], es. 0.01,0.005')
    p.add_argument('--mesh', type=int, default=12, help='Griglia uniforme q, mesh^3')
    p.add_argument('--path-points', type=int, default=150)
    p.add_argument('--workers', type=int, default=2, help='Processi indipendenti di calcolo delle forze')
    p.add_argument('--threads', type=int, default=4, help='Thread PyTorch per processo')
    p.add_argument('--imag-tol-cm1', type=float, default=5.0, help='Soglia di SEGNALAZIONE (non criterio di stabilità assoluto)')
    args = p.parse_args()
    if min(args.mesh, args.path_points, args.workers, args.threads) < 1 or args.mesh < 2 or args.path_points < 30:
        p.error('Parametri positivi, mesh>=2 e path-points>=30')
    if not np.isfinite(args.imag_tol_cm1) or args.imag_tol_cm1 <= 0:
        p.error('Soglia immaginaria positiva e finita')
    if any(n < 3 or n % 2 == 0 for n in args.supercells):
        p.error('Scegli supercelle dispari >=3 per ridurre ambiguità al bordo (es. 3,5,7)')
    paths = model_paths(args.committee)
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = str(args.threads)
    if args.workers * args.threads > (os.cpu_count() or 1):
        print('ATTENZIONE: workers*threads supera il numero di CPU logiche visibili')
    primitive = bulk('C','diamond',a=A_EQ[args.committee],cubic=False)
    if len(primitive)!=2 or not np.all(primitive.pbc):
        raise RuntimeError('Attesa cella primitiva periodica di due atomi')
    dest = OUTPUT_DIR / 'phonons_cpu64' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+args.committee)
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / 'config.json', {**vars(args), 'device':'cpu','dtype':'float64','model_paths':[str(x) for x in paths],
                                    'a_eq_A':A_EQ[args.committee], 'ASE':ase.__version__, 'PyTorch':str(torch.__version__),
                                    'primitive_cell_A':primitive.cell.array.tolist(), 'primitive_positions_A':primitive.positions.tolist()})
    print('Output:', dest, flush=True)
    all_results = []
    for size,delta in itertools.product(args.supercells,args.deltas):
        case = dest / f'primitive_{size}x{size}x{size}_delta_{delta:g}A'
        all_results.append(run_case(args,primitive,paths,size,delta,case))
        write_json(dest/'summaries.json', [r[0] for r in all_results])
    comparisons = []
    for (a,ma,pa),(b,mb,pb) in itertools.combinations(all_results,2):
        comparisons.append({'size_A':a['primitive_repeats'],'delta_A':a['delta_A'],
                            'size_B':b['primitive_repeats'],'delta_B':b['delta_A'],
                            'mesh_max_abs_sorted_branch_difference_cm1':float(np.max(np.abs(ma-mb))),
                            'mesh_rms_sorted_branch_difference_cm1':float(np.sqrt(np.mean((ma-mb)**2))),
                            'path_max_abs_sorted_branch_difference_cm1':float(np.max(np.abs(pa-pb))),
                            'gamma_upper_three_mean_difference_B_minus_A_cm1':b['gamma_upper_three_mean_cm1']-a['gamma_upper_three_mean_cm1']})
    write_csv(dest/'convergence_comparisons.csv',comparisons)
    print('Concluso. Controllare summaries.json, dispersion.png e convergenza con delta e supercella.',flush=True)


if __name__ == '__main__':
    main()
