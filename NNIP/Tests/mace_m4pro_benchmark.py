"""Benchmark MACE carbon TorchScript committees on Apple Silicon.

Run on the *user's Mac* inside the same Python environment as the real tests:
    python mace_m4pro_benchmark.py --models 1 --threads 4
    python mace_m4pro_benchmark.py --models 5 --threads 4
    python mace_m4pro_benchmark.py --models 5 --threads 8 --modes cpu64

Compares the same initial structure and the same set of committee models:
    cpu64 = CPU float64 reference (same precision as the original tests)
    cpu32 = CPU float32
    mps32 = Apple GPU via Metal / MPS, float32

The MPS path is EXPERIMENTAL. Some MACE versions have internal float64
operations that fail on MPS even if the checkpoint weights are float32.
A failure is caught and reported, not silently replaced by CPU execution.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from ase.build import bulk
from mace.calculators import MACECalculator

BASE_DIR = Path.home() / 'Documents' / 'tirocinio' / 'NNIP' / 'MACE'
COMMITTEES = {
    'fast': BASE_DIR / 'fast_exploration_models',
    'accuracy': BASE_DIR / 'accuracy_exploration_models',
}
A_EQ = {'fast': 3.569947, 'accuracy': 3.570611}
MODES = {
    'cpu64': ('cpu', 'float64'),
    'cpu32': ('cpu', 'float32'),
    'mps32': ('mps', 'float32'),
}


def get_paths(committee: str, num_models: int) -> list[Path]:
    folder = COMMITTEES[committee]
    if not folder.is_dir():
        raise FileNotFoundError(f'Cartella non trovata: {folder}')
    all_paths = sorted(path for path in folder.glob('pk_*') if path.is_file())
    if len(all_paths) != 5:
        raise ValueError(f'Aspettavo 5 modelli pk_* in {folder}; trovati: {len(all_paths)}')
    return all_paths[:num_models]


def make_structures(a_eq: float):
    ideal = bulk('C', 'diamond', a=a_eq, cubic=True).repeat((2, 2, 2))
    displaced = ideal.copy()
    rng = np.random.default_rng(2406)
    dr = rng.normal(loc=0.0, scale=0.03, size=(len(displaced), 3))
    dr -= dr.mean(axis=0)
    displaced.positions += dr
    return ideal, displaced


def make_calculator(paths: list[Path], device: str, dtype: str):
    # Explicit CPU staging: do NOT load float64 checkpoints directly on MPS.
    # These files are TorchScript models, rather than ordinary state_dicts.
    loaded = []
    for path in paths:
        model = torch.jit.load(str(path), map_location='cpu')
        if dtype == 'float32':
            model = model.float()
        else:
            model = model.double()
        loaded.append(model)

    return MACECalculator(models=loaded, device=device, default_dtype=dtype)


def synchronize(device: str):
    if device == 'mps':
        torch.mps.synchronize()


def run_one(paths: list[Path], a_eq: float, device: str, dtype: str,
            warmup: int, repeats: int) -> dict:
    calc = None
    try:
        load_start = perf_counter()
        calc = make_calculator(paths, device=device, dtype=dtype)
        synchronize(device)
        load_time = perf_counter() - load_start

        ideal, displaced = make_structures(a_eq)
        ideal.calc = calc
        displaced.calc = calc
        e_ideal = float(ideal.get_potential_energy())
        forces = np.asarray(displaced.get_forces(), dtype=float)
        e_displaced = float(displaced.get_potential_energy())
        synchronize(device)
        if not np.isfinite(e_ideal + e_displaced) or not np.isfinite(forces).all():
            raise FloatingPointError('Energia/forze contengono NaN o inf')

        times = []
        for i in range(warmup + repeats):
            # Small, deterministic geometry change to invalidate ASE's force
            # cache; includes the same graph-building work as a FIRE step.
            displaced.positions[0, 0] += 1.0e-5 if i % 2 == 0 else -1.0e-5
            synchronize(device)
            t0 = perf_counter()
            _ = displaced.get_forces()
            synchronize(device)
            dt = perf_counter() - t0
            if i >= warmup:
                times.append(dt)
        return {
            'load_s': load_time,
            'seconds_per_step': median(times),
            'min_step_s': min(times),
            'max_step_s': max(times),
            'delta_e_eV_atom': (e_displaced - e_ideal) / len(displaced),
            'forces': forces.copy(),
        }
    finally:
        del calc
        gc.collect()
        if device == 'mps' and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--committee', choices=('fast', 'accuracy'), default='fast')
    parser.add_argument('--models', choices=(1, 5), type=int, default=1,
                        help='1=smoke test di un modello; 5=intero comitato (default: 1)')
    parser.add_argument('--threads', type=int, default=4,
                        help='Numero di thread CPU PyTorch, da misurare (default: 4)')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--modes', default='cpu64,cpu32,mps32',
                        help='Elenco separato da virgole: cpu64,cpu32,mps32')
    args = parser.parse_args()
    if args.threads < 1 or args.warmup < 0 or args.repeats < 2:
        parser.error('Richiesti threads>=1, warmup>=0, repeats>=2')
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    if not modes or any(m not in MODES for m in modes):
        parser.error('Modi ammessi: cpu64, cpu32, mps32')

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    paths = get_paths(args.committee, args.models)
    try:
        mace_ver = importlib.metadata.version('mace-torch')
    except importlib.metadata.PackageNotFoundError:
        mace_ver = 'sconosciuta'

    print(f'Python/PyTorch: {platform.python_version()} / {torch.__version__}')
    print(f'MACE: {mace_ver}; piattaforma: {platform.platform()} ({platform.machine()})')
    print(f'MPS disponibile: {torch.backends.mps.is_available()}')
    print(f'Comitato: {args.committee}; modelli: {len(paths)}/5; atomi: 64')
    print(f'CPU threads: {torch.get_num_threads()}; warmup: {args.warmup}; ripetizioni: {args.repeats}')
    print('Nota: i dati CPU64 con un solo modello NON coincidono con la media del comitato.')
    print('Per una prova MPS corretta evita PYTORCH_ENABLE_MPS_FALLBACK=1.')

    reference = None
    for mode in modes:
        device, dtype = MODES[mode]
        print(f'\n===== {mode.upper()} =====', flush=True)
        if device == 'mps' and not torch.backends.mps.is_available():
            print('NON ESEGUITO: MPS non disponibile in questo ambiente.')
            continue
        try:
            result = run_one(paths, A_EQ[args.committee], device, dtype,
                             args.warmup, args.repeats)
        except Exception as exc:
            print(f'NON FUNZIONANTE: {type(exc).__name__}: {exc}')
            continue

        print(f"Caricamento modelli: {result['load_s']:.2f} s (escluso dal tempo per passo)")
        print(f"Forze per configurazione: mediana {result['seconds_per_step']:.3f} s "
              f"(min={result['min_step_s']:.3f}, max={result['max_step_s']:.3f})")
        print(f"ΔE rispetto al diamante ideale: {result['delta_e_eV_atom'] * 1000:.4f} meV/atomo")
        if mode == 'cpu64':
            reference = result
        elif reference is not None:
            rel = reference['seconds_per_step'] / result['seconds_per_step']
            df = result['forces'] - reference['forces']
            max_delta_force = float(np.max(np.linalg.norm(df, axis=1)))
            rms_delta_force = float(np.sqrt(np.mean(np.sum(df**2, axis=1))))
            delta_e = (result['delta_e_eV_atom'] - reference['delta_e_eV_atom']) * 1000
            print(f'Fattore di velocità vs CPU64: {rel:.2f}x')
            print(f'Scarto ΔE vs CPU64: {delta_e:+.6f} meV/atomo')
            print(f'Scarto forze vs CPU64: RMS={rms_delta_force:.3e}, '
                  f'max={max_delta_force:.3e} eV/Å')

    print('\nUsa i risultati per scegliere il dispositivo. Verifica anche che '
          'l\'EOS e le costanti elastiche restino coerenti prima di usare float32 in produzione.')


if __name__ == '__main__':
    main()
