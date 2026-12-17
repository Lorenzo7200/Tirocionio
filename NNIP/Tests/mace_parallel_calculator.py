#!/usr/bin/env python3
"""Comitato MACE CPU64 per ASE, con processi persistenti e stress su richiesta.

Mirato a MACE 0.3.12 (modelli energetici MACE/ScaleShiftMACE).
Non modifica i checkpoint né il pacchetto MACE installato. Un gruppo di modelli
per processo; tutti e cinque sono valutati ad ogni nuova configurazione.
Non implementa dipoli, energie atomiche, Hessiane o descrittori.
Usare come context manager, o chiamare close() in finally.
"""
from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import warnings

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from mace.calculators import MACECalculator

MODEL_DIR = Path.home() / 'Documents' / 'tirocinio' / 'NNIP' / 'MACE'
OUTPUT_DIR = Path.home() / 'Documents' / 'tirocinio' / 'NNIP' / 'Tests' / 'stability_tests'
A_EQ = {'fast': 3.569947, 'accuracy': 3.570611}


def model_paths(committee: str, root: Path = MODEL_DIR) -> list[str]:
    if committee not in A_EQ:
        raise ValueError(f'Comitato sconosciuto: {committee}')
    paths = sorted(p.resolve() for p in (Path(root) / f'{committee}_exploration_models').glob('pk_*') if p.is_file())
    if len(paths) != 5:
        raise ValueError(f'Servono esattamente cinque modelli, trovati {len(paths)}: {paths}')
    return [str(p) for p in paths]


def configure_threads(n: int) -> None:
    """Intra-op thread PyTorch; env ereditato dai futuri processi spawn."""
    if n < 1:
        raise ValueError('threads deve essere positivo')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[key] = str(n)
    torch.set_num_threads(n)
    # PyTorch permette questa impostazione solo prima del lavoro inter-op.
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as exc:
            warnings.warn(f'Impossibile limitare i thread inter-op: {exc}')


def _load_group(paths: list[str], threads: int) -> MACECalculator:
    configure_threads(threads)
    calc = MACECalculator(model_paths=paths, device='cpu', default_dtype='float64')
    for attr in ('_atoms_to_batch', '_clone_batch', 'models', 'r_max', 'z_table', 'heads'):
        if not hasattr(calc, attr):
            raise RuntimeError(f'API MACE incompatibile: manca {attr}; verificare la versione 0.3.12')
    for model in calc.models:
        if any(p.dtype != torch.float64 for p in model.parameters() if p.is_floating_point()):
            raise RuntimeError('Un modello non è in float64')
        if any(p.device.type != 'cpu' for p in model.parameters()):
            raise RuntimeError('Un modello non è su CPU')
    return calc


def _metadata(calc):
    # Verifica anche i singoli modelli, non solo il primo di ogni gruppo.
    return [(float(m.r_max.detach().cpu()), tuple(int(z) for z in m.atomic_numbers),
             tuple(getattr(m, 'heads', ['Default']))) for m in calc.models]


def _evaluate_group(calc, atoms, stress: bool):
    """Una costruzione del grafo per gruppo, una forward/backward per rete."""
    batch = calc._atoms_to_batch(atoms)
    energies, forces, stresses = [], [], []
    # Le forze sono derivate dell'energia: NO torch.no_grad/inference_mode.
    with torch.enable_grad():
        for model in calc.models:
            out = model(calc._clone_batch(batch).to_dict(),
                        compute_force=True, compute_stress=stress, training=False)
            energy = out['energy'].detach().cpu().numpy()
            force = out['forces'].detach().cpu().numpy()
            if energy.size != 1 or force.shape != (len(atoms), 3):
                raise RuntimeError('Output MACE con dimensioni inattese')
            energies.append(float(energy.item()))
            forces.append(force.copy())
            if stress:
                value = out.get('stress')
                if value is None or value.numel() != 9:
                    raise RuntimeError('Il modello non ha restituito lo stress 3x3 richiesto')
                stresses.append(value.detach().cpu().numpy().reshape(3, 3).copy())
    result = (np.array(energies, dtype=np.float64), np.stack(forces),
              np.stack(stresses) if stress else None)
    if any(not np.all(np.isfinite(v)) for v in result if v is not None):
        raise FloatingPointError('Predizioni MACE non finite')
    return result


# Ogni executor ha un solo processo, con un gruppo assegnato permanentemente.
_WORKER_CALC = None


def _init_worker(paths, threads):
    global _WORKER_CALC
    _WORKER_CALC = _load_group(paths, threads)


def _worker_metadata():
    return _metadata(_WORKER_CALC)


def _worker_evaluate(atoms, stress):
    return _evaluate_group(_WORKER_CALC, atoms, stress)


def aggregate(groups, stress: bool) -> dict:
    """Ricostruisce l'ordine originale dei modelli e le medie del comitato.

    Checkpoint del progetto in eV e Å, come nel MACECalculator originale.
    energy_var/stress_var: varianza di popolazione come MACE 0.3.12;
    forces_comm: previsioni individuali per la diagnostica ddof=1 esistente.
    """
    energies = np.concatenate([g[0] for g in groups])
    forces = np.concatenate([g[1] for g in groups], axis=0)
    if energies.shape != (5,) or forces.ndim != 3 or forces.shape[0] != 5 or forces.shape[2] != 3:
        raise RuntimeError('Comitato incompleto o output non valido')
    result = {'energy': float(energies.mean()), 'free_energy': float(energies.mean()),
              'energies': energies, 'energy_var': float(energies.var(ddof=0)),
              'forces': forces.mean(axis=0), 'forces_comm': forces}
    if stress:
        stresses = np.concatenate([g[2] for g in groups], axis=0)
        if stresses.shape != (5, 3, 3):
            raise RuntimeError('Stress individuali incompleti')
        result.update(stress=full_3x3_to_voigt_6_stress(stresses.mean(axis=0)),
                      stress_var=full_3x3_to_voigt_6_stress(stresses.var(axis=0, ddof=0)),
                      stress_comm=np.stack([full_3x3_to_voigt_6_stress(s) for s in stresses]))
    return result


class ParallelMACECalculator(Calculator):
    """CPU float64; workers=1..5, threads per processo.

    stress_mode='always': energia/forze/stress ad ogni valutazione.
    stress_mode='on-demand': stress solo quando richiesto da ASE. Se le forze
    sono già in cache, la prima richiesta dello stress richiede una nuova
    valutazione; le richieste successive alla stessa geometria usano la cache.
    Non usare contemporaneamente da più thread o traiettorie.
    """
    implemented_properties = ['energy', 'free_energy', 'forces', 'stress',
                              'energies', 'energy_var', 'forces_comm', 'stress_var', 'stress_comm']

    def __init__(self, model_paths, *, workers=5, threads=2, stress_mode='on-demand', **kwargs):
        super().__init__(**kwargs)
        paths = [str(Path(p).expanduser().resolve()) for p in model_paths]
        if len(paths) != 5 or len(set(paths)) != 5 or not all(Path(p).is_file() for p in paths):
            raise ValueError('Occorrono cinque file modello distinti ed esistenti')
        if not 1 <= workers <= 5 or threads < 1:
            raise ValueError('workers deve essere 1..5; threads >= 1')
        if stress_mode not in ('always', 'on-demand'):
            raise ValueError('stress_mode deve essere always oppure on-demand')
        self.num_models = 5
        self.workers, self.threads, self.stress_mode = workers, threads, stress_mode
        self.model_paths = paths
        self._closed = False
        self._executors = []
        self._local = None
        self.evaluations = 0
        self.stress_evaluations = 0
        if workers * threads > (os.cpu_count() or 1):
            warnings.warn('Possibile oversubscription: workers * threads > CPU logiche')
        # Gruppi contigui per mantenere l'ordine delle cinque predizioni.
        groups = [[str(p) for p in g] for g in np.array_split(paths, workers)]
        try:
            if workers == 1:
                self._local = _load_group(paths, threads)
                metadata = _metadata(self._local)
            else:
                configure_threads(threads)
                for group in groups:
                    self._executors.append(ProcessPoolExecutor(
                        max_workers=1, mp_context=mp.get_context('spawn'),
                        initializer=_init_worker, initargs=(group, threads)))
                futures = [pool.submit(_worker_metadata) for pool in self._executors]
                metadata = [m for f in futures for m in f.result()]
            if len(metadata) != 5 or any(m != metadata[0] for m in metadata):
                raise RuntimeError('I modelli non condividono cutoff, specie e heads')
            self.r_max = metadata[0][0]
        except BaseException:
            self.close()
            raise

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        if self._closed:
            raise RuntimeError('Calcolatore già chiuso')
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise ValueError('Nessuna configurazione atomica')
        properties = properties if properties is not None else ['energy']
        need_stress = self.stress_mode == 'always' or bool(set(properties) & {'stress', 'stress_var', 'stress_comm'})
        # Copia senza il calcolatore: non serializzare gli executor nei worker.
        geometry = atoms.copy()
        geometry.calc = None
        super().calculate(atoms, properties, system_changes)
        self.results = {}  # mai riutilizzare uno stress di una geometria precedente
        if self._local is not None:
            results = [_evaluate_group(self._local, geometry, need_stress)]
        else:
            futures = [pool.submit(_worker_evaluate, geometry, need_stress) for pool in self._executors]
            results = [f.result() for f in futures]
        self.results = aggregate(results, need_stress)
        self.evaluations += 1
        self.stress_evaluations += int(need_stress)

    def close(self):
        if not self._closed:
            self._closed = True
            for pool in self._executors:
                pool.shutdown(wait=True, cancel_futures=True)
            self._executors.clear()
            self._local = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
