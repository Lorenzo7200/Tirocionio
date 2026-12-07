#!/usr/bin/env python3
"""Test 1B: optimizer, force tolerance, internal displacements, energy/stress,
CPU/MPS precision and fit-window convergence for diamond (5 MACE models).
Independent fixed-cell relaxations; no molecular dynamics. See accompanying guide.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ase
from ase.build import bulk
from ase.geometry import find_mic
from ase.optimize import FIRE, BFGS, LBFGS
from mace.calculators import MACECalculator

BASE_DIR = Path.home() / 'Documents' / 'tirocinio' / 'NNIP' / 'MACE'
OUTPUT_DIR = Path.home() / 'Documents' / 'tirocinio' / 'NNIP' / 'Tests' / 'stability_tests'
COMMITTEE_DIRS = {'fast': BASE_DIR / 'fast_exploration_models',
                  'accuracy': BASE_DIR / 'accuracy_exploration_models'}
A_EQ = {'fast': 3.569947, 'accuracy': 3.570611}
N_REP = 2
EV_A3_TO_GPA = 160.21766208
STRAINS = np.linspace(-0.01, 0.01, 9)
WINDOWS = (0.005, 0.0075, 0.01)
OPTIMIZERS = {'fire': FIRE, 'bfgs': BFGS, 'lbfgs': LBFGS}
PROTOCOL = [('fire', 2e-3), ('fire', 2e-4), ('fire', 2e-5),
            ('bfgs', 2e-5), ('lbfgs', 2e-5)]
BACKENDS = {'cpu64': ('cpu', 'float64'), 'cpu32': ('cpu', 'float32'),
            'mps32': ('mps', 'float32')}


def make_calculator(committee, backend):
    """Use exactly the original five extracted TorchScript checkpoints."""
    folder = COMMITTEE_DIRS[committee]
    paths = sorted(p for p in folder.glob('pk_*') if p.is_file())
    if len(paths) != 5:
        raise RuntimeError(f'{folder}: attesi 5 file pk_*, trovati {len(paths)}')
    device, dtype = BACKENDS[backend]
    if backend == 'cpu64':
        calc = MACECalculator(model_paths=[str(p) for p in paths],
                              device=device, default_dtype=dtype)
    else:
        models = [torch.jit.load(str(p), map_location='cpu').float() for p in paths]
        calc = MACECalculator(models=models, device=device, default_dtype=dtype)
    if calc.num_models != 5:
        raise RuntimeError('Il calcolatore non contiene cinque reti.')
    return calc, paths


def make_diamond(committee):
    return bulk('C', 'diamond', a=A_EQ[committee], cubic=True).repeat((N_REP,)*3)


def deformation_gradient(mode, strain):
    if mode == 'tetragonal':
        return np.diag([np.exp(strain), np.exp(-strain), 1.0])
    if mode == 'shear':
        return np.array([[1., strain, 0.], [0., 1., 0.], [0., 0., 1.]])
    raise ValueError(mode)


def sublattices(ideal, a):
    """FCC basis A: all even quarter-cell indices; B: all odd."""
    quarter = ideal.positions * (4.0 / a)
    integer = np.rint(quarter).astype(int)
    if not np.allclose(quarter, integer, atol=1e-8, rtol=0):
        raise RuntimeError('Geometria ideale incompatibile con la base del diamante.')
    parity = integer % 2
    a_mask = np.all(parity == 0, axis=1)
    b_mask = np.all(parity == 1, axis=1)
    if not np.all(a_mask | b_mask) or a_mask.sum() != b_mask.sum():
        raise RuntimeError('Sottoreticoli A/B non riconosciuti.')
    return a_mask, b_mask


def rms(v):
    return float(np.sqrt(np.mean(np.sum(np.asarray(v)**2, axis=1))))


def snapshot(atoms):
    """Read energy, force and stress from the same configuration."""
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=np.float64)
    stress = np.asarray(atoms.get_stress(voigt=False), dtype=np.float64)
    if not (np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()):
        raise FloatingPointError('Energia, forze o stress non finiti.')
    return energy, forces, stress


def internal_displacements(atoms, affine, masks):
    """MIC displacements from affine positions, minus rigid translation."""
    u, _ = find_mic(atoms.positions - affine.positions, atoms.cell, atoms.pbc)
    u = np.asarray(u, dtype=np.float64)
    translation = u.mean(axis=0)
    u = u - translation
    a_mask, b_mask = masks
    relative = u[b_mask].mean(axis=0) - u[a_mask].mean(axis=0)
    return u, translation, relative


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def append_csv(path, row):
    # Each completed configuration is immediately saved, even if a later one fails.
    new = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def condition_name(optimizer, fmax):
    return 'clamped' if optimizer == 'clamped' else f'{optimizer}_{fmax:.0e}'


def evaluate(atoms, affine, masks, committee, backend, mode, strain,
             optimizer, fmax, steps, converged, runtime, volume0):
    energy, forces, stress = snapshot(atoms)
    u, translation, rel = internal_displacements(atoms, affine, masks)
    maxforce = float(np.linalg.norm(forces, axis=1).max())
    # The clamped branch is not meant to satisfy a force convergence criterion.
    valid = optimizer == 'clamped' or (converged and maxforce <= fmax*(1+1e-8))
    volume = float(atoms.get_volume())
    if not np.isclose(volume, volume0, atol=1e-8, rtol=0):
        raise RuntimeError('Il volume è cambiato durante il test.')
    s = stress * EV_A3_TO_GPA
    row = dict(committee=committee, backend=backend, mode=mode, strain=float(strain),
               condition=condition_name(optimizer, fmax), optimizer=optimizer,
               fmax_target_eV_A=fmax, converged=None if optimizer == 'clamped' else bool(converged),
               valid=bool(valid),
               steps=steps, runtime_s=runtime, volume_A3=volume,
               energy_eV=energy, force_rms_eV_A=rms(forces), force_max_eV_A=maxforce,
               pressure_GPa=float(-np.trace(s)/3),
               stress_xx_GPa=float(s[0,0]), stress_yy_GPa=float(s[1,1]),
               stress_zz_GPa=float(s[2,2]), stress_xy_GPa=float(s[0,1]),
               stress_xz_GPa=float(s[0,2]), stress_yz_GPa=float(s[1,2]),
               internal_rms_A=rms(u), internal_max_A=float(np.linalg.norm(u,axis=1).max()),
               translation_x_A=float(translation[0]), translation_y_A=float(translation[1]),
               translation_z_A=float(translation[2]), relative_B_minus_A_x_A=float(rel[0]),
               relative_B_minus_A_y_A=float(rel[1]), relative_B_minus_A_z_A=float(rel[2]),
               relative_B_minus_A_norm_A=float(np.linalg.norm(rel)))
    return row, u


def run_mode(committee, backend, mode, calc, args, folder, protocol):
    """For each strain evaluate clamped once; restart each optimizer from it."""
    ideal = make_diamond(committee)
    masks = sublattices(ideal, A_EQ[committee])
    volume0 = float(ideal.get_volume())
    points = []
    displacements = {}
    for strain in STRAINS:
        affine = ideal.copy()
        F = deformation_gradient(mode, strain)
        if not np.isclose(np.linalg.det(F), 1., rtol=0, atol=1e-12):
            raise RuntimeError('det(F) != 1')
        affine.set_cell(ideal.cell.array @ F.T, scale_atoms=True)
        affine.calc = calc
        t = perf_counter()
        clamped, u = evaluate(affine, affine, masks, committee, backend, mode, strain,
                              'clamped', None, 0, True, 0., volume0)
        clamped['runtime_s'] = perf_counter()-t
        clamped['energy_drop_from_clamped_meV_cell'] = 0.
        points.append(clamped)
        displacements[(clamped['condition'], float(strain))] = u
        append_csv(folder/'points.csv', clamped)
        print(f'\n{committee} {backend} {mode} strain={strain:+.4f}: '
              f'clamped Fmax={clamped["force_max_eV_A"]:.3e}', flush=True)
        for name, fmax in protocol:
            atoms = affine.copy()
            atoms.calc = calc
            t = perf_counter()
            logpath = folder / f'{mode}_{strain:+.4f}_{condition_name(name,fmax)}.log'
            opt = OPTIMIZERS[name](atoms, logfile=str(logpath) if args.logs else None,
                                   maxstep=args.maxstep)
            converged = bool(opt.run(fmax=fmax, steps=args.max_steps))
            steps = int(opt.get_number_of_steps())
            if backend == 'mps32':
                torch.mps.synchronize()
            row, u = evaluate(atoms, affine, masks, committee, backend, mode, strain,
                              name, fmax, steps, converged, 0., volume0)
            row['runtime_s'] = perf_counter()-t
            row['energy_drop_from_clamped_meV_cell'] = 1000*(clamped['energy_eV']-row['energy_eV'])
            points.append(row)
            displacements[(row['condition'], float(strain))] = u
            append_csv(folder/'points.csv', row)
            print(f'  {row["condition"]:13s} ok={row["valid"]!s:5s} steps={steps:3d} '
                  f'Fmax={row["force_max_eV_A"]:.3e} uRMS={row["internal_rms_A"]:.3e} A '
                  f'dE={row["energy_drop_from_clamped_meV_cell"]:+.5f} meV/cell', flush=True)
            del opt, atoms
    # Preserve complete vectors, not only their norms, for independent analysis.
    np.savez_compressed(folder/f'{mode}_internal_displacements.npz',
                        **{f'{name}__{strain:+.4f}': u for (name,strain),u in displacements.items()})
    return points, displacements


def fit_window(points, window):
    """Same symmetric subset for both estimators; no extra MACE evaluations."""
    p = sorted((p for p in points if abs(p['strain']) <= window+1e-12),
               key=lambda p:p['strain'])
    x = np.array([p0['strain'] for p0 in p])
    if len(x)<5 or not np.allclose(x,-x[::-1],atol=1e-12,rtol=0):
        raise ValueError('Finestra non simmetrica o con meno di 5 punti')
    zero = p[int(np.argmin(abs(x)))]
    e = np.array([(q['energy_eV']-zero['energy_eV'])/zero['volume_A3'] for q in p])
    mode = zero['mode']
    # Work-conjugate stress along the exact isochoric deformation path:
    # tetragonal: d(E/V)/d(delta) = sigma_xx-sigma_yy; shear: sigma_xy.
    s = np.array([q['stress_xx_GPa']-q['stress_yy_GPa'] if mode=='tetragonal'
                  else q['stress_xy_GPa'] for q in p])
    # Rescaling strain improves conditioning of the polynomial regression.
    z=x/window
    ec=np.polyfit(z,e,2)
    sc=np.polyfit(z,s,1)
    c2,c1,c0=ec[0]/window**2,ec[1]/window,ec[2]
    slope,intercept=sc[0]/window,sc[1]
    factor=1. if mode=='tetragonal' else 2.
    Cenergy=factor*c2*EV_A3_TO_GPA
    Cstress=slope*factor/2.
    # These are descriptive fits even if a point is unconverged; never call
    # such a relaxed curve a valid elastic estimate.
    return dict(committee=zero['committee'],backend=zero['backend'],mode=mode,
                condition=zero['condition'],optimizer=zero['optimizer'],
                fmax_target_eV_A=zero['fmax_target_eV_A'],window=float(window),
                n_points=len(p),valid=all(q['valid'] for q in p),
                converged_points=sum(q['valid'] for q in p),
                C_energy_GPa=float(Cenergy),C_stress_GPa=float(Cstress),
                energy_minus_stress_GPa=float(Cenergy-Cstress),
                energy_c2_eV_A3=float(c2),energy_c1_eV_A3=float(c1),energy_c0_eV_A3=float(c0),
                energy_rmse_eV_A3=float(np.sqrt(np.mean((e-np.polyval(ec,z))**2))),
                stress_intercept_GPa=float(intercept),
                stress_rmse_GPa=float(np.sqrt(np.mean((s-np.polyval(sc,z))**2))),
                max_force_eV_A=max(q['force_max_eV_A'] for q in p),
                max_internal_rms_A=max(q['internal_rms_A'] for q in p),
                max_relative_sublattice_A=max(q['relative_B_minus_A_norm_A'] for q in p))


def compare_points(all_points, vectors):
    """Compare each relaxed geometry to tight FIRE on same backend, and to
    identical conditions on CPU64. Align translation, preserve atom labels."""
    index={(p['committee'],p['backend'],p['mode'],p['condition'],p['strain']):p for p in all_points}
    rows=[]
    for key,p in index.items():
        c,b,m,cond,x=key
        refs=[]
        if cond!='clamped' and cond!='fire_2e-05':
            refs.append(('optimizer_vs_tight_FIRE',(c,b,m,'fire_2e-05',x)))
        if b!='cpu64':
            refs.append(('backend_vs_CPU64',(c,'cpu64',m,cond,x)))
        if b=='mps32':
            refs.append(('MPS_vs_CPU32',(c,'cpu32',m,cond,x)))
        for kind,refkey in refs:
            if refkey not in index:
                continue
            q=index[refkey]
            du=vectors[key]-vectors[refkey]
            rows.append(dict(comparison=kind,committee=c,mode=m,strain=x,backend=b,
                             condition=cond,reference_backend=q['backend'],
                             reference_condition=q['condition'],both_valid=p['valid'] and q['valid'],
                             displacement_difference_rms_A=rms(du),
                             displacement_difference_max_A=float(np.linalg.norm(du,axis=1).max()),
                             energy_drop_difference_meV_cell=p['energy_drop_from_clamped_meV_cell']-q['energy_drop_from_clamped_meV_cell'],
                             stress_xy_difference_GPa=p['stress_xy_GPa']-q['stress_xy_GPa'],
                             stress_xx_minus_yy_difference_GPa=(p['stress_xx_GPa']-p['stress_yy_GPa'])-(q['stress_xx_GPa']-q['stress_yy_GPa']),
                             force_max_difference_eV_A=p['force_max_eV_A']-q['force_max_eV_A']))
    return rows


def compare_fits(fits):
    index={(p['committee'],p['backend'],p['mode'],p['condition'],p['window']):p for p in fits}
    rows=[]
    for key,p in index.items():
        c,b,m,cond,w=key
        refs=[]
        if cond!='clamped' and cond!='fire_2e-05':
            refs.append(('optimizer_vs_tight_FIRE',(c,b,m,'fire_2e-05',w)))
        if b!='cpu64':
            refs.append(('backend_vs_CPU64',(c,'cpu64',m,cond,w)))
        if b=='mps32':
            refs.append(('MPS_vs_CPU32',(c,'cpu32',m,cond,w)))
        if w!=max(WINDOWS):
            refs.append(('window_vs_largest',(c,b,m,cond,max(WINDOWS))))
        if cond!='clamped':
            refs.append(('relaxation_vs_clamped',(c,b,m,'clamped',w)))
        for kind,k in refs:
            if k not in index: continue
            q=index[k]
            rows.append(dict(comparison=kind,committee=c,backend=b,mode=m,condition=cond,
                             window=w,reference_backend=q['backend'],reference_condition=q['condition'],
                             reference_window=q['window'],both_valid=p['valid'] and q['valid'],
                             delta_C_energy_GPa=p['C_energy_GPa']-q['C_energy_GPa'],
                             delta_C_stress_GPa=p['C_stress_GPa']-q['C_stress_GPa']))
    return rows


def plot_fits(fits, folder):
    for committee,backend,mode in sorted({(r['committee'],r['backend'],r['mode']) for r in fits}):
        group=[r for r in fits if (r['committee'],r['backend'],r['mode'])==(committee,backend,mode)]
        for field,label in [('C_energy_GPa','energia'),('C_stress_GPa','stress')]:
            fig,ax=plt.subplots(figsize=(8,5))
            for cond in dict.fromkeys(r['condition'] for r in group):
                g=sorted([r for r in group if r['condition']==cond],key=lambda r:r['window'])
                ax.plot([100*r['window'] for r in g], [r[field] if r['valid'] else np.nan for r in g],
                        'o-',label=cond)
                invalid=[r for r in g if not r['valid']]
                if invalid:
                    ax.plot([100*r['window'] for r in invalid],[r[field] for r in invalid],
                            'x', color='gray', label=f'{cond}: non convergente')
            ax.set(xlabel='Ampiezza massima della deformazione [%]',ylabel='Modulo elastico [GPa]',
                   title=f'{committee} / {backend} / {mode} — {label}')
            ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout()
            fig.savefig(folder/f'{committee}_{backend}_{mode}_{label}.png',dpi=150); plt.close(fig)


def plot_internal(points, folder):
    """Signed internal shift, energy gain, and actual force criterion."""
    for committee, backend, mode in sorted({(r['committee'], r['backend'], r['mode']) for r in points}):
        group = [r for r in points if (r['committee'], r['backend'], r['mode']) == (committee, backend, mode)]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for cond in dict.fromkeys(r['condition'] for r in group):
            g = sorted([r for r in group if r['condition'] == cond], key=lambda r: r['strain'])
            x = [100*r['strain'] for r in g]
            for ax, key in zip(axes.flat, ['internal_rms_A', 'relative_B_minus_A_z_A',
                                           'energy_drop_from_clamped_meV_cell', 'force_max_eV_A']):
                y = [r[key] for r in g]
                ax.plot(x, y, 'o-', label=cond, markersize=3)
                invalid = [r for r in g if not r['valid']]
                if invalid:
                    ax.plot([100*r['strain'] for r in invalid], [r[key] for r in invalid],
                            'x', color='gray', markersize=7)
        for ax, ylabel in zip(axes.flat, ['Spostamento interno RMS [Å]', 'Spostamento relativo B − A lungo z [Å]',
                                         'E clamped − E relaxed [meV/cella]', 'Massima norma delle forze [eV/Å]']):
            ax.set(xlabel='Deformazione [%]', ylabel=ylabel)
            ax.grid(alpha=.3)
        axes[1, 1].set_yscale('symlog', linthresh=1e-6)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'{committee} / {backend} / {mode} — rilassamento interno')
        fig.tight_layout()
        fig.savefig(folder/f'{committee}_{backend}_{mode}_internal.png', dpi=150)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--committee',choices=['fast','accuracy','both'],default='both')
    parser.add_argument('--backend',choices=['cpu64','cpu32','mps32','both','all'],default='cpu64',
                        help='both=cpu64+mps32; all aggiunge cpu32')
    parser.add_argument('--mode',choices=['shear','tetragonal','both'],default='both')
    parser.add_argument('--protocol',choices=['full','tight','fire'],default='full',
                        help='full=5 combinazioni; tight=3 ottimizzatori a 2e-5; fire=3 soglie FIRE')
    parser.add_argument('--threads',type=int,default=16)
    parser.add_argument('--max-steps',type=int,default=500)
    parser.add_argument('--maxstep',type=float,default=.05)
    parser.add_argument('--logs',action='store_true',help='Conserva i log delle singole ottimizzazioni')
    args=parser.parse_args()
    if args.threads<1 or args.max_steps<1 or not np.isfinite(args.maxstep) or args.maxstep<=0:
        parser.error('threads, max-steps e maxstep devono essere positivi')
    backends={'both':['cpu64','mps32'],'all':['cpu64','cpu32','mps32']}.get(args.backend,[args.backend])
    if 'mps32' in backends and not torch.backends.mps.is_available():
        parser.error('MPS non disponibile')
    if 'mps32' in backends:
        import os
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':
            print('ATTENZIONE: fallback CPU abilitato; i tempi non misurano MPS puro.')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    committees=['fast','accuracy'] if args.committee=='both' else [args.committee]
    modes=['tetragonal','shear'] if args.mode=='both' else [args.mode]
    protocol=[p for p in PROTOCOL if args.protocol=='full' or
              (args.protocol=='tight' and p[1]==2e-5) or
              (args.protocol=='fire' and p[0]=='fire')]
    folder=OUTPUT_DIR/'test1b'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    config=dict(arguments=vars(args),backends=backends,committees=committees,modes=modes,
                protocol=protocol,strains=STRAINS.tolist(),windows=WINDOWS,models=5,
                a_eq_A=A_EQ,N_REP=N_REP,torch_version=str(torch.__version__),ase_version=ase.__version__)
    (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'Output: {folder}\nRilassamenti richiesti: {len(committees)*len(backends)*len(modes)*len(STRAINS)*len(protocol)}',flush=True)
    all_points=[]; vectors={}; fits=[]
    for committee in committees:
        for backend in backends:
            sub=folder/f'{committee}_{backend}'; sub.mkdir()
            calc,paths=make_calculator(committee,backend)
            (sub/'models.txt').write_text('\n'.join(map(str,paths))+'\n',encoding='utf-8')
            for mode in modes:
                points,us=run_mode(committee,backend,mode,calc,args,sub,protocol)
                all_points.extend(points)
                vectors.update({(committee,backend,mode,k[0],k[1]):u for k,u in us.items()})
                for cond in dict.fromkeys(p['condition'] for p in points):
                    for window in WINDOWS:
                        f=fit_window([p for p in points if p['condition']==cond],window)
                        fits.append(f)
                        if window==max(WINDOWS):
                            print(f'FIT {committee} {backend} {mode} {cond}: '
                                  f'E={f["C_energy_GPa"]:.3f} S={f["C_stress_GPa"]:.3f} GPa '
                                  f'valid={f["valid"]}',flush=True)
                write_csv(folder/'elastic_fits.csv',fits)
                write_csv(folder/'fit_comparisons.csv',compare_fits(fits))
                write_csv(folder/'point_comparisons.csv',compare_points(all_points,vectors))
            del calc; gc.collect()
            if backend=='mps32': torch.mps.empty_cache()
    plot_fits(fits,folder)
    plot_internal(all_points,folder)
    print(f'\nConcluso. Risultati: {folder}\nInvia elastic_fits.csv, fit_comparisons.csv e point_comparisons.csv. '
          'Per diagnosi dettagliate conserva anche points.csv.',flush=True)

if __name__=='__main__':
    main()
