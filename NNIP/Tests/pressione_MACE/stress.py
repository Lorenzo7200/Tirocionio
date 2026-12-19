"""Confronto fra tre repliche del melt-quench. Uso descritto in LEGGIMI.md."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var]='1'
import numpy as np
from pathlib import Path
import zipfile,json,hashlib,time,argparse,csv
from ase import Atoms,units
from ase.io import write
from scipy.linalg import expm,expm_frechet
from itertools import combinations

ROOT=Path.home()/'Documents/tirocinio/NNIP'
TEST=ROOT/'Tests/stability_tests'
I=np.eye(3)
def traceless(a):
    return a-I*np.trace(a)/3
def vm(a):
    return float(np.sqrt(1.5)*np.linalg.norm(traceless(a)))
def pressure(s): return float(-np.trace(s)/3)
def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)

def read_run(src,seed):
    if src.is_file():
        z=zipfile.ZipFile(src)
        roots=[n[:-11] for n in z.namelist() if n.endswith('/config.json') and '__MACOSX' not in n]
        def get(n): return json.loads(z.read(n))
    else:
        roots=[str(f.parent)+'/' for f in src.glob('*/config.json')]
        def get(n): return json.loads(Path(n).read_text())
    matches=[]
    for r in roots:
        cfg=get(r+'config.json')
        if cfg.get('seed')==seed and cfg.get('rho')==2.5 and cfg.get('rep')==2 and get(r+'summary.json')['finished']:
            matches.append((r,cfg))
    if len(matches)!=1: raise ValueError(f'Seed {seed}: {len(matches)} corse compatibili. Isolarne una.')
    r,cfg=matches[0]
    assert cfg['committee']=='fast' and not cfg['D2'] and cfg['initial']=='diamond' and cfg['dtype']=='float64'
    assert cfg['ends_fs']['finish']==12470
    L=get(r+'states/0000000.json')['row']['dmin_A']*8/np.sqrt(3)
    states={}
    for t in [*range(10500,12451,50),12470]:
        a=get(r+f'states/{t:07d}.json')
        b=Atoms('C64',positions=np.array(a['positions'])%L,cell=I*L,pbc=True,momenta=a['momenta'])
        assert a['row']['t_fs']==t and abs(a['row']['K_eV']-b.get_kinetic_energy())<1.e-7
        states[t]=(b,a['row'])
    if src.is_file(): z.close()
    return cfg,states

def calculator(paths,threads):
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    import torch
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=list(map(str,paths)),device='cpu',default_dtype='float64')

def components(s):
    return dict(xx=s[0,0],yy=s[1,1],zz=s[2,2],xy=s[0,1],xz=s[0,2],yz=s[1,2],
        xx_yy=s[0,0]-s[1,1],yy_zz=s[1,1]-s[2,2],P=pressure(s),VM=vm(s))
def sample(seed,t,a,row,calc,out):
    p=out/f'md_{t}.json'
    if p.exists():return
    start=time.monotonic()
    a.calc=calc
    pot=a.get_stress(voigt=False)/units.GPa
    total=a.get_stress(voigt=False,include_ideal_gas=True)/units.GPa
    assert np.abs(pressure(total)-row['P_GPa'])<1e-5
    assert np.abs(a.get_potential_energy()-row['U_eV'])<1e-5
    assert abs(pressure(total-pot)-2*a.get_kinetic_energy()/(3*a.get_volume()*units.GPa))<1e-7
    rec=dict(seed=seed,t_fs=t,T_K=row['T_K'],P_old=row['P_GPa'],total=total.tolist(),pot=pot.tolist(),kin=(total-pot).tolist(),**components(total))
    save(p,rec)
    print(seed,t,'P',round(rec['P'],4),'VM',round(rec['VM'],4),'tempo',round(time.monotonic()-start,2),flush=True)

def job(params):
    args,seed=params
    cfg,frames=read_run(args.dati,seed)
    paths=sorted(args.modelli.glob('pk_*'))
    if len(paths)!=5 or {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}!=cfg['hashes']:
        raise ValueError('Modelli FAST non corrispondenti alle traiettorie')
    if args.dry_run:
        print(f'Seed {seed} · {len(frames)-1} istanti con pressione + stato finale · 5 reti verificate · V = {frames[12470][0].get_volume():.5f} Å³')
        return
    out=args.out/f'seed{seed}'
    out.mkdir(exist_ok=True,parents=True)
    tag=hashlib.sha256(json.dumps([cfg,[b.positions.tolist() for b,r in frames.values()],[b.get_momenta().tolist() for b,r in frames.values()]],sort_keys=True).encode()).hexdigest()
    meta=out/'origine.json'
    if meta.exists() and json.loads(meta.read_text())['impronta']!=tag: raise ValueError('Usare cartella diversa per dati diversi')
    save(meta,dict(impronta=tag,config=cfg))
    calc=calculator(paths,args.threads)
    if args.test in ('1','entrambi'):
        for t in range(10500,12451,50):sample(seed,t,*frames[t],calc,out)
    if args.test in ('2','entrambi'):
        from rilassa import relax
        relax(seed,*frames[12470],calc,out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dati',type=Path,default=TEST/'melt_quench')
    p.add_argument('--modelli',type=Path,default=ROOT/'MACE/fast_exploration_models')
    p.add_argument('--out',type=Path,default=TEST/'test_pressione')
    p.add_argument('--seeds',type=int,nargs='+',default=[21,22,23])
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--test',choices=['1','2','entrambi'],default='entrambi')
    p.add_argument('--dry-run',action='store_true',help='Verifica dati e file dei modelli senza eseguire MACE')
    args=p.parse_args()
    print('Risultati in',args.out,flush=True)
    if args.dry_run: args.workers=1
    if args.threads<1 or args.workers<1 or len(set(args.seeds))!=len(args.seeds):p.error('Controllare seed e parallelismo')
    todo=[(args,seed) for seed in args.seeds]
    if args.workers==1 or len(todo)==1:
        for t in todo: job(t)
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=min(len(todo),args.workers),mp_context=mp.get_context('spawn')) as pool:
            list(pool.map(job,todo))

    if not args.dry_run:
        from riassunto import esporta
        esporta(args.out,args.seeds,args.test)
