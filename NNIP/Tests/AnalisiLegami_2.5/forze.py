"""Singoli calcoli statici CPU64. Usare soltanto i file FAST originali e fidati."""
import hashlib,os,time
from campioni import BASE, corse, opzioni, Path, np

def main():
    parser=opzioni(__doc__)
    parser.add_argument('--modelli',type=Path,default=BASE/'MACE/fast_exploration_models')
    parser.add_argument('--threads',type=int,default=3)
    parser.add_argument('--ogni',type=int,default=10,help='Passo in fotogrammi, contando dalla fine')
    args=parser.parse_args()
    if args.ogni<1: parser.error('Usare --ogni >= 1')
    paths=sorted(args.modelli.glob('pk_*'))
    if len(paths)!=5: raise ValueError('Servono i cinque file FAST')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    import torch
    torch.set_num_threads(args.threads)
    from ase import Atoms
    from mace.calculators import MACECalculator
    calc=None
    for seed,cfg,L,frames in corse(args):
        if cfg['hashes']!=hashes: raise ValueError('I modelli non coincidono con quelli della dinamica')
        if calc is None:
            calc=MACECalculator(model_paths=list(map(str,paths)),device='cpu',default_dtype='float64')
        for t,x,row in frames[::-args.ogni]:
            dest=args.out/f'forze_{seed}_{t}.npz'
            if dest.exists():
                with np.load(dest) as f:
                    if np.allclose(f['x'],x,atol=1e-10,rtol=0) and np.isclose(f['L'],L): continue
            start=time.time()
            atoms=Atoms('C64',positions=x,cell=[L]*3,pbc=True,calculator=calc)
            atoms.get_forces()
            forces=np.asarray(calc.results['forces_comm'])
            assert forces.shape==(5,64,3)
            sigma=np.sqrt(forces.var(axis=0,ddof=1).sum(axis=1))
            checks=np.array([np.sqrt(np.mean(sigma**2)),sigma.max()])
            delta=np.max(np.abs(checks-[row['spread_rms_eV_A'],row['spread_max_eV_A']]))
            print(seed,t,'scarto',delta,'s',round(time.time()-start,2),flush=True)
            if delta>1e-6: raise ValueError('Il disaccordo non riproduce i valori della corsa')
            np.savez_compressed(dest,x=x,L=L,forces=forces,sigma=sigma,delta=delta)
if __name__=='__main__':main()
