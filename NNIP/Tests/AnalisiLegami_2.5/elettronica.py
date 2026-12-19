"""Verifica elettronica indipendente dal calcolo MACE. Single point GFN1-xTB periodico."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[name]='1'
from campioni import np, opzioni, corse
from tblite.interface import Calculator

def main():
    parser=opzioni(__doc__)
    parser.add_argument('--ogni',type=int,default=10)
    args=parser.parse_args()
    if args.ogni<1: parser.error('Usare --ogni >= 1')
    bohr=0.529177210903
    for seed,cfg,L,frames in corse(args):
        for t,x,row in frames[::-args.ogni]:
            dest=args.out/f'xtb_{seed}_{t}.npz'
            xt=Calculator('GFN1-xTB',np.full(len(x),6),x/bohr,charge=0.,uhf=0,
                          lattice=np.eye(3)*L/bohr,periodic=np.ones(3,bool))
            xt.set('verbosity',0)
            xt.set('max-iter',500)
            res=xt.singlepoint()
            w=res.get('bond-orders').squeeze()
            assert w.shape==(len(x),len(x)) and np.isfinite(w).all() and np.allclose(w,w.T)
            np.savez_compressed(dest,x=x,L=L,w=w,charges=res.get('charges'))
            print(seed,t,flush=True)
if __name__=='__main__':main()
