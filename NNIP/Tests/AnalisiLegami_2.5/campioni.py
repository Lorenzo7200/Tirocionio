"""Accesso in sola lettura agli stati MACE, anche da un archivio ZIP."""
from pathlib import Path
import json, zipfile, argparse
import numpy as np
BASE=Path.home()/'Documents'/'tirocinio'/'NNIP'
def opzioni(descr):
    parser=argparse.ArgumentParser(description=descr)
    parser.add_argument('dati',nargs='?',type=Path,default=BASE/'Tests/stability_tests/melt_quench')
    parser.add_argument('--out',type=Path,default=BASE/'Tests/stability_tests/ambienti_locali')
    parser.add_argument('--seeds',type=int,nargs='+',default=[21,22,23])
    parser.add_argument('--rho',type=float,default=2.5)
    return parser
def corse(args):
    args.out.mkdir(exist_ok=True,parents=True)
    src=args.dati
    if src.is_file():
        z=zipfile.ZipFile(src)
        folders=[n[:-11] for n in z.namelist() if n.endswith('/config.json') and '__MACOSX' not in n]
        def read(n): return json.loads(z.read(n))
    else:
        folders=[str(p.parent)+'/' for p in src.glob('*/config.json')]
        def read(n): return json.loads(Path(n).read_text())
    found={}
    for root in folders:
        cfg=read(root+'config.json')
        if cfg.get('seed') not in args.seeds or cfg.get('rho')!=args.rho or cfg.get('rep')!=2: continue
        if not read(root+'summary.json')['finished']: continue
        seed=cfg['seed']
        if seed in found: raise ValueError(f'Seed duplicato {seed}. Isolare una sola corsa per seed.')
        found[seed]=(cfg,root)
    for seed in args.seeds:
        if seed not in found: raise ValueError(f'Manca il seed {seed} completo alla densità indicata')
        cfg,root=found[seed]
        assert cfg['initial']=='diamond' and cfg['ends_fs']['finish']==12470 and cfg['block_fs']==10
        side=read(root+'states/0000000.json')['row']['dmin_A']*4*cfg['rep']/np.sqrt(3)
        frames=[]
        for t in range(10480,12471,10):
            state=read(root+f'states/{t:07d}.json')
            x=np.asarray(state['positions'])%side
            assert state['row']['t_fs']==t and x.shape==(64,3) and np.isfinite(x).all()
            frames.append((t,x,state['row']))
        yield seed,cfg,side,frames
    if src.is_file(): z.close()
