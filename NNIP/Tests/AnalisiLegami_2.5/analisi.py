"""Analisi locale geometrica, topologica ed elettronica. Numerazione atomica da zero."""
from campioni import np, corse, opzioni
from collections import Counter
import csv, json, itertools
from functools import lru_cache

RC=1.85
def tabella(path,righe):
    if not righe: return
    with path.open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=righe[0].keys())
        wr.writeheader()
        wr.writerows(righe)

def geom(x,L):
    raw=x[None,:,:]-x[:,None,:]
    images=-np.rint(raw/L).astype(int)
    v=raw+images*L
    d=np.linalg.norm(v,axis=-1)
    np.fill_diagonal(d,np.inf)
    return v,d,images

def edgekey(g,img):
    return tuple((int(i),int(j),*map(int,img[i,j])) for i,j in zip(*np.where(np.triu(g,1))))

@lru_cache(maxsize=256)
def anelli(key,n,limite=8):
    """Cicli isometrici su grafo periodico. Controllo delle scorciatoie nelle immagini corrette."""
    adj=[[] for _ in range(n)]
    for i,j,a,b,c in key:
        adj[i].append((j,a,b,c))
        adj[j].append((i,-a,-b,-c))
    def vicini(s):
        i,x,y,z=s
        for j,a,b,c in adj[i]: yield (j,x+a,y+b,z+c)
    # Per cicli fino a 8 siti la distanza minima lungo il ciclo non supera 4.
    dist=[]
    for i in range(n):
        node=(i,0,0,0)
        seen={node:0}
        queue=[node]
        for s in queue:
            if seen[s]>=limite//2-1: continue
            for v in vicini(s):
                if v not in seen:
                    seen[v]=seen[s]+1
                    queue.append(v)
        dist.append(seen)
    def corto(p,q,lung):
        return dist[p[0]].get((q[0],q[1]-p[1],q[2]-p[2],q[3]-p[3]),limite)<lung
    results=[]
    def extend(path,used):
        k=len(path)
        for q in vicini(path[-1]):
            if q==path[0]:
                if k>=3 and path[1][0]<path[-1][0]:
                    if not any(corto(path[i],path[j],min(j-i,k+i-j)) for i in range(k) for j in range(i+2,k)):
                        results.append(tuple(v[0] for v in path))
                continue
            if k>=limite or q[0] in used or q[0]<path[0][0]: continue
            # Una corda verso un sito intermedio rende impossibile il ciclo isometrico.
            if any(corto(p,q,2) for p in path[1:-1]): continue
            extend(path+[q],used|{q[0]})
    for i in range(n): extend([(i,0,0,0)],{i})
    return tuple(results)

def metriche(vec):
    k=len(vec)
    u=vec/np.linalg.norm(vec,axis=1)[:,None]
    cos=(u@u.T)[np.triu_indices(k,1)].clip(-1,1)
    theta=np.degrees(np.arccos(cos))
    h=q=err=np.nan
    if k==3:
        a,b,c=vec
        norm=np.cross(b-a,c-a)
        if np.linalg.norm(norm)>1e-10: h=abs(a@norm)/np.linalg.norm(norm)
        err=np.mean((theta-120)**2)**.5
    if k==4:
        q=1-3/8*np.sum((cos+1/3)**2)
        err=np.mean((theta-np.degrees(np.arccos(-1/3)))**2)**.5
    return h,q,err,theta.mean() if len(theta) else np.nan

def accessorio(out,nome,seed,t,x,L):
    path=out/f'{nome}_{seed}_{t}.npz'
    if not path.exists(): return None
    with np.load(path) as a:
        if not (np.allclose(x,a['x'],atol=1e-10,rtol=0) and np.isclose(L,a['L'])):
            raise ValueError(f'Coordinate incoerenti per {path}')
        return {k:a[k] for k in a.files}

def main():
    args=opzioni(__doc__).parse_args()
    out=args.out
    atom_rows=[]; ring_rows=[]; pair_rows=[]; sensitivity=[]; finali={}
    for seed,cfg,L,frames in corse(args):
        for t,x,row in frames:
            v,d,img=geom(x,L)
            assert abs(d.min()-row['dmin_A'])<1e-7
            g=d<RC
            z=g.sum(axis=1)
            assert abs(z.mean()-row['z_mean'])<1e-7
            rings=anelli(edgekey(g,img),len(x))
            tri=set(i for r in rings if len(r)==3 for i in r)
            count=Counter(map(len,rings))
            ring_rows.append(dict(seed=seed,t_fs=t,**{f'n{k}':count[k] for k in range(3,9)},cicli=json.dumps(rings)))
            f=accessorio(out,'forze',seed,t,x,L)
            e=accessorio(out,'xtb',seed,t,x,L)
            sig=np.full(len(x),np.nan) if f is None else f['sigma']
            if f is not None:
                assert abs(np.sqrt((sig**2).mean())-row['spread_rms_eV_A'])<1e-6
            w=np.full_like(d,np.nan) if e is None else e['w'].copy()
            np.fill_diagonal(w,0)
            if e is not None:
                for th in [0.4,0.5,0.6]:
                    ze=(w>th).sum(axis=1)
                    sensitivity.append(dict(seed=seed,t_fs=t,soglia=th,Z2=np.mean(ze==2),Z3=np.mean(ze==3),Z4=np.mean(ze==4),stessi_vicini=np.mean(((w>th)==g).all(axis=1))))
            for i,j in zip(*np.where(np.triu(g,1))):
                a,b=sorted([z[i],z[j]])
                pair_rows.append(dict(seed=seed,t_fs=t,i=i,j=j,coppia=f'{a}-{b}',d_A=d[i,j],WBO=w[i,j]))
            for i in range(len(x)):
                h,q,err,ang=metriche(v[i,g[i]])
                atom_rows.append(dict(seed=seed,t_fs=t,id=i,Z=z[i],triangolo=int(i in tri),h_A=h,q=q,scarto_angolare_RMS_deg=err,angolo_medio_deg=ang,
                    sigma_eV_A=sig[i],WBO_medio_vicini=w[i,g[i]].mean() if z[i] else np.nan,
                    Z_WBO05=int((w[i]>.5).sum()) if e is not None else np.nan))
            if t==frames[-1][0]:
                finali[str(seed)]=dict(L=L,x=x.tolist(),z=z.tolist(),rings=rings,edges=edgekey(g,img))
        print('Analizzato seed',seed,flush=True)
    tabella(out/'siti.csv',atom_rows)
    tabella(out/'legami.csv',pair_rows)
    tabella(out/'anelli.csv',ring_rows)
    tabella(out/'soglie_WBO.csv',sensitivity)
    (out/'finali.json').write_text(json.dumps(finali))
if __name__=='__main__':main()
