"""Minimizzazione con 5 parametri di forma e determinante esattamente unitario."""
from stress import I, pressure,vm, components, save, combinations, np, expm, expm_frechet, time,units,write,json
from ase.geometry import find_mic
from ase.io import read

BASE=np.array([np.diag([1.,-1.,0.]),np.diag([1.,1.,-2.])]+[np.outer(I[i],I[j])+np.outer(I[j],I[i]) for i,j in combinations(range(3),2)])
BASE/=np.linalg.norm(BASE,axis=(1,2))[:,None,None]
F_TOL=.005
VM_TOL=.03

def geom(a):
    v=a.get_all_distances(mic=True,vector=True)
    d=np.linalg.norm(v,axis=-1)
    np.fill_diagonal(d,np.inf)
    return v,d

def structure(a,cut=1.85):
    v,d=geom(a)
    g=d<cut
    z=g.sum(1)
    qs=[]; h=[]; ang={3:[],4:[]}
    for i,k in enumerate(z):
        if k not in ang:continue
        r=v[i,g[i]]
        u=r/np.linalg.norm(r,axis=1)[:,None]
        cs=(u@u.T)[np.triu_indices(k,1)].clip(-1,1)
        ang[k].extend(np.degrees(np.arccos(cs)))
        if k==4:qs.append(1-3/8*((cs+1/3)**2).sum())
        else:
            n=np.cross(r[1]-r[0],r[2]-r[0])
            h.append(abs(n@r[0])/np.linalg.norm(n))
    edge=np.transpose(np.where(np.triu(g,1))).tolist()
    count=lambda arr: float(np.mean(arr)) if len(arr) else None
    return dict(Z2=int((z==2).sum()),Z3=int((z==3).sum()),Z4=int((z==4).sum()),Zmedio=float(z.mean()),
                tetra_q=count(qs),piano_h=count(h),ang3=count(ang[3]),ang4=count(ang[4]),triangoli=int(np.trace(np.linalg.matrix_power(g.astype(int),3))//6),
                legami=edge,dmin_A=float(d.min()))

def initial_inverse(a,shape,ridge=.22):
    # Modello elastico puramente numerico per condizionare la ricerca BFGS.
    # Nessun termine viene aggiunto all'energia o alle forze MACE.
    v,d=geom(a)
    n=len(a)
    m=n*3+5*shape
    H=np.eye(m)*ridge
    if shape:H[-5:,-5:]=np.eye(5)*15
    J=np.eye(m)[:3*n].reshape(n,3,m)
    for i in range(n):
        ne=np.where(d[i]<1.9)[0]
        u={};du={}
        for j in ne:
            r=v[i,j]
            l=d[i,j]
            u[j]=r/l
            jac=J[j]-J[i]
            if shape:jac[:,-5:]=np.einsum('a,bac->cb',r,BASE)
            dr=u[j]@jac
            if j>i:H+=np.clip(47*(1.5/l)**6,14,100)*np.outer(dr,dr)
            du[j]=(jac-np.outer(u[j],dr))/l
        for j,k in combinations(ne,2):
            dc=u[j]@du[k]+u[k]@du[j]
            H+=6.0*np.outer(dc,dc)
    return np.linalg.inv(H)

def transform(x,shape):
    if shape:
        S=np.einsum('i,ijk->jk',x[-5:],BASE)
        F=expm(S)
        dd=[expm_frechet(S,b,compute_expm=False) for b in BASE]
        return x[:-5].reshape(-1,3),F,dd
    return x.reshape(-1,3),I,[]

def gradient(F,dd,forces,stress,volume):
    g=-(forces@F.T).ravel()
    if dd:
        gs=[volume*np.sum(stress*np.linalg.solve(F,d)) for d in dd]
        g=np.r_[g,gs]
    return g

def evaluate(a):
    stress=a.get_stress(voigt=False,include_ideal_gas=False)
    energy=a.get_potential_energy()
    forces=a.get_forces()
    if not(np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()): raise RuntimeError('Valori non finiti')
    return energy,forces,stress

def record(a,dat):
    e,f,s=dat
    return dict(E_eV=float(e),fmax=float(np.linalg.norm(f,axis=1).max()),V=float(a.get_volume()),**components(s/units.GPa))

def store(a,dat,path):
    m=record(a,dat)
    m.update(cell=a.cell.array.tolist(),positions=a.positions.tolist(),**structure(a))
    save(path,m)
    write(path.with_suffix('.traj'),a)
    return m

def minimize(a,shape,out,seed,check):
    tag='forma' if shape else 'fissa'
    base=a.copy()
    cell=base.cell.array
    ref=base.positions
    V=base.get_volume()
    path=out/f'{tag}.json'
    if path.exists():
        info=json.loads(path.read_text())
        a.set_cell(info['cell'])
        a.set_positions(info['positions'])
        return info
    start=time.monotonic()
    def fun(x):
        dx,F,dd=transform(x,shape)
        a.set_cell(cell@F,scale_atoms=False)
        a.set_positions((ref+dx)@F)
        assert abs(a.get_volume()/V-1)<1e-10
        dat=evaluate(a)
        return dat,gradient(F,dd,dat[1],dat[2],V)
    x=np.zeros(len(a)*3+5*shape)
    # Parametro numerico per condizionare i modi morbidi. Non modifica l'energia.
    ridge=.22
    B=initial_inverse(a,shape,ridge)
    dat,g=fun(x)
    hist=[]
    for k in range(251):
        rec=record(a,dat)
        hist.append(dict(step=k,**rec))
        save(out/f'storia_{tag}.json',hist)
        print(seed,tag,k,'f',round(rec['fmax'],5),'P',round(rec['P'],4),'VM',round(rec['VM'],4),
              's',round(time.monotonic()-start,1),flush=True)
        if rec['fmax']<F_TOL and (not shape or rec['VM']<VM_TOL):
            if shape and check:
                x0=x.copy()
                rng=np.random.default_rng(451)
                norm=lambda v:v/np.linalg.norm(v)
                directions=[np.r_[np.zeros(x.size-5),norm(rng.normal(size=5))],np.r_[norm(rng.normal(size=x.size-5)),np.zeros(5)]]
                checks=[]
                for p in directions:
                    step=1e-5
                    num=(fun(x0+step*p)[0][0]-fun(x0-step*p)[0][0])/(2*step)
                    checks.append(dict(numerico=float(num),analitico=float(g@p)))
                    if abs(num-g@p)>2e-5:raise ValueError('Errore nella verifica del gradiente')
                save(out/'gradienti.json',checks)
                dat,g=fun(x0)
            return store(a,dat,path)
        p=-B@g
        if g@p>=0: raise ValueError('Direzione non discendente')
        p/=max(1,np.linalg.norm(p[:3*len(a)].reshape(-1,3),axis=1).max()/.12,
               np.linalg.norm(p[-5:])/.025 if shape else 0)
        for it in range(18):
            xt=x+p
            if shape and np.linalg.norm(xt[-5:])>.35:raise ValueError('Deformazione ampia, controllare')
            trial,gt=fun(xt)
            if trial[0]<=dat[0]+1e-4*(p@g):break
            p*=.5
        else: raise ValueError('Ricerca lineare non convergente')
        y=gt-g
        sy=p@y
        if sy>1e-13:
            By=B@y
            B+=((sy+y@By)/sy**2)*np.outer(p,p)-(np.outer(By,p)+np.outer(p,By))/sy
            B=(B+B.T)*.5
        x,dat,g=xt,trial,gt
    raise RuntimeError('Rilassamento non convergente')

def relax(seed,a,row,calc,out):
    a.set_momenta(np.zeros((len(a),3)))
    a.calc=calc
    dat=evaluate(a)
    if abs(dat[0]-row['U_eV'])>1e-5: raise ValueError('Energia iniziale incoerente')
    orig=store(a,dat,out/'inizio.json')
    fixed=minimize(a,False,out,seed,False)
    free=minimize(a,True,out,seed,True)
    assert free['E_eV']<=fixed['E_eV']+1e-8 and fixed['E_eV']<=orig['E_eV']+1e-8
    assert abs(free['V']/fixed['V']-1)<1e-10
