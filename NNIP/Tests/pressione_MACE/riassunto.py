"""Lettura dei calcoli, controlli delle soglie, tabelle e confronto grafico."""
from stress import TEST,np,Path,json,argparse,vm,pressure,components,csv
from rilassa import structure,F_TOL,VM_TOL
from ase.io import read

def load(file):
    return json.loads(file.read_text())
def table(path,rows):
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def mdseed(directory):
    seed=int(directory.name[4:])
    data=[load(path) for path in sorted(directory.glob('md_*.json'))]
    if [q['t_fs'] for q in data]!=list(range(10500,12451,50)): raise RuntimeError(f'Serie incompleta per {seed}')
    flat=[];blocks=[]
    for q in data:
        rec={key:val for key,val in q.items() if not isinstance(val,list)}
        for part in ['pot','kin']:
            rec.update({part+'_'+key:v for key,v in components(np.array(q[part])).items()})
        flat.append(rec)
    for k,sub in enumerate([data]+[data[i:i+10] for i in range(0,40,10)]):
        s=np.mean([q['total'] for q in sub],axis=0)
        record=dict(seed=seed,blocco=k,inizio_fs=sub[0]['t_fs'],fine_fs=sub[-1]['t_fs'],n=len(sub),**components(s))
        ev=np.linalg.eigvalsh(s)
        record.update(princ1=ev[0],princ2=ev[1],princ3=ev[2],VM_istantanea_media=np.mean([q['VM'] for q in sub]),
                     P_kin=pressure(np.mean([q['kin'] for q in sub],axis=0)),
                     P_pot=pressure(np.mean([q['pot'] for q in sub],axis=0)),
                     err_pressione_max_GPa=max(abs(q['P']-q['P_old']) for q in sub))
        blocks.append(record)
    return flat,blocks

def relaxseed(directory):
    seed=int(directory.name[4:])
    results=[]; cutoffs=[]
    states=['inizio','fissa','forma']
    for state in states:
        v=load(directory/(state+'.json'))
        rec=dict(seed=seed,stato=state,**{k:x for k,x in v.items() if np.isscalar(x)})
        rec['passi']=0 if state=='inizio' else len(load(directory/f'storia_{state}.json'))-1
        if state!='inizio':assert rec['fmax']<F_TOL
        if state=='forma': assert rec['VM']<VM_TOL
        if state=='inizio':
            base=v
        if state=='fissa': fixed=v
        assert abs(v['V']/base['V']-1)<1e-10
        stretch=np.linalg.svd(np.linalg.solve(base['cell'],v['cell']),compute_uv=False)
        rec.update(dE_meV_at_dal_frame=1000*(rec['E_eV']-base['E_eV'])/64,detF=rec['V']/base['V'],
                   lambda_max=stretch[0],lambda_mid=stretch[1],lambda_min=stretch[2])
        results.append(rec)
        atoms=read(directory/f'{state}.traj')
        for cut in (1.75,1.85,1.95):
            m=structure(atoms,cut)
            edges=set(tuple(p) for p in m['legami'])
            cutoffs.append(dict(seed=seed,stato=state,cut_A=cut,Z2=m['Z2'],Z3=m['Z3'],Z4=m['Z4'],triangoli=m['triangoli'],edges=edges))
    for q in cutoffs:
        reference=next(x['edges'] for x in cutoffs if x['cut_A']==q['cut_A'] and x['stato']=='fissa')
        q.update(persi_vs_fissa=json.dumps(sorted(reference-q['edges'])),nuovi_vs_fissa=json.dumps(sorted(q['edges']-reference)))
    for q in cutoffs:del q['edges']
    return results,cutoffs

def plot(p,md,static,raw):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    ink='#172c44'
    palette=['#007672','#bc470a','#6744b3']
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b0c1c5','axes.labelcolor':ink,
        'text.color':ink,'font.size':10.5,'axes.titleweight':'bold','axes.titlesize':13,'legend.frameon':False})
    fig,ax=plt.subplots(2,2,figsize=(12,9.3))
    fig.subplots_adjust(left=.085,right=.97,top=.81,bottom=.158,wspace=.27,hspace=.48)
    fig.text(.055,.939,'Carbonio amorfo  /  Pressione e forma della cella',fontsize=21,weight='bold')
    fig.text(.055,.9,'64 atomi per replica    ·    2,5 g/cm³    ·    comitato FAST a cinque reti    ·    volume costante',fontsize=12)
    A,B,C,D=ax.flat
    for axis,lab in zip(ax.flat,['A    Pressione durante la dinamica','B    Tensioni principali medie a 300 K','C    Pressione statica','D    Stress di von Mises statico']):
        axis.set_title(lab,loc='left',pad=11)
        axis.grid(axis='y',color='#e5ebf0',zorder=-1)
        axis.set_axisbelow(True)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
        axis.axhline(0,color='#7e909e',lw=1,ls='--')
    for j,m in enumerate(md):
        k=m['seed'];color=palette[j%len(palette)]
        hist=[q for q in raw if q['seed']==k]
        rel=[q for q in static if q['seed']==k]
        A.plot([q['t_fs']/1000 for q in hist],[q['P'] for q in hist],'.-',lw=1.3,color=color,label=f'Seed {k}')
        B.bar(np.arange(3)+(j-(len(md)-1)/2)*.24,[m['princ1'],m['princ2'],m['princ3']],width=.23,color=color)
        for axis,key in [(C,'P'),(D,'VM')]:
            axis.plot([0,1,2],[q[key] for q in rel],color=color,lw=2,marker='o',ms=6)
    fig.legend(*A.get_legend_handles_labels(),loc='center left',bbox_to_anchor=(.05,.857),ncol=3,fontsize=11)
    A.set(xlabel='Tempo di simulazione (ps)',ylabel='Pressione (GPa)',xticks=[10.5,11,11.5,12,12.45])
    A.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
    B.set(xticks=[0,1,2],xticklabels=['Minima','Intermedia','Massima'],ylabel='Autovalori dello stress (GPa)',xlabel='Valori positivi in trazione')
    for axis in (C,D):
        axis.set(xticks=[0,1,2],xticklabels=['Ultimo stato','Cella fissa','Forma libera'],xlabel='Stadi della minimizzazione')
    C.set_ylabel('Pressione (GPa)')
    D.set_ylabel('Von Mises (GPa)')
    fig.text(.055,.073,'A e B includono il contributo cinetico. In B si diagonalizza il tensore medio degli ultimi 2 ps, con 40 istanti per replica.',fontsize=10)
    fig.text(.055,.046,'C e D usano solo lo stress configurazionale. Le linee collegano stati distinti e non indicano una scala temporale.',fontsize=10)
    fig.savefig(p/'pressione_e_forma.png',dpi=180)
    plt.close(fig)


def esporta(p,seeds,test):
    raw=[];md=[];b=[];rel=[];edges=[];delta=[]
    dirs=[p/f'seed{k}' for k in seeds]
    md_ok=all(all((d/f'md_{t}.json').exists() for t in range(10500,12451,50)) for d in dirs)
    if test!='2' and not md_ok: raise RuntimeError('Test 1 incompleto')
    for seed,direc in zip(seeds,dirs):
        if md_ok:
            frames,blocks=mdseed(direc)
            raw+=frames;md.append(blocks[0]);b+=blocks[1:]
            print(f"Seed {seed} · dinamica · P {blocks[0]['P']:.3f} GPa · von Mises {blocks[0]['VM']:.3f} GPa")
        if test=='1': continue
        states,cut=relaxseed(direc)
        rel+=states;edges+=cut
        init,fix,shape=states
        delta.append(dict(seed=seed,P_MD=blocks[0]['P'] if md_ok else None,VM_MD=blocks[0]['VM'] if md_ok else None,P_fissa=fix['P'],P_forma=shape['P'],
              deltaP=shape['P']-fix['P'],VM_fissa=fix['VM'],VM_forma=shape['VM'],deltaE_meV_at=1000*(shape['E_eV']-fix['E_eV'])/64,
              dV_rel=shape['detF']-1))
        print(f"Seed {seed} · P a cella fissa {fix['P']:.3f} GPa · forma libera {shape['P']:.3f} GPa · ΔP {delta[-1]['deltaP']:+.3f} GPa")
    for name,rows in [('tensori',raw),('medie',md),('blocchi',b),('rilassamento',rel),('contatti',edges),('confronto',delta)]:
        if rows: table(p/(name+'.csv'),rows)
    if md_ok and rel: plot(p,md,rel,raw)
    print('File salvati in',p)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=TEST/'test_pressione')
    parser.add_argument('--seeds',type=int,nargs='+',default=[21,22,23])
    parser.add_argument('--test',choices=['1','2','entrambi'],default='entrambi')
    args=parser.parse_args()
    esporta(args.out,args.seeds,args.test)
