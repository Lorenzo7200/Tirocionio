"""Rigenera la vista 3D e il riepilogo dai CSV prodotti con analisi.py."""
from pathlib import Path
import json,argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from campioni import BASE

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=BASE/'Tests/stability_tests/ambienti_locali')
    p=parser.parse_args().out
    a,l,r,s=[pd.read_csv(p/(f+'.csv')) for f in ('siti','legami','anelli','soglie_WBO')]
    finali=json.loads((p/'finali.json').read_text())
    tab=a.groupby(['seed','id']).agg(Z_medio=('Z','mean'),quota_triangolo=('triangolo','mean'),
           sigma_media_eV_A=('sigma_eV_A','mean'),sigma_max_eV_A=('sigma_eV_A','max'),
           n_forze=('sigma_eV_A','count'),h_media_A_Z3=('h_A','mean'),q_medio_Z4=('q','mean'),
           WBO_medio_vicini=('WBO_medio_vicini','mean')).reset_index()
    tab=tab.sort_values(['seed','sigma_media_eV_A'],ascending=[True,False])
    tab.to_csv(p/'classifica_siti.csv',index=False)
    col=['n3','n4','n5','n6','n7','n8']
    rings=r.groupby('seed')[col].mean()
    rings.to_csv(p/'anelli_medi.csv')
    s.groupby(['seed','soglia']).mean(numeric_only=True).drop(columns=['t_fs']).to_csv(p/'verifica_elettronica.csv')
    a.groupby(['seed','Z','triangolo']).agg(n=('id','count'),h_A=('h_A','mean'),q=('q','mean'),sigma_eV_A=('sigma_eV_A','mean'),n_forze=('sigma_eV_A','count')).to_csv(p/'siti_per_tipo.csv')
    l.groupby('coppia').agg(d_A=('d_A','mean'),sd_A=('d_A','std'),n=('i','count'),WBO=('WBO','mean'),sd_WBO=('WBO','std'),n_WBO=('WBO','count')).to_csv(p/'legami_per_tipo.csv')
    for seed,scene in finali.items():
        i=int(seed)
        u=a[(a.seed==i)&(a.t_fs==12470)].sort_values('id')
        for field,column in [('h','h_A'),('q','q'),('ang','angolo_medio_deg'),('sig','sigma_eV_A')]:
            scene[field]=[round(v,6) if np.isfinite(v) else None for v in u[column]]
        assert None not in scene['sig']
        scene['rho']=round(64*12.011*1.66053906660/scene['L']**3,3)
        scene['top']=[[int(j),v] for j,v in tab.loc[tab.seed==i,['id','sigma_media_eV_A']].head(5).values]
        scene['bonds']=l.loc[(l.seed==i)&(l.t_fs==12470),['i','j','d_A','WBO']].values.tolist()
    html=Path(__file__).with_name('modello.html').read_text(encoding='utf-8')
    (p/'carbonio_3D.html').write_text(html.replace('__DATA__',json.dumps(finali,allow_nan=False)),encoding='utf-8')
    palette=['#007672','#c55520','#6744b3']
    ink='#152b40'
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c1cbd5',
      'text.color':ink,'axes.labelcolor':ink,'font.size':10.5,'axes.titleweight':'bold','axes.titlesize':13,'legend.frameon':False})
    fig,axes=plt.subplots(3,2,figsize=(12.2,12.6))
    fig.subplots_adjust(left=.085,right=.96,bottom=.092,top=.868,wspace=.27,hspace=.57)
    fig.text(.055,.949,'Carbonio amorfo  /  Struttura locale e legami',fontsize=22,weight='bold')
    rho=next(iter(finali.values()))['rho']
    fig.text(.055,.918,f'{len(finali)} repliche da 64 atomi    ·    {rho:g} g/cm³    ·    ultimi 2 ps a bagno di 300 K    ·    soglia geometrica di 1,85 Å',fontsize=12)
    A,B,C,D,E,F=axes.flat
    for ax,lab in zip(axes.flat,['A    Distanza dal piano dei tre vicini','B    Ordine tetraedrico con quattro vicini',
                                'C    Lunghezze dei legami','D    Ordine di legame da GFN1-xTB',
                                'E    Anelli locali per configurazione','F    Disaccordo fra le cinque reti FAST']):
        ax.set_title(lab,loc='left',pad=10)
        ax.grid(axis='y',color='#e5ebf0')
        ax.set_axisbelow(True)
    def distrib(ax,series,bins,label,color):
        values=series.dropna().values
        ax.hist(values,bins=bins,histtype='step',weights=np.ones(len(values))*100/len(values),color=color,lw=2,label=label)
    tri=a.groupby(['seed','triangolo']).sigma_eV_A.mean().unstack()
    for j,(seed,frame) in enumerate(a.groupby('seed')):
        color=palette[j%3]
        distrib(A,frame.h_A,np.linspace(0,1.2,61),f'Seed {seed}',color)
        distrib(B,frame.q,np.linspace(-3,1,161),f'Seed {seed}',color)
        E.bar(np.arange(3,9)+(j-(len(rings)-1)/2)*.24,rings.loc[seed],width=.23,color=color,label=f'Seed {seed}')
    for colr,key in zip(palette,['3-3','3-4','4-4']):
        subset=l[l.coppia==key]
        distrib(C,subset.d_A,np.arange(1.,1.881,.02),key,colr)
        distrib(D,subset.WBO,np.arange(-.5,3.051,.05),key,colr)
    for ax in [A,C,D,E]: ax.legend(ncol=3,loc='upper center',fontsize=9)
    for ax in [A,B,C,D,E]: ax.set_ylim(bottom=0,top=ax.get_ylim()[1]*1.18)
    A.set(xlabel='Hauteur (Å)'.replace('Hauteur','Distanza h'),ylabel='Siti Z = 3 per intervallo (%)',xlim=(0,.56))
    B.set(xlabel='Parametro q  ·  tetraedro ideale = 1',ylabel='Siti Z = 4 per intervallo (%)',xlim=(.35,1.01))
    B.legend(loc='upper left',fontsize=9)
    C.set(xlabel='Distanza C–C (Å)',ylabel='Legami per intervallo (%)',xlim=(1.15,1.86))
    D.set(xlabel='Indice di Wiberg–Mayer',ylabel='Legami per intervallo (%)',xlim=(.45,2))
    E.set(xlabel='Atomi per anello',ylabel='Numero medio di anelli',xticks=range(3,9))
    for j,(colr,key) in enumerate([('#577a95','Fuori dai triangoli'),('#bc4c1a','Nei triangoli')]):
        bars=F.bar(np.arange(len(tri))+(j-.5)*.34,tri[j],width=.32,label=key,color=colr)
        F.bar_label(bars,fmt='%.3f',fontsize=9,padding=2)
    F.set(xticks=np.arange(len(tri)),xticklabels=[f'Seed {i}' for i in tri.index],ylabel='Media di σ per atomo (eV/Å)',ylim=(0,tri.max().max()*1.35))
    F.legend(loc='upper center',ncol=2,fontsize=9)
    n=len(a)//64; nf=a.sigma_eV_A.count()//64; ne=a.Z_WBO05.count()//64
    fig.text(.055,.047,f'Geometria su {n} fotogrammi. Calcoli elettronici su {ne} fotogrammi e forze FAST su {nf}. Le coppie 3–4 uniscono siti con 3 e 4 vicini.',fontsize=10)
    fig.text(.055,.024,'A–D mostrano percentuali normalizzate per ciascuna curva. Le code estreme possono cadere fuori dai limiti mostrati.',fontsize=10)
    fig.savefig(p/'ambienti_locali.png',dpi=180)
    plt.close(fig)
if __name__=='__main__':main()
