"""Verifica di segno, shear, deformazioni finite e determinante su un potenziale di prova."""
from rilassa import transform,gradient,evaluate,initial_inverse
from stress import np
from ase.build import bulk
from ase.calculators.lj import LennardJones
def test():
    a=bulk('Ar','fcc',a=1.57,cubic=True).repeat(2)
    a.calc=LennardJones(epsilon=.1,sigma=1.0,rc=2.65,smooth=True)
    ref=a.positions.copy()
    cell=a.cell.array.copy()
    V=a.get_volume()
    rng=np.random.default_rng(42)
    for shape in [False,True]:
        x=rng.normal(size=ref.size+5*shape)*.013
        def value(x):
            dr,F,dd=transform(x,shape)
            a.set_cell(cell@F,scale_atoms=False)
            a.set_positions((ref+dr)@F)
            assert abs(a.get_volume()/V-1)<1e-12
            e,f,s=evaluate(a)
            return e,gradient(F,dd,f,s,V)
        e,g=value(x)
        errors=[]
        for u in np.eye(len(x)):
            h=1e-6
            errors.append(abs((value(x+h*u)[0]-value(x-h*u)[0])/(2*h)-g@u))
        assert max(errors)<1e-6
        print('Forma libera',shape,'errore gradiente',max(errors))
if __name__=='__main__':test()
