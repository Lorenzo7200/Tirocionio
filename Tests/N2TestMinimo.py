from ase import Atoms
from ase.calculators.emt import EMT
from ase.optimize import BFGS

for d0 in [0.7, 1.5, 3.0, 4.0, 5.5, 7.0, 8.5, 10.0]:
    a = Atoms('N2', positions=[[0, 0, 0], [0, 0, d0]])
    a.calc = EMT()
    BFGS(a, logfile=None).run(fmax=0.001)
    print(d0, '->', round(a.get_distance(0, 1), 4))