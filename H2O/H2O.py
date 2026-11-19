import matplotlib.pyplot as plt
from ase import Atoms
from ase.visualize.plot import plot_atoms
from gpaw import GPAW
from ase.io.trajectory import Trajectory

H2O = Atoms('HOH', positions=[[0,0,1],[0,1,0],[0,0,-1]])
H2O.center(vacuum=3.0)

#fig, ax = plt.subplots()
#plot_atoms(H2O, ax, rotation='10x,60y,0z')
#plt.show()

calc = GPAW(mode='lcao', basis='dzp', txt='gpaw.txt')
H2O.calc = calc