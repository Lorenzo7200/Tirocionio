from ase import Atoms
from ase.visualize import view

atom = Atoms('N2', positions=[[0, 0, -1], [0, 0, 1]])
view(atom)