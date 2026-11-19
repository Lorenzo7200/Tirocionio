from ase import Atoms
from ase.calculators.emt import EMT
from ase.optimize import BFGS

atoms = Atoms('N2', positions=[[0, 0, -1], [0, 0, 1]])
atoms.calc = EMT()

print('Distanza iniziale:', atoms.get_distance(0, 1))

dyn = BFGS(atoms, trajectory='N2.traj')
dyn.run(fmax=0.01)

print('Distanza finale:', atoms.get_distance(0, 1))
print('Energia finale:', atoms.get_potential_energy())