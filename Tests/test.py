from ase.build import molecule
from mace.calculators import mace_mp

atoms = molecule("H2O")
atoms.calc = mace_mp(model="medium", device="cpu", default_dtype="float64")
print(atoms.get_potential_energy())