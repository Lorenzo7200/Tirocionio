"""
Esercizio 1: diamante (64 atomi) con potenziale di Lennard-Jones, in NVE.
"""

import numpy as np
import matplotlib.pyplot as plt

from ase import units
from ase.build import bulk
from ase.calculators.lj import LennardJones
from ase.io import Trajectory
from ase.md.velocitydistribution import Stationary
from ase.md.verlet import VelocityVerlet
from ase.neighborlist import neighbor_list

from ase.visualize import view
import sys

from ase.md.velocitydistribution import thermalize_momenta


# ----------------------------------------------------------------------------
# PARAMETRI (tutto quello che vorrai cambiare sta qui)
# ----------------------------------------------------------------------------
T_TARGET = 300.0   # temperatura media desiderata [K]
DT_FS = 1.0        # passo temporale [fs]
T_TOT_PS = 10.0     # durata totale della simulazione [ps]
N_REP = 2          # la cella cubica del diamante ha 8 atomi: 2x2x2 -> 64 atomi
SEED = 4           # seme del generatore casuale (per riproducibilita')
LOG_EVERY = 10     # registro i dati ogni 10 passi

A_LATT = 3.567                          # parametro reticolare del diamante [Angstrom]
D_NN = A_LATT * np.sqrt(3) / 4          # distanza tra primi vicini nel diamante (1.545 A)
SIGMA = D_NN / 2 ** (1 / 6)             # scelgo sigma in modo che il minimo di LJ cada a D_NN
EPSILON = 1                           # profondita' della buca [eV]: da esplorare
R_BOND = 1.2 * D_NN     # raggio entro cui due atomi sono considerati legati [Angstrom]

# ----------------------------------------------------------------------------
# 1. STRUTTURA
# ----------------------------------------------------------------------------
atoms = bulk("C", "diamond", a=A_LATT, cubic=True).repeat(N_REP)
n_atoms = len(atoms)
print(f"Atomi: {n_atoms}, cella: {atoms.cell.lengths()} Angstrom")
print(f"sigma = {SIGMA:.4f} A, epsilon = {EPSILON} eV")

i = neighbor_list("i", atoms, 1.2 * D_NN)
coord = np.bincount(i, minlength=len(atoms))

print("\n--- Verifica struttura inziale ---")
print("Elementi:", set(atoms.get_chemical_symbols()))
print("Coordinazione:", coord)
print("Distribuzione coordinazioni:", np.unique(coord, return_counts=True))

d = atoms.get_all_distances(mic=True)
d_min = d[np.triu_indices(len(atoms), k=1)].min()

print("Distanza minima:", d_min, "A")

#view(atoms, block=True)
#sys.exit("Temp STOP")

# ----------------------------------------------------------------------------
# 2. CALCULATOR (il "potenziale")
# ----------------------------------------------------------------------------
atoms.calc = LennardJones(
    epsilon=EPSILON,
    sigma=SIGMA,
    rc=3.5 * SIGMA,    # raggio di taglio
    ro=3.0 * SIGMA,    # da qui il potenziale va a zero in modo graduale
    smooth=True,
)

# ----------------------------------------------------------------------------
# 3. VELOCITA' INIZIALI
# ----------------------------------------------------------------------------
# Partendo dal reticolo perfetto (energia potenziale minima), meta' dell'energia
# cinetica iniziale diventa potenziale: uso quindi 2*T_target per ottenere
# circa T_target dopo l'equilibrazione.
thermalize_momenta(atoms, temperature_K=2 * T_TARGET, rng=np.random.default_rng(SEED))
Stationary(atoms, preserve_temperature=True)  # azzero la quantita' di moto totale
# N.B.: la temperatura è leggermente diversa dal targe a causa della casualità di Maxwell-Boltzmann
#       la flag 'preserve_temperature=True' fa sì che Stationary non modifichi la temperatura,
#       e l'anarmonicità del potenziale non ha influenza significativa

# ----------------------------------------------------------------------------
# 4. DINAMICA NVE
# ----------------------------------------------------------------------------
dyn = VelocityVerlet(atoms, timestep=DT_FS * units.fs)

time_ps, e_pot, e_kin, temp, coord, d_min = [], [], [], [], [], []

def registra():
    """Chiamata ogni LOG_EVERY passi: salva energie, temperatura e struttura."""
    time_ps.append(dyn.get_time() / (1000 * units.fs))
    e_pot.append(atoms.get_potential_energy() / n_atoms)
    e_kin.append(atoms.get_kinetic_energy() / n_atoms)
    temp.append(atoms.get_temperature())
    # coordinazione: quanti vicini ha ogni atomo entro R_BOND?
    i = neighbor_list("i", atoms, R_BOND)
    coord.append(np.bincount(i, minlength=n_atoms).mean())
    # distanza minima tra due atomi qualsiasi (con le condizioni periodiche)
    d = atoms.get_all_distances(mic=True)
    d_min.append(d[np.triu_indices(n_atoms, k=1)].min())


traj = Trajectory("L-J_Potential/Traj/nve_diamante.traj", "w", atoms)
dyn.attach(registra, interval=LOG_EVERY)
dyn.attach(traj.write, interval=LOG_EVERY * 10)

n_steps = int(T_TOT_PS * 1000 / DT_FS)
print(f"Eseguo {n_steps} passi da {DT_FS} fs ({T_TOT_PS} ps)...")
dyn.run(n_steps)
traj.close()

print("\n--- Verifica struttura finale ---")
print("Elementi:", set(atoms.get_chemical_symbols()))
print("Coordinazione:", coord)
print("Distribuzione coordinazioni:", np.unique(coord, return_counts=True))

d = atoms.get_all_distances(mic=True)
d_min = d[np.triu_indices(len(atoms), k=1)].min()

print("Distanza minima:", d_min, "A")

view(atoms, block=True)
#sys.exit("Temp STOP")

# ----------------------------------------------------------------------------
# 5. ANALISI
# ----------------------------------------------------------------------------
time_ps = np.array(time_ps)
e_pot = np.array(e_pot)
e_kin = np.array(e_kin)
temp = np.array(temp)
coord = np.array(coord)
d_min = np.array(d_min)
e_tot = e_pot + e_kin

deriva = np.polyfit(time_ps, e_tot, 1)[0]    # pendenza della retta di fit [eV/atomo/ps]
fluttuazione = e_tot.std()                   # deviazione standard [eV/atomo]
meta = len(temp) // 2

print("\n--- Risultati ---")
print(f"Temperatura: iniziale {temp[0]:.0f} K, media 2a meta' {temp[meta:].mean():.0f} K")
print(f"Fluttuazione di E_tot (std):        {fluttuazione:.2e} eV/atomo")
print(f"Deriva di E_tot:                    {deriva:.2e} eV/atomo/ps")
print(f"Variazione massima di E_tot:        {np.abs(e_tot - e_tot[0]).max():.2e} eV/atomo")
print(f"Coordinazione media: iniziale {coord[0]:.2f}, finale {coord[-1]:.2f} (diamante ideale = 4)")
print(f"Distanza minima tra atomi: {d_min.min():.3f} A (diamante ideale = {D_NN:.3f} A)")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].plot(time_ps, (e_tot - e_tot[0]) * 1000)
ax[0].set(xlabel="tempo [ps]", ylabel="E_tot - E_tot(0) [meV/atomo]", title="Conservazione dell'energia")
ax[1].plot(time_ps, temp)
ax[1].axhline(T_TARGET, color="gray", ls="--", label="T desiderata")
ax[1].set(xlabel="tempo [ps]", ylabel="T [K]", title="Temperatura")
ax[1].legend()
ax[2].plot(time_ps, coord)
ax[2].axhline(4, color="gray", ls="--", label="diamante ideale")
ax[2].set(xlabel="tempo [ps]", ylabel="coordinazione media", title="La struttura sopravvive?")
ax[2].legend()
plt.tight_layout()
plt.savefig("L-J_Potential/Graphs/nve_diamante.png", dpi=150)
print("Grafico salvato in nve_diamante.png")