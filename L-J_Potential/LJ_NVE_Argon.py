"""
Esercizio 1: argon cristallino (fcc) con potenziale di Lennard-Jones, in NVE.
"""

import numpy as np
import matplotlib.pyplot as plt

from ase import units
from ase.build import bulk
from ase.calculators.lj import LennardJones
from ase.io import Trajectory
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from ase.md.verlet import VelocityVerlet
from ase.neighborlist import neighbor_list

from ase.visualize import view
import sys

# ----------------------------------------------------------------------------
# PARAMETRI (tutto quello che vorrai cambiare sta qui)
# ----------------------------------------------------------------------------
T_TARGET = 40.0    # temperatura media desiderata [K]
DT_FS = 1.0        # passo temporale [fs]
T_TOT_PS = 10.0    # durata totale della simulazione [ps]
N_REP = 3          # la cella cubica fcc ha 4 atomi: 3x3x3 celle -> 108 atomi
SEED = 42          # seme del generatore casuale (per riproducibilita')
LOG_EVERY = 10     # registro i dati ogni 10 passi

A_LATT = 5.275      # parametro reticolare dell'argon fcc [Angstrom]
D_NN = A_LATT / np.sqrt(2) # distanza tra primi vicini in un reticolo fcc [Angstrom]
SIGMA = D_NN / 2 ** (1 / 6) # distanza di LJ per l'argon [Angstrom]
EPSILON = 0.0103   # profondita' della buca di LJ per l'argon [eV]
R_BOND = 1.2 * A_LATT / np.sqrt(2)      # raggio entro cui gli atomi vengono considerati legati [Angstorm]

# ----------------------------------------------------------------------------
# 1. STRUTTURA
# ----------------------------------------------------------------------------
atoms = bulk("Ar", "fcc", a=A_LATT, cubic=True).repeat(N_REP)
n_atoms = len(atoms)
print(f"Atomi: {n_atoms}, cella: {atoms.cell.lengths()} Angstrom")

view(atoms, block=True)
sys.exit("Error message")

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
Stationary(atoms, preserve_temperature=True)  # azzero la quantita' di moto totale (il cristallo non deve "scivolare")
# N.B.: la temperatura è leggermente diversa dal targe a causa della casualità di Maxwell-Boltzmann
#       la flag 'preserve_temperature=True' fa sì che Stationary non modifichi la temperatura,
#       e l'anarmonicità del potenziale non ha influenza significativa

# ----------------------------------------------------------------------------
# 4. DINAMICA NVE
# ----------------------------------------------------------------------------
dyn = VelocityVerlet(atoms, timestep=DT_FS * units.fs)

time_ps, e_pot, e_kin, temp, coord = [], [], [], [], []


def registra():
    """Chiamata ogni LOG_EVERY passi: salva energie e temperatura (per atomo)."""
    time_ps.append(dyn.get_time() / (1000 * units.fs))
    e_pot.append(atoms.get_potential_energy() / n_atoms)
    e_kin.append(atoms.get_kinetic_energy() / n_atoms)
    temp.append(atoms.get_temperature())
     # coordinazione: quanti vicini ha ogni atomo entro R_BOND?
    i = neighbor_list("i", atoms, R_BOND)
    coord.append(np.bincount(i, minlength=n_atoms).mean())


traj = Trajectory("L-J_Potential/Traj/nve_argon.traj", "w", atoms)
dyn.attach(registra, interval=LOG_EVERY)
dyn.attach(traj.write, interval=100)

n_steps = int(T_TOT_PS * 1000 / DT_FS)
print(f"Eseguo {n_steps} passi da {DT_FS} fs ({T_TOT_PS} ps)...")
dyn.run(n_steps)
traj.close()

# ----------------------------------------------------------------------------
# 5. ANALISI: l'energia totale si conserva?
# ----------------------------------------------------------------------------
time_ps = np.array(time_ps)
e_pot = np.array(e_pot)
e_kin = np.array(e_kin)
temp = np.array(temp)
e_tot = e_pot + e_kin

deriva = np.polyfit(time_ps, e_tot, 1)[0]    # pendenza della retta di fit [eV/atomo/ps]
fluttuazione = e_tot.std()                   # deviazione standard [eV/atomo]
metà = len(temp) // 2

print("\n--- Risultati ---")
print(f"Temperatura media (seconda meta'):  {temp[metà:].mean():.1f} K")
print(f"Fluttuazione di E_tot (std):        {fluttuazione:.2e} eV/atomo")
print(f"Deriva di E_tot:                    {deriva:.2e} eV/atomo/ps")
print(f"Variazione massima di E_tot:        {np.abs(e_tot - e_tot[0]).max():.2e} eV/atomo")

fig, ax = plt.subplots(1, 4, figsize=(14, 4))
ax[0].plot(time_ps, (e_tot - e_tot[0]) * 1000)
ax[0].set(xlabel="tempo [ps]", ylabel="E_tot - E_tot(0) [meV/atomo]", title="Conservazione dell'energia")
ax[1].plot(time_ps, e_pot - e_pot[0], label="potenziale")
ax[1].plot(time_ps, e_kin - e_kin[0], label="cinetica")
ax[1].set(xlabel="tempo [ps]", ylabel="variazione [eV/atomo]", title="Scambio pot./cin.")
ax[1].legend()
ax[2].plot(time_ps, temp)
ax[2].set(xlabel="tempo [ps]", ylabel="T [K]", title="Temperatura")
ax[3].plot(time_ps, coord)
ax[3].set(xlabel="tempo [ps]", ylabel="coordinazione media", title="La struttura sopravvive?")
ax[3].legend()
plt.tight_layout()
plt.savefig("L-J_Potential/Graphs/nve_argon.png", dpi=150)
print("Grafico salvato in nve_argon.png")