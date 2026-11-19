"""
Esercizio 1: diamante (64 atomi) con potenziale di Tersoff, in NVE.
"""

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path        # Per trovare i parametri

from ase import units
from ase.build import bulk
from ase.calculators.tersoff import Tersoff
from ase.io import Trajectory
from ase.md.velocitydistribution import Stationary
from ase.md.langevin import Langevin
from ase.neighborlist import neighbor_list

from ase.md.velocitydistribution import thermalize_momenta


# ----------------------------------------------------------------------------
# PARAMETRI (tutto quello che vorrai cambiare sta qui)
# ----------------------------------------------------------------------------
T_TARGET = 300.0   # temperatura media desiderata [K]
DT_FS = 1.0        # passo temporale [fs]
T_TOT_PS = 10.0     # durata totale della simulazione [ps]
T_EQ_PS = 0.0      # tempo di equilibrazione, scartato da tutte le medie [ps]
N_REP = 2          # la cella cubica del diamante ha 8 atomi: 2x2x2 -> 64 atomi
SEED = 4           # seme del generatore casuale (per riproducibilita')
LOG_EVERY = 10     # registro i dati ogni 10 passi
N_BLOCKS = 5       # numero di blocchi per l'errore statistico sulle medie
FRICTION = 0.01    # attrito di Langevin [1/fs]: 0.01 -> il termostato "ricorda" ~100 fs

A_LATT = 3.567                          # parametro reticolare del diamante [Angstrom]
D_NN = A_LATT * np.sqrt(3) / 4          # distanza tra primi vicini nel diamante (1.545 A)
R_BOND = 1.2 * D_NN     # raggio entro cui due atomi sono considerati legati [Angstrom]




# ----------------------------------------------------------------------------
# 1. STRUTTURA
# ----------------------------------------------------------------------------
atoms = bulk("C", "diamond", a=A_LATT, cubic=True).repeat(N_REP)
n_atoms = len(atoms)
# Carica i parametri per il potenziale precucinati
TERSOFF_FILE = Path(__file__).resolve().parent / "Parameters" / "SiCGe.tersoff"
print(f"Atomi: {n_atoms}, cella: {atoms.cell.lengths()} Angstrom")
print(f"Parametrizzazione Tersoff: {TERSOFF_FILE.name}")

# ----------------------------------------------------------------------------
# 2. CALCULATOR (il "potenziale")
# ----------------------------------------------------------------------------
atoms.calc = Tersoff.from_lammps(TERSOFF_FILE)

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
dyn = Langevin(
    atoms,
    timestep=DT_FS * units.fs,
    temperature_K=T_TARGET,
    friction=FRICTION / units.fs,
    fixcm=False,
    rng=np.random.default_rng(SEED),
)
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


traj = Trajectory("Tersoff/Traj/nve_diamante.traj", "w", atoms)
dyn.attach(registra, interval=LOG_EVERY)
dyn.attach(lambda: traj.write(atoms.copy()), interval=LOG_EVERY * 10)
n_steps = int(T_TOT_PS * 1000 / DT_FS)
print(f"Eseguo {n_steps} passi da {DT_FS} fs ({T_TOT_PS} ps)...")
dyn.run(n_steps)
traj.close()

# ----------------------------------------------------------------------------
# 5. ANALISI (adatta all'NVT)
# ----------------------------------------------------------------------------
time_ps = np.array(time_ps)
e_pot = np.array(e_pot)
e_kin = np.array(e_kin)
temp = np.array(temp)


def media_blocchi(x, n_blocks):
    """Media ed errore statistico col metodo dei blocchi.

    I campioni consecutivi sono correlati, quindi la deviazione standard divisa
    per sqrt(N) sottostimerebbe l'errore. Dividendo la serie in blocchi lunghi
    (molto piu' della scala di correlazione) le medie dei blocchi sono quasi
    indipendenti e il loro scarto fornisce un errore onesto.
    """
    medie = np.array([b.mean() for b in np.array_split(x, n_blocks)])
    return medie.mean(), medie.std(ddof=1) / np.sqrt(n_blocks)


prod = time_ps >= T_EQ_PS                  # solo la fase di produzione
t_prod, T_prod = time_ps[prod], temp[prod]
epot_prod, ekin_prod = e_pot[prod], e_kin[prod]

# Valori attesi. Il centro di massa e' fermo, quindi i gradi di liberta' sono
# n_dof = 3N-3. Per l'insieme canonico:
#  - la temperatura media (calcolata da ASE con n_dof) vale T_TARGET;
#  - la sua fluttuazione relativa vale sqrt(2/n_dof);
#  - l'energia cinetica totale vale (n_dof/2)*kB*T, cioe' per atomo 1.5*kB*T*(1-1/N).
n_dof = atoms.get_number_of_degrees_of_freedom()
T_attesa = T_TARGET
std_T_attesa = T_TARGET * np.sqrt(2 / n_dof)
ekin_attesa = 0.5 * n_dof * units.kB * T_TARGET / n_atoms    # [eV/atomo]

T_media, T_err = media_blocchi(T_prod, N_BLOCKS)
ekin_media, ekin_err = media_blocchi(ekin_prod, N_BLOCKS)
epot_media, epot_err = media_blocchi(epot_prod, N_BLOCKS)

# stazionarieta': pendenza (con errore) delle medie a blocchi di E_pot durante la
# produzione. Se il sistema e' all'equilibrio la pendenza e' compatibile con zero.
t_blocchi = np.array([b.mean() for b in np.array_split(t_prod, N_BLOCKS)])
e_blocchi = np.array([b.mean() for b in np.array_split(epot_prod, N_BLOCKS)])
coef, cov = np.polyfit(t_blocchi, e_blocchi, 1, cov=True)
pend, pend_err = coef[0] * 1000, np.sqrt(cov[0, 0]) * 1000     # [meV/atomo/ps]

print(f"\n--- Risultati (produzione: {T_EQ_PS:.1f}-{T_TOT_PS:.1f} ps, "
      f"{prod.sum()} campioni) ---")
print(f"Temperatura media:   {T_media:.2f} +- {T_err:.2f} K   (attesa {T_attesa:.2f} K)")
print(f"Std della T:         {T_prod.std():.2f} K        (attesa {std_T_attesa:.2f} K)")
print(f"<E_kin> per atomo:   {ekin_media * 1000:.3f} +- {ekin_err * 1000:.3f} meV   "
      f"(attesa {ekin_attesa * 1000:.3f} meV)")
print(f"<E_pot> per atomo:   {epot_media:.5f} +- {epot_err:.5f} eV")
verdetto = "compatibile con zero" if abs(pend) < 2 * pend_err else "ATTENZIONE: possibile deriva"
print(f"Pendenza di E_pot:   {pend:+.4f} +- {pend_err:.4f} meV/atomo/ps   ({verdetto})")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))

ax[0].plot(time_ps, temp, lw=0.8)
ax[0].axhline(T_TARGET, color="gray", ls="--", label="T imposta")
ax[0].axvspan(0, T_EQ_PS, color="gray", alpha=0.2, label="equilibrazione (scartata)")
ax[0].set(xlabel="tempo [ps]", ylabel="T [K]", title="Temperatura")
ax[0].legend()

ax[1].plot(time_ps, e_pot, lw=0.8)
ax[1].axhline(epot_media, color="gray", ls="--", label="media (produzione)")
ax[1].axvspan(0, T_EQ_PS, color="gray", alpha=0.2)
ax[1].set(xlabel="tempo [ps]", ylabel="E_pot [eV/atomo]", title="Energia potenziale: raggiunge un plateau?")
ax[1].legend()

ax[2].hist(T_prod, bins=25, density=True, alpha=0.6, label="simulazione")
x = np.linspace(T_prod.min(), T_prod.max(), 200)
gauss = np.exp(-0.5 * ((x - T_attesa) / std_T_attesa) ** 2) / (std_T_attesa * np.sqrt(2 * np.pi))
ax[2].plot(x, gauss, "k--", label="gaussiana attesa")
ax[2].set(xlabel="T [K]", ylabel="densita' di probabilita'", title="Fluttuazioni della temperatura")
ax[2].legend()

plt.tight_layout()
plt.savefig("Tersoff/Graphs/nvt_diamonte.png", dpi=150)
print("Grafico salvato in nvt_diamonte.png")