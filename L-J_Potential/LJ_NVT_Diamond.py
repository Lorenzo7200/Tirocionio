"""
Esercizio 2: diamante (64 atomi) con potenziale di Lennard-Jones, in NVT
(termostato di Langevin).
"""

import numpy as np
import matplotlib.pyplot as plt

from ase import units
from ase.build import bulk
from ase.calculators.lj import LennardJones
from ase.constraints import FixCom
from ase.io import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, thermalize_momenta

# ----------------------------------------------------------------------------
# PARAMETRI
# ----------------------------------------------------------------------------
T_TARGET = 300.0    # temperatura imposta dal termostato [K]
DT_FS = 1.0        # passo temporale [fs]
T_TOT_PS = 10.0    # durata totale della simulazione [ps]
T_EQ_PS = 0.5      # tempo di equilibrazione, scartato da tutte le medie [ps]
N_REP = 2          # la cella cubica fcc ha 4 atomi: 3x3x3 celle -> 108 atomi
SEED = 4           # seme del generatore casuale (velocita' iniziali E termostato)
LOG_STEPS = 10     # registro i dati ogni 10 passi
TRAJ_STEPS = 20    # salvo la geometria ogni 20 passi
N_BLOCKS = 5       # numero di blocchi per l'errore statistico sulle medie
FRICTION = 0.01    # attrito di Langevin [1/fs]: 0.01 -> il termostato "ricorda" ~100 fs

EPSILON = 1.0                           # profondita' della buca di LJ per il diamente [eV]
A_LATT = 3.567                          # parametro reticolare del diamante fcc [Angstrom] (minimo di energia a 0 K)
D_NN = A_LATT * np.sqrt(3) / 4          # distanza tra primi vicini nel diamante (1.545 A)
SIGMA = D_NN / 2 ** (1 / 6)             # scelgo sigma in modo che il minimo di LJ cada a D_NN

# ----------------------------------------------------------------------------
# 1. STRUTTURA
# ----------------------------------------------------------------------------
atoms = bulk("C", "diamond", a=A_LATT, cubic=True).repeat(N_REP)
n_atoms = len(atoms)
print(f"Atomi: {n_atoms}, cella: {atoms.cell.lengths()} Angstrom")

# ----------------------------------------------------------------------------
# 2. CALCULATOR
# ----------------------------------------------------------------------------
atoms.calc = LennardJones(
    epsilon=EPSILON,
    sigma=SIGMA,
    rc=2.5 * SIGMA,    # raggio di taglio
    ro=2.0 * SIGMA,    # da qui il potenziale va a zero in modo graduale
    smooth=True,
)

# ----------------------------------------------------------------------------
# CONTROLLO DELLA GEOMETRIA INIZIALE
# ----------------------------------------------------------------------------
distances = atoms.get_all_distances(mic=True)
np.fill_diagonal(distances, np.inf)

r_min = distances.min()

print(f"Distanza minima iniziale: {r_min:.6f} Å")

E0 = atoms.get_potential_energy()
F0 = atoms.get_forces()

print(f"Energia potenziale iniziale: {E0:.6f} eV")
print(f"Forza massima iniziale: {np.linalg.norm(F0, axis=1).max():.6e} eV/Å")

# ----------------------------------------------------------------------------
# 3. VELOCITA' INIZIALI
# ----------------------------------------------------------------------------
# Un solo generatore casuale, usato prima per le velocita' iniziali e poi dal
# termostato: un solo seme controlla tutto, quindi la simulazione e' riproducibile.
rng = np.random.default_rng(SEED)

# In NVT il termostato porta comunque la temperatura al valore voluto, quindi
# parto direttamente da T_TARGET (non serve il "2*T" usato in NVE).
# La temperatura iniziale e' solo approssimata (con 108 atomi il campionamento
# di Maxwell-Boltzmann e' rumoroso): non importa, la sistema il termostato.
thermalize_momenta(atoms, temperature_K=T_TARGET, rng=rng)
Stationary(atoms, preserve_temperature=True)  # azzero la quantita' di moto totale

# ----------------------------------------------------------------------------
# 4. DINAMICA NVT
# ----------------------------------------------------------------------------
# Il centro di massa viene tenuto fermo col vincolo FixCom (e non con
# fixcm=True di Langevin, deprecato da ASE 3.28 perche' non campiona la
# distribuzione NVT corretta, soprattutto nei sistemi piccoli).
# Conseguenza: i gradi di liberta' diventano 3N-3 e atoms.get_temperature() ne
# tiene conto.
atoms.set_constraint(FixCom())

# rng=rng: anche le forze casuali del termostato partono dal seme (altrimenti
# due esecuzioni identiche darebbero risultati diversi).
dyn = Langevin(
    atoms,
    timestep=DT_FS * units.fs,
    temperature_K=T_TARGET,
    friction=FRICTION / units.fs,
    fixcm=False,
    rng=rng,
)

time_ps, e_pot, e_kin, temp = [], [], [], []


def registra():
    """Chiamata ogni LOG_STEPS passi: salva energie e temperatura (per atomo)."""
    time_ps.append(dyn.get_time() / (1000 * units.fs))
    e_pot.append(atoms.get_potential_energy() / n_atoms)
    e_kin.append(atoms.get_kinetic_energy() / n_atoms)
    temp.append(atoms.get_temperature())


traj = Trajectory("L-J_Potential/Traj/nvt_diamonte.traj", "w", atoms)
dyn.attach(registra, interval=LOG_STEPS)
dyn.attach(traj.write, interval=TRAJ_STEPS)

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
plt.savefig("L-J_Potential/Graphs/nvt_diamonte.png", dpi=150)
print("Grafico salvato in nvt_diamonte.png")