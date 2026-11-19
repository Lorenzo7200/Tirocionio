"""
Test: effetto del raggio di taglio di LJ (1.0, 1.5, 2.5 sigma) sul diamante, in NVE e NVT.

Per ogni caso si registrano energia totale, potenziale e cinetica (sovrapposte nello
stesso grafico), temperatura e due grandezze strutturali che distinguono un cristallo
da un fluido: lo spostamento quadratico medio (MSD) dalle posizioni iniziali e la RDF
finale. La coordinazione (R_BOND = 1.85 A) da sola puo' ingannare: in un gas denso
come questo anche atomi non legati cadono entro 1.85 A.
"""
import numpy as np
import matplotlib.pyplot as plt

from ase import units
from ase.build import bulk
from ase.calculators.lj import LennardJones
from ase.constraints import FixCom
from ase.geometry.rdf import get_rdf
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from ase.md.verlet import VelocityVerlet
from ase.neighborlist import neighbor_list

# --- parametri (gli stessi degli script del diamante) ---
T_TARGET = 300.0
DT_FS = 1.0
T_TOT_PS = 5.0
N_REP = 2
SEED = 4
LOG_STEPS = 10
FRAME_STEPS = 100
FRICTION = 0.01            # [1/fs], solo NVT
EPSILON = 1.0              # [eV]
A_LATT = 3.567             # [A]
R_BOND = 1.85              # [A]
CUTOFFS = [1.0, 1.5, 2.5]  # raggio di taglio in unita' di sigma
D_NN = A_LATT * np.sqrt(3) / 4
SIGMA = D_NN / 2 ** (1 / 6)    # minimo della coppia esattamente a D_NN (d_nn/sigma = 1.122)


def simulate(ensemble, rc_sigma):
    """Esegue una simulazione e restituisce un dizionario di serie temporali."""
    atoms = bulk("C", "diamond", a=A_LATT, cubic=True).repeat(N_REP)
    n = len(atoms)
    atoms.calc = LennardJones(
        epsilon=EPSILON, sigma=SIGMA,
        rc=rc_sigma * SIGMA, ro=0.8 * rc_sigma * SIGMA, smooth=True,
    )
    rng = np.random.default_rng(SEED)
    if ensemble == "NVE":
        # partendo dal reticolo perfetto metà dell'energia cinetica diventa potenziale
        thermalize_momenta(atoms, temperature_K=2 * T_TARGET, rng=rng)
        Stationary(atoms)
        dyn = VelocityVerlet(atoms, timestep=DT_FS * units.fs)
    else:
        thermalize_momenta(atoms, temperature_K=T_TARGET, rng=rng)
        Stationary(atoms)
        atoms.set_constraint(FixCom())
        dyn = Langevin(atoms, timestep=DT_FS * units.fs, temperature_K=T_TARGET,
                       friction=FRICTION / units.fs, fixcm=False, rng=rng)

    r0 = atoms.get_positions().copy()    # ASE non riporta le posizioni nella cella: MSD ok
    out = {k: [] for k in ["t", "epot", "ekin", "T", "coord", "msd", "dmin"]}
    frames = []

    def registra():
        out["t"].append(dyn.get_time() / (1000 * units.fs))
        out["epot"].append(atoms.get_potential_energy() / n)
        out["ekin"].append(atoms.get_kinetic_energy() / n)
        out["T"].append(atoms.get_temperature())
        i = neighbor_list("i", atoms, R_BOND)
        out["coord"].append(np.bincount(i, minlength=n).mean())
        out["msd"].append(((atoms.get_positions() - r0) ** 2).sum(axis=1).mean())
        d = atoms.get_all_distances(mic=True)
        out["dmin"].append(d[np.triu_indices(n, 1)].min())

    dyn.attach(registra, interval=LOG_STEPS)
    dyn.attach(lambda: frames.append(atoms.copy()), interval=FRAME_STEPS)
    with np.errstate(all="ignore"):
        try:
            dyn.run(int(T_TOT_PS * 1000 / DT_FS))
        except ValueError:
            print(f"  !! {ensemble} rc={rc_sigma} sigma: simulazione interrotta (posizioni NaN)")
    res = {k: np.array(v) for k, v in out.items()}
    res["etot"] = res["epot"] + res["ekin"]
    # RDF media sull'ultimo terzo dei frame (rmax < meta' cella = 3.57 A)
    ultimi = frames[-max(2, len(frames) // 3):]
    rdfs = [get_rdf(f, 3.5, 70)[0] for f in ultimi]
    res["rdf"] = np.mean(rdfs, axis=0)
    res["r"] = get_rdf(ultimi[0], 3.5, 70)[1]
    return res


for ens in ["NVE", "NVT"]:
    print(f"\n=== {ens} (T = {T_TARGET} K, dt = {DT_FS} fs, {T_TOT_PS} ps, sigma = {SIGMA:.3f} A) ===")
    ris = {rc: simulate(ens, rc) for rc in CUTOFFS}
    for rc, r in ris.items():
        print(f"rc = {rc} sigma: E_pot {r['epot'][0]:+.3f} -> {r['epot'][-1]:+.3f} eV/atomo | "
              f"T {r['T'][0]:.0f} -> media ultima meta' {r['T'][len(r['T']) // 2:].mean():.0f} K "
              f"(max {r['T'].max():.0f}) | E_tot std {r['etot'].std():.1e} eV/atomo | "
              f"MSD finale {r['msd'][-1]:.2f} A^2 | coord. {r['coord'][0]:.2f} -> {r['coord'][-1]:.2f} | "
              f"d_min {r['dmin'].min():.2f} A")

    fig, ax = plt.subplots(4, len(CUTOFFS), figsize=(5 * len(CUTOFFS), 13), squeeze=False)
    for j, rc in enumerate(CUTOFFS):
        r = ris[rc]
        ax[0, j].plot(r["t"], r["etot"], label="E_tot", color="k")
        ax[0, j].plot(r["t"], r["epot"], label="E_pot", color="tab:blue")
        ax[0, j].plot(r["t"], r["ekin"], label="E_cin (termica)", color="tab:red")
        ax[0, j].set(title=f"{ens}, rc = {rc} sigma", xlabel="tempo [ps]", ylabel="energia [eV/atomo]")
        ax[0, j].legend()
        ax[1, j].plot(r["t"], r["T"])
        ax[1, j].axhline(T_TARGET, color="gray", ls="--")
        ax[1, j].set(xlabel="tempo [ps]", ylabel="T [K]", title="Temperatura")
        ax[2, j].semilogy(r["t"], np.maximum(r["msd"], 1e-4), color="tab:green")
        ax[2, j].set(xlabel="tempo [ps]", ylabel="MSD [A^2] (log)", title="Spostamento dalle posizioni iniziali")
        ax2 = ax[2, j].twinx()
        ax2.plot(r["t"], r["coord"], color="tab:orange", ls="--")
        ax2.set_ylabel("coordinazione (R=1.85 A)", color="tab:orange")
        ax[3, j].plot(r["r"], r["rdf"])
        ax[3, j].axvline(D_NN, color="gray", ls=":")
        ax[3, j].axvline(A_LATT * np.sqrt(2) / 2, color="gray", ls=":")
        ax[3, j].set(xlabel="r [A]", ylabel="g(r)", title="RDF finale (linee: 1o e 2o vicini del diamante)")
    plt.tight_layout()
    plt.savefig(f"/mnt/user-data/outputs/cutoff_{ens.lower()}.png", dpi=110)
    plt.close(fig)