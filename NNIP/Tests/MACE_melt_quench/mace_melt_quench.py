#!/usr/bin/env python3
"""Carbonio periodico a volume costante con cinque reti FAST in float64, senza D2."""

import argparse
import csv
import hashlib
import json
import math
import shlex
import shutil
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import units
from ase.build import bulk
from ase.io import write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from ase.md.verlet import VelocityVerlet

ROOT = Path.home() / "Documents" / "tirocinio" / "NNIP"
OUTPUT_DIR = ROOT / "Tests" / "stability_tests" / "melt_quench"
MASS = 1.66053906660  # da u/Å³ a g/cm³
RC = 1.85  # soglia geometrica per la diagnostica, non il cutoff MACE


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False))
    tmp.replace(path)


def temperature(a):
    p, m = a.get_momenta(), a.get_masses()
    kcm = (p.sum(axis=0) ** 2).sum() / (2 * m.sum())
    return float(2 * (a.get_kinetic_energy() - kcm) / ((3 * len(a) - 3) * units.kB))


def diamond(rho, rep, seed):
    a = bulk("C", "diamond", a=3.569947, cubic=True).repeat((rep,) * 3)
    L = (MASS * a.get_masses().sum() / rho) ** (1 / 3)
    a.set_cell(np.eye(3) * L, scale_atoms=True)
    thermalize_momenta(a, temperature_K=9000, rng=np.random.default_rng(seed))
    Stationary(a, preserve_temperature=False)
    a.set_momenta(a.get_momenta() * np.sqrt(9000 / temperature(a)))
    return a


def geometry(a):
    # La cella resta cubica. Vettori verso le immagini periodiche più vicine.
    L = a.cell.lengths()
    v = a.positions[None, :, :] - a.positions[:, None, :]
    v -= L * np.rint(v / L)
    d = np.linalg.norm(v, axis=2)
    np.fill_diagonal(d, np.inf)
    return v, d


def measure(a, pressure=False):
    if pressure:
        p = -np.trace(a.get_stress(voigt=False, include_ideal_gas=True)) / (3 * units.GPa)
    f = a.get_forces()
    members = np.asarray(a.calc.results["forces_comm"])
    if members.shape != (5, len(a), 3):
        raise RuntimeError("Il comitato non è completo")
    var = members.var(axis=0, ddof=1).sum(axis=1)
    d = geometry(a)[1]
    result = dict(
        T_K=temperature(a),
        U_eV=float(a.get_potential_energy()),
        K_eV=float(a.get_kinetic_energy()),
        dmin_A=float(d.min()),
        Fmax_eV_A=float(np.linalg.norm(f, axis=1).max()),
        Frms_eV_A=float(np.sqrt((f * f).sum(axis=1).mean())),
        spread_rms_eV_A=float(np.sqrt(var.mean())),
        spread_max_eV_A=float(np.sqrt(var.max())),
        z_mean=float((d < RC).sum(axis=1).mean()),
    )
    if not np.isfinite(list(result.values())).all() or (pressure and not np.isfinite(p)):
        raise FloatingPointError("Osservabile non finita")
    result["P_GPa"] = float(p) if pressure else None
    return result


def guard(row):
    # Soglie cautelative della prova, non misure dell'accuratezza del potenziale.
    if row["dmin_A"] < 0.90 or row["Fmax_eV_A"] > 300 or row["T_K"] > 20000:
        raise RuntimeError(f"Arresto cautelativo, controllare la configurazione: {row}")


def bath(a, dt, rng, gamma, T):
    return Langevin(
        a, timestep=dt * units.fs, temperature_K=T, friction=gamma / units.fs, fixcm=False, rng=rng
    )


def nve_pair(a, dt, fs, folder):
    """Due diramazioni. Lo stato e il generatore della NVT restano invariati."""
    folder.mkdir(exist_ok=True)
    write(folder / "start.traj", a.copy())
    results = []
    for h in (dt, dt / 2):
        b = a.copy()
        b.calc = a.calc
        dyn = VelocityVerlet(b, timestep=h * units.fs)
        energy = []
        with (folder / f"nve_{h:g}fs.csv").open("w", newline="") as fp:
            wr = csv.writer(fp)
            wr.writerow(["step", "t_fs", "delta_meV_atom", "T_K", "dmin_A", "spread_rms_eV_A"])
            for k in range(round(fs / h) + 1):
                if k:
                    dyn.step()
                r = measure(b)
                guard(r)
                value = r["U_eV"] + r["K_eV"]
                if not k:
                    e0 = value
                energy.append((value - e0) * 1000 / len(b))
                wr.writerow([k, k * h, energy[-1], r["T_K"], r["dmin_A"], r["spread_rms_eV_A"]])
        results.append(
            dict(
                dt_fs=h,
                duration_fs=fs,
                max_abs_meV_atom=max(map(abs, energy)),
                final_meV_atom=energy[-1],
                std_meV_atom=float(np.std(energy)),
            )
        )
        print("NVE", results[-1], flush=True)
    x, y = [item["max_abs_meV_atom"] for item in results]
    info = dict(runs=results, ratio=x / y if y else None, T_start_K=temperature(a))
    dump(folder / "nve.json", info)
    return info


# Tempi assoluti in fs. Il pilot coincide con l'inizio della fase a 9000 K.
ENDS = {"pilot": 100, "melt": 4000, "liquid": 8000, "quench": 8470, "finish": 12470}
PROBES = {"pilot": 20, "melt": 50}
BLOCK = 10  # fs fra due salvataggi consistenti
PHASES = ("melt", "liquid", "quench", "finish")


def schedule(fs):
    if fs <= ENDS["melt"]:
        return "melt", 9000.0
    if fs <= ENDS["liquid"]:
        return "liquid", 5000.0
    if fs <= ENDS["quench"]:
        u = (fs - ENDS["liquid"]) / (ENDS["quench"] - ENDS["liquid"])
        return "quench", 5000.0 * (300.0 / 5000.0) ** u
    return "finish", 300.0


def checkpoint(folder, fs, a, rng, row):
    # Un singolo file per tempo contiene sia lo stato MD sia lo stato del rumore.
    # Il renaming lascia intatto l'ultimo blocco valido in caso di interruzione.
    path = folder / "states" / f"{fs:07d}.json"
    dump(
        path,
        dict(
            row=row,
            positions=a.positions.tolist(),
            momenta=a.get_momenta().tolist(),
            rng=rng.bit_generator.state,
        ),
    )


def restore(directory, a, rng):
    files = sorted((directory / "states").glob("*.json"))
    if not files:
        return None
    if [int(f.stem) for f in files] != list(range(0, int(files[-1].stem) + 1, BLOCK)):
        raise ValueError("Sequenza dei salvataggi incompleta")
    state = json.loads(files[-1].read_text())
    a.positions[:] = state["positions"]
    a.set_momenta(state["momenta"])
    rng.bit_generator.state = state["rng"]
    fs = int(files[-1].stem)
    if fs != state["row"]["t_fs"]:
        raise ValueError("Tempo di ripartenza incoerente")
    return fs


def simulate(a, cfg, dest, goal):
    rng = np.random.default_rng(cfg["seed"] + 881)
    dt = cfg["dt_fs"]
    current = restore(dest, a, rng)
    if current is None:
        current = 0
        row = dict(t_fs=0, phase="start", bath_K=9000.0, **measure(a, True))
        guard(row)
        checkpoint(dest, 0, a, rng, row)
    stop = ENDS[goal]
    if current > stop:
        raise ValueError("Percorso già oltre la fase richiesta. Scegli una fase successiva.")
    dyn = bath(a, dt, rng, cfg["gamma_fs_inv"], schedule(current)[1])
    start = time.monotonic()
    start_fs = current
    print(f"Riparto da {current} fs con T = {temperature(a):.1f} K, arrivo a {stop} fs", flush=True)
    while True:
        # Dopo un'interruzione a un confine, recupera anche un controllo NVE mancante.
        for key, duration in PROBES.items():
            dest_nve = dest / ("nve_" + key)
            if current == ENDS[key] and not (dest_nve / "nve.json").exists():
                info = nve_pair(a, dt, duration, dest_nve)
                print(f"Rapporto degli scarti massimi = {info['ratio']}", flush=True)
        if current == stop:
            break
        for k in range(1, round(BLOCK / dt) + 1):
            t = current + k * dt
            name, target = schedule(t)
            dyn.set_temperature(temperature_K=target)
            dyn.step()
            r = measure(a, pressure=(t % 50 == 0))
            try:
                guard(r)
            except RuntimeError:
                write(dest / "alert.traj", a.copy())
                dump(dest / "alert.json", dict(t_fs=t, phase=name, **r))
                raise
            if k == 1:
                lo, hi, peak = r["dmin_A"], r["Fmax_eV_A"], r["spread_max_eV_A"]
            lo = min(lo, r["dmin_A"])
            hi = max(hi, r["Fmax_eV_A"])
            peak = max(peak, r["spread_max_eV_A"])
        current += BLOCK
        row = dict(
            t_fs=current,
            phase=name,
            bath_K=target,
            **r,
            block_dmin_A=lo,
            block_Fmax_eV_A=hi,
            block_spread_max_eV_A=peak,
        )
        checkpoint(dest, current, a, rng, row)
        if current % 50 == 0 or current == stop:
            elapsed = time.monotonic() - start
            print(
                f"{current / 1000:6.3f} ps · {name} · bagno {target:.0f} K · "
                f"T {r['T_K']:.0f} K · distanza min {lo:.3f} Å · "
                f"dispersione RMS {r['spread_rms_eV_A']:.3f} eV/Å · "
                f"{elapsed * dt / (current - start_fs):.3f} s/passo incluse NVE",
                flush=True,
            )


def save_table(path, rows):
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def structure(frames, tag, dest):
    """Stime sulla seconda metà della fase. MSD a più origini, con coordinate non avvolte."""
    n = len(frames[0])
    L = frames[0].cell.lengths()[0]
    edges = np.linspace(0, L / 2, 101)
    pairs = np.zeros(100)
    angles = np.zeros(90)
    bins = np.linspace(0, 180, 91)
    counts = {cut: np.zeros(6, dtype=int) for cut in (1.75, RC, 1.95)}
    nearest = []
    for a in frames:
        v, d = geometry(a)
        pairs += np.histogram(d, edges)[0]
        nn = np.argsort(d, axis=1)[:, :4]
        nearest.append(nn)
        for cut, hist in counts.items():
            num = (d < cut).sum(axis=1)
            hist += np.bincount(np.minimum(num, 5), minlength=6)
        for i in range(n):
            sel = d[i] < RC
            u = v[i, sel] / d[i, sel, None]
            if len(u) >= 2:
                cos = (u @ u.T)[np.triu_indices(len(u), k=1)]
                angles += np.histogram(np.degrees(np.arccos(cos.clip(-1, 1))), bins)[0]
    norm = len(frames) * n * (n / L**3) * 4 * np.pi / 3 * np.diff(edges**3)
    g = pairs / norm
    radius = (edges[:-1] + edges[1:]) / 2
    save_table(dest / f"rdf_{tag}.csv", [dict(r_A=r, g_r=h) for r, h in zip(radius, g)])
    angle_x = (bins[:-1] + bins[1:]) / 2
    angle_y = angles / (max(angles.sum(), 1) * np.diff(bins))
    save_table(
        dest / f"angoli_{tag}.csv",
        [dict(angle_deg=x, prob_per_deg=y) for x, y in zip(angle_x, angle_y)],
    )
    # L'integratore mantiene le posizioni continue oltre i bordi della scatola.
    x = np.array([a.positions for a in frames])
    x -= x.mean(axis=1, keepdims=True)
    # Frazione dei quattro vicini più prossimi ancora presenti dopo un ritardo.
    # Non è una definizione di legame chimico.
    knn = np.array(nearest)
    lag_rows = [dict(lag_ps=0.0, msd_A2=0.0, retained_4nn=1.0, origins=len(x))]
    for j in range(1, len(x) // 2 + 1):
        msd = np.mean(((x[j:] - x[:-j]) ** 2).sum(axis=2))
        keep = (knn[j:, :, :, None] == knn[:-j, :, None, :]).any(axis=3).mean()
        lag_rows.append(
            dict(lag_ps=j * BLOCK / 1000, msd_A2=msd, retained_4nn=keep, origins=len(x) - j)
        )
    save_table(dest / f"msd_{tag}.csv", lag_rows)
    coordination = []
    for cut, hist in counts.items():
        coordination.append(
            dict(
                cutoff_A=cut,
                **{
                    k: f
                    for k, f in zip(("z0", "z1", "z2", "z3", "z4", "z5plus"), hist / hist.sum())
                },
            )
        )
    save_table(dest / f"coordinazione_{tag}.csv", coordination)
    return (
        dict(frames=len(x), max_lag=lag_rows[-1], coordination=coordination),
        (radius, g, angle_x, angle_y, lag_rows),
    )


def analyze(dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = json.loads((dest / "config.json").read_text())
    a = diamond(cfg["rho"], cfg["rep"], cfg["seed"])
    states = [json.loads(path.read_text()) for path in sorted((dest / "states").glob("*.json"))]
    if not states:
        return
    rows = [s["row"] for s in states]
    save_table(dest / "observations.csv", rows)
    with Trajectory(str(dest / "trajectory.traj"), "w") as traj:
        for s in states:
            a.positions[:] = s["positions"]
            a.set_momenta(s["momenta"])
            traj.write(a.copy())
    write(dest / "last_state.traj", a.copy())
    final = rows[-1]["t_fs"]
    report = dict(
        end_fs=final,
        finished=final == ENDS["finish"],
        rho_g_cm3=cfg["rho"],
        phase_stats={},
        D2=False,
    )
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    t = np.array([x["t_fs"] for x in rows]) / 1000
    ax[0, 0].plot(t, [x["T_K"] for x in rows], label="Atomi", lw=1)
    ax[0, 0].plot(t, [x["bath_K"] for x in rows], label="Bagno", color="#d55e00")
    ax[0, 0].legend()
    ax[0, 0].set_ylabel("Temperatura [K]")
    for axis, key, title in [
        (ax[0, 1], "P_GPa", "Pressione [GPa]"),
        (ax[1, 0], "spread_rms_eV_A", "Disaccordo RMS [eV/Å]"),
        (ax[1, 1], "z_mean", "Coordinazione media a 1,85 Å"),
    ]:
        good = [i for i, x in enumerate(rows) if x[key] is not None]
        axis.plot(t[good], [rows[i][key] for i in good], ".-", ms=3, lw=1)
        axis.set_ylabel(title)
    for axis in ax.flat:
        axis.grid(alpha=0.22)
        axis.set_xlabel("Tempo [ps]")
        for name in PHASES[:-1]:
            if final > ENDS[name]:
                axis.axvline(ENDS[name] / 1000, color=".55", lw=0.8, ls="--")
    fig.savefig(dest / "dinamica.png", dpi=155)
    plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for tag in PHASES:
        segment = [s for s in states if s["row"]["phase"] == tag]
        if not segment:
            continue
        selected = segment[len(segment) // 2 :]
        frames = []
        for s in selected:
            a.positions[:] = s["positions"]
            frames.append(a.copy())
        values = [s["row"] for s in selected]
        stat, curves = structure(frames, tag, dest)
        stat.update(
            start_fs=values[0]["t_fs"],
            end_fs=values[-1]["t_fs"],
            completed=final >= ENDS[tag],
            mean_T_K=float(np.mean([r["T_K"] for r in values])),
            mean_spread_eV_A=float(np.mean([r["spread_rms_eV_A"] for r in values])),
            min_distance_full_phase_A=min(s["row"]["block_dmin_A"] for s in segment),
            peak_force_full_phase_eV_A=max(s["row"]["block_Fmax_eV_A"] for s in segment),
            peak_spread_full_phase_eV_A=max(s["row"]["block_spread_max_eV_A"] for s in segment),
        )
        report["phase_stats"][tag] = stat
        r, g, ang, p, lag = curves
        if tag == "quench":
            continue
        label = dict(melt="Bagno a 9000 K", liquid="Bagno a 5000 K", finish="Bagno a 300 K")[tag]
        ax[0, 0].plot(r, g, label=label)
        ax[0, 1].plot(ang, p)
        for axis, key in [(ax[1, 0], "msd_A2"), (ax[1, 1], "retained_4nn")]:
            axis.plot([row["lag_ps"] for row in lag], [row[key] for row in lag])
    for axis, (xl, yl) in zip(
        ax.flat,
        [
            ("Distanza [Å]", "g(r)"),
            ("Angolo [°]", "Densità di probabilità [1/°]"),
            ("Ritardo [ps]", "MSD [Å²]"),
            ("Ritardo [ps]", "Frazione di vicini mantenuti"),
        ],
    ):
        axis.grid(alpha=0.22)
        axis.set(xlabel=xl, ylabel=yl)
    if ax[0, 0].lines:
        ax[0, 0].legend()
    fig.suptitle("Seconda metà di ciascuna fase a bagno costante disponibile")
    fig.savefig(dest / "struttura.png", dpi=155)
    plt.close(fig)
    for k in PROBES:
        f = dest / ("nve_" + k) / "nve.json"
        if f.exists():
            report["nve_" + k] = json.loads(f.read_text())
            fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
            for data in report["nve_" + k]["runs"]:
                dt = data["dt_fs"]
                table = np.loadtxt(f.parent / f"nve_{dt:g}fs.csv", delimiter=",", skiprows=1)
                axis.plot(table[:, 1], table[:, 2], label=f"Δt = {dt:g} fs")
            axis.set(xlabel="Tempo [fs]", ylabel="ΔE/N [meV/atomo]", title="Energia totale in NVE")
            axis.legend()
            axis.grid(alpha=0.22)
            fig.savefig(f.parent / "energia.png", dpi=150)
            plt.close(fig)
    dump(dest / "summary.json", report)
    for name, item in report["phase_stats"].items():
        print(
            f"{name} · media seconda metà disponibile {item['mean_T_K']:.0f} K · "
            f"dispersione RMS {item['mean_spread_eV_A']:.3f} eV/Å"
        )


def hashes(paths):
    return {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


def command(dest, stage):
    return shlex.join([sys.executable, str(Path(__file__).resolve()), stage, "--resume", str(dest)])


def main():
    import fcntl  # macOS e Linux

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=[*ENDS, "analyze"], help="Punto di arrivo cumulativo, oppure sola analisi"
    )
    parser.add_argument(
        "--from-probe",
        action="store_true",
        help="Importa i 20 fs salvati in prova_20fs accanto al programma",
    )
    parser.add_argument("--resume", type=Path, help="Cartella della simulazione da proseguire")
    parser.add_argument("--rho", type=float, help="Densità in g/cm³, predefinita 2.5")
    parser.add_argument("--rep", type=int, help="Numero di celle per lato, predefinito 2")
    parser.add_argument("--seed", type=int, help="Seme iniziale, predefinito 21")
    parser.add_argument(
        "--dt-fs", type=float, choices=(0.5, 0.25), help="Passo NVT, predefinito 0.5 fs"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--dry-run", action="store_true", help="Verifica gli input senza eseguire la dinamica"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Scegli un numero positivo di thread")
    dest = args.resume.expanduser().resolve(strict=True) if args.resume else None
    if args.from_probe and (dest is not None or args.stage == "analyze"):
        parser.error("Usa --from-probe solo per avviare una nuova simulazione dal pacchetto")
    if args.from_probe:
        dest = Path(__file__).resolve().parent / "prova_20fs"
    if args.stage == "analyze":
        if dest is None:
            parser.error("Per analyze specifica --resume con la cartella della simulazione")
        if not args.dry_run:
            analyze(dest)
        return
    paths = sorted((ROOT / "MACE" / "fast_exploration_models").glob("pk_*"))
    if len(paths) != 5 or not all(p.is_file() for p in paths):
        parser.error("Servono i cinque file FAST in NNIP/MACE/fast_exploration_models")
    signature = hashes(paths)
    if dest is None:
        rho = 2.5 if args.rho is None else args.rho
        seed = 21 if args.seed is None else args.seed
        rep = 2 if args.rep is None else args.rep
        if not math.isfinite(rho) or rho <= 0 or seed < 0 or rep < 2:
            parser.error("Usa densità positiva, seed >= 0 e rep >= 2")
        cfg = dict(
            protocol=1,
            rho=rho,
            seed=seed,
            rep=rep,
            dt_fs=args.dt_fs or 0.5,
            gamma_fs_inv=0.005,
            committee="fast",
            D2=False,
            hashes=signature,
            dtype="float64",
            device="cpu",
            ends_fs=ENDS,
            probe_fs=PROBES,
            threshold_A=RC,
            block_fs=BLOCK,
            bath="Langevin",
            ramp="exponential",
            initial="diamond",
            versions={p: version(p) for p in ("ase", "numpy", "torch", "mace-torch")},
        )
    else:
        if any(v is not None for v in [args.rho, args.seed, args.rep, args.dt_fs]):
            parser.error(
                "In ripartenza il protocollo è letto da config.json. Ometti rho, rep, seed e dt."
            )
        cfg = json.loads((dest / "config.json").read_text())
        if (
            cfg["hashes"] != signature
            or cfg["ends_fs"] != ENDS
            or cfg["probe_fs"] != PROBES
            or cfg["block_fs"] != BLOCK
            or cfg["protocol"] != 1
            or cfg["threshold_A"] != RC
            or cfg["D2"]
            or cfg["committee"] != "fast"
        ):
            parser.error("Modelli o protocollo diversi da quelli del salvataggio")
    a = diamond(cfg["rho"], cfg["rep"], cfg["seed"])
    nsteps = round(ENDS[args.stage] / cfg["dt_fs"])
    print(
        f"Diamante, {len(a)} atomi · densità {cfg['rho']} g/cm³ · L = {a.cell.lengths()[0]:.5f} Å"
    )
    print(f"FAST 5/5 · CPU float64 · {args.workers} × {args.threads} · senza D2")
    print(
        f"Traguardo {args.stage} a {ENDS[args.stage] / 1000:g} ps · {nsteps} passi NVT cumulativi"
    )
    print("Attenzione: bagno a 9000 K oltre le temperature esplorate in addestramento FAST.")
    if dest is not None:
        fs = restore(dest, a, np.random.default_rng()) or 0
        print(f"Ultimo salvataggio valido a {fs} fs")
        if args.from_probe and fs != 20:
            parser.error("La prova iniziale è incompleta")
        if fs > ENDS[args.stage]:
            parser.error("Fase già superata. Usa analyze o indica un traguardo successivo")
    if args.dry_run:
        if not Path(__file__).with_name("mace_parallel_calculator.py").is_file():
            parser.error("Manca mace_parallel_calculator.py nella cartella del programma")
        return
    from mace_parallel_calculator import ParallelMACECalculator, configure_threads

    configure_threads(args.threads)
    if dest is None or args.from_probe:
        name = (
            datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            + f"_rho{cfg['rho']:g}_N{len(a)}_s{cfg['seed']}"
        )
        dest = OUTPUT_DIR / name
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "states").mkdir()
        dump(dest / "config.json", cfg)
        if args.from_probe:
            original = Path(__file__).resolve().parent / "prova_20fs"
            for state in (original / "states").glob("*.json"):
                shutil.copyfile(state, dest / "states" / state.name)
            shutil.copyfile(original / "initial.traj", dest / "initial.traj")
        else:
            write(dest / "initial.traj", a.copy())
    with (dest / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Questa traiettoria è già in esecuzione")
        print("Risultati in", dest, flush=True)
        cmds = {k: command(dest, k) for k in [*ENDS, "analyze"]}
        (dest / "comandi.txt").write_text("".join(f"{k}\n{cmd}\n\n" for k, cmd in cmds.items()))
        print("Per ripartire dopo una interruzione usa", cmds[args.stage], flush=True)
        with (dest / "esecuzioni.jsonl").open("a") as fp:
            print(
                json.dumps(
                    dict(
                        date=datetime.now().isoformat(),
                        goal=args.stage,
                        workers=args.workers,
                        threads=args.threads,
                        versions={p: version(p) for p in ("ase", "numpy", "torch", "mace-torch")},
                    )
                ),
                file=fp,
            )
        try:
            with ParallelMACECalculator(
                paths, workers=args.workers, threads=args.threads, stress_mode="on-demand"
            ) as calc:
                a.calc = calc
                simulate(a, cfg, dest, args.stage)
        except (KeyboardInterrupt, Exception) as exc:
            print("Interruzione. Rimane disponibile l’ultimo blocco completo.", flush=True)
            with (dest / "interruzioni.log").open("a") as log:
                print(datetime.now(), type(exc).__name__, exc, file=log)
            raise
        analyze(dest)
        nxt = {"pilot": "melt", "melt": "liquid", "liquid": "finish", "quench": "finish"}.get(
            args.stage
        )
        print("Risultati in", dest)
        if nxt:
            print("Dopo aver esaminato la fase puoi continuare con")
            print(cmds[nxt])


if __name__ == "__main__":
    main()
