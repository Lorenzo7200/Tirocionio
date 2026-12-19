"""Confronta le corse complete di mace_melt_quench.py senza richiamare MACE.

Uso: python confronta_melt_quench.py [cartella_melt_quench]
Richiede numpy e matplotlib. Non modifica gli stati originali. Le percentuali
sono medie temporali nella singola corsa, non stime di ibridazione elettronica.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path.home() / "Documents" / "tirocinio" / "NNIP" / "Tests" / "stability_tests" / "melt_quench"
PHASES = ("melt", "liquid", "finish")
RC = 1.85


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def geometry(x, side):
    # Immagine minima nella scatola cubica periodica.
    v = x[None, :, :] - x[:, None, :]
    v -= side * np.rint(v / side)
    d = np.linalg.norm(v, axis=2)
    np.fill_diagonal(d, np.inf)
    return v, d


def analyze(folder, out, cfg, summary):
    data = table(folder / "observations.csv")
    times = data["t_fs"].astype(int)
    step = cfg["block_fs"]
    if not np.array_equal(times, np.arange(0, cfg["ends_fs"]["finish"] + 1, step)):
        raise ValueError("Serie temporale incompleta")
    n = 8 * cfg["rep"]**3
    # Il programma parte dal diamante ideale dilatato: d1 = sqrt(3) a / 4.
    side = cfg["rep"] * 4 * data["dmin_A"][0] / np.sqrt(3)
    result = dict(run=folder.name, rho=cfg["rho"], seed=cfg["seed"], N=n,
                  dt_fs=cfg["dt_fs"], gamma_fs_inv=cfg["gamma_fs_inv"],
                  T_fine_rampa_K=data["T_K"][times == cfg["ends_fs"]["quench"]][0])
    angles = {3: [], 4: []}
    cuts = (1.75, RC, 1.95)
    coord = {rc: [] for rc in cuts}
    curves = {}
    for phase in PHASES:
        info = summary["phase_stats"][phase]
        sel = (times >= info["start_fs"]) & (times <= info["end_fs"])
        curves[phase] = table(folder / f"msd_{phase}.csv")
        result["T_K_" + phase] = data["T_K"][sel].mean()
        result["P_GPa_" + phase] = np.nanmean(data["P_GPa"][sel])
        result["spread_eV_A_" + phase] = data["spread_rms_eV_A"][sel].mean()
        result["MSD_A2_1ps_" + phase] = curves[phase]["msd_A2"][np.isclose(curves[phase]["lag_ps"], 1)][0]
        # Contatti geometrici confrontati fra tempi separati da 1 ps.
        # Non si impone che la coppia rimanga vicina negli istanti intermedi.
        contacts = []
        for t, dmin in zip(times[sel], data["dmin_A"][sel]):
            state = read(folder / "states" / f"{t:07d}.json")
            x = np.asarray(state["positions"])
            v, d = geometry(x, side)
            if x.shape != (n, 3) or state["row"]["t_fs"] != t or not np.isclose(d.min(), dmin):
                raise ValueError(f"Stato incoerente a {t} fs")
            mask = d < RC
            contacts.append(np.flatnonzero(np.triu(mask, 1)))
            if phase != "finish":
                continue
            for rc in cuts:
                coord[rc].append((d < rc).sum(axis=1))
            for k in angles:
                # Si separano gli angoli in base alla coordinazione del centro.
                idx = mask & (mask.sum(axis=1) == k)[:, None]
                u = (v[idx] / d[idx][:, None]).reshape(-1, k, 3)
                i, j = np.triu_indices(k, 1)
                cos = (u[:, i] * u[:, j]).sum(axis=2)
                angles[k].extend(np.degrees(np.arccos(cos.clip(-1, 1))).ravel())
        lag = 1000 // step
        retained = [np.isin(a, b).mean() for a, b in zip(contacts, contacts[lag:]) if len(a)]
        result["contatti_1ps_pct_" + phase] = 100 * np.mean(retained)
    for rc, counts in coord.items():
        z = np.asarray(counts)
        result[f"Zmedio_{rc}"] = z.mean()
        for k in (2, 3, 4):
            result[f"Z{k}_pct_{rc}"] = 100 * (z == k).mean()
        result[f"altri_pct_{rc}"] = 100 * ((z < 2) | (z > 4)).mean()
    for k, values in angles.items():
        result[f"angolo_Z{k}_deg"] = np.mean(values) if values else np.nan
    plot(folder, out, result, data, curves, angles)
    return result


def plot(folder, out, r, data, curves, angles):
    ink, teal, orange, blue = "#152e42", "#00776d", "#bf4a1f", "#3962b4"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a7b6c0", "legend.frameon": False})
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.6))
    fig.subplots_adjust(left=.085, right=.97, top=.825, bottom=.145, wspace=.26, hspace=.51)
    fig.text(.055,.939,"Carbonio   /   Dal liquido alla struttura raffreddata",fontsize=20,weight="bold")
    fig.text(.055,.89,f"{r['N']} atomi    •    {r['rho']:g} g/cm³    •    seed {r['seed']}    •    FAST, 5 reti    •    senza D2    •    passo {r['dt_fs']:g} fs",fontsize=12,color=teal)
    a, b, c, d = axs.flat
    for ax, title in zip(axs.flat, ["01   Raffreddamento", "02   Mobilità atomica",
                                   "03   Distanze fra atomi", "04   Angoli C–C–C finali"]):
        ax.set_title(title, loc="left", pad=10, fontsize=13, weight="bold")
        ax.grid(axis="y", alpha=.2)
        ax.tick_params(labelsize=9)
    t = data["t_fs"] / 1000
    a.plot(t, data["T_K"], color=teal, lw=.9, label="Atomi")
    a.plot(t, data["bath_K"], color=orange, lw=2, label="Bagno")
    a.set(xlim=(7.85,10), ylim=(0, 1.14 * max(5500, data["T_K"][(t>=7.85)&(t<=10)].max())), xlabel="Tempo dall’inizio (ps)", ylabel="Temperatura (K)")
    a.scatter([8.47], [r["T_fine_rampa_K"]], color=ink, s=22, zorder=5)
    a.annotate(f'{r["T_fine_rampa_K"]:.0f} K a 8,47 ps', (8.47,r["T_fine_rampa_K"]),
               xytext=(8.86, 3350), arrowprops={"arrowstyle":"->","color":ink})
    a.legend(loc="upper right", ncol=2)
    for p, label, col in zip(PHASES, ["9000 K", "5000 K", "300 K"], [orange,blue,teal]):
        curve = curves[p]
        b.semilogy(curve["lag_ps"][1:], curve["msd_A2"][1:], color=col, label=label,lw=2)
        rdf = table(folder / f"rdf_{p}.csv")
        c.plot(rdf["r_A"], rdf["g_r"], color=col, label=label, lw=1.9)
    b.set(xlabel="Intervallo fra due istanti (ps)", ylabel="MSD (Å², scala logaritmica)", xlim=(0,1))
    b.legend(loc="center right")
    c.axvline(RC, color=ink, ls="--", lw=1, label="Soglia di 1,85 Å")
    c.set(xlim=(.9,rdf["r_A"][-1]), xlabel="Distanza (Å)", ylabel="Distribuzione radiale g(r)")
    c.legend(loc="upper right", ncol=2,fontsize=9)
    for k,col in [(3,teal),(4,blue)]:
        if angles[k]:
            mean = np.mean(angles[k])
            d.hist(angles[k], bins=np.arange(0,181,4), density=True, histtype="step",
                   color=col,lw=2,label=f'{k} vicini  ·  media {mean:.1f}°')
    d.set(xlim=(40,180), xlabel="Angolo (°)", ylabel="Densità di probabilità (1/°)")
    d.legend(loc="upper left",fontsize=9)
    fig.text(.055,.062,"Le temperature in legenda indicano il bagno. Mobilità e distribuzioni sono calcolate sugli ultimi 2 ps di ciascuna fase.",fontsize=10)
    fig.text(.055,.035,"Ogni curva angolare ha area unitaria. I vicini sono definiti geometricamente e non determinano da soli l’ibridazione.",fontsize=10)
    fig.savefig(out / f"{folder.name}.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=BASE)
    base = parser.parse_args().root.expanduser()
    if not base.is_dir():
        parser.error(f"Cartella assente: {base}")
    out = base / "confronto"
    out.mkdir(exist_ok=True)
    rows = []
    for path in sorted(base.glob("*/summary.json")):
        try:
            cfg = read(path.parent / "config.json")
            summary = read(path)
            if not summary["finished"] or cfg["committee"] != "fast" or cfg["D2"] or cfg["ends_fs"]["finish"] != 12470:
                print("Esclusa corsa incompleta o con protocollo diverso", path.parent.name)
                continue
            r = analyze(path.parent, out, cfg, summary)
            rows.append(r)
            print(f"{r['run']}   T = {r['T_K_finish']:.1f} K   Z3 = {r['Z3_pct_1.85']:.2f}%   Z4 = {r['Z4_pct_1.85']:.2f}%")
        except (ValueError, KeyError, IndexError, OSError) as exc:
            print("Esclusa", path.parent.name, exc)
    if not rows:
        parser.error("Nessuna corsa completa compatibile nella cartella indicata")
    save(out / "confronto.csv", rows)
    print("Grafici e tabella in", out)


if __name__ == "__main__":
    main()
