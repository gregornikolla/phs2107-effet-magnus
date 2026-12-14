import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import least_squares
import json
import os
import time
from modele import *

plt.rcParams["font.size"] = 11


# Ajustement des 3 modèles de la méthodo sur chaque trajectoire mesurée (moindres carrés) :
#   M0 : chute libre (Cd = Cm = 0)
#   M1 : poids + traînée (Cm = 0)
#   M3 : poids + traînée + Magnus
# On ajuste en même temps les conditions initiales (x0, z0, vx0, vz0) et les coefficients.
# Durée : environ 3-4 minutes.

coups = lire_coups()

MODELES = {"M0": (False, False), "M1": (True, False), "M3": (True, True)}   # (Cd ajusté, Cm ajusté)
NOMS = {"M0": "Chute libre", "M1": "Poids + traînée", "M3": "Poids + traînée + Magnus"}


def ajustement(nom, modele):
    t, x, z = coups[nom].T
    avec_Cd, avec_Cm = MODELES[modele]
    # point de départ : position de la première image et vitesse sur les 5 premières images
    p0 = [x[0], z[0], (x[5] - x[0])/(t[5] - t[0]), (z[5] - z[0])/(t[5] - t[0])]
    if avec_Cd:
        p0.append(0.4)
    if avec_Cm:
        p0.append(0.0)

    def coefficients(p):
        Cd = 0.0
        Cm = 0.0
        if avec_Cd:
            Cd = p[4]
        if avec_Cm:
            Cm = p[4 + avec_Cd]
        return Cd, Cm

    def residus(p):
        Cd, Cm = coefficients(p)
        x_calc, z_calc = trajectoire(p[:4], Cd, Cm, t)
        return np.concatenate([x_calc - x, z_calc - z])

    solution = least_squares(residus, p0)
    p = solution.x
    Cd, Cm = coefficients(p)
    rms = np.sqrt(np.mean(solution.fun**2) * 2)    # écart moyen entre position calculée et mesurée (m)

    # incertitude sur les coefficients à partir du jacobien
    J = solution.jac
    ddl = max(len(solution.fun) - len(p), 1)
    covariance = np.linalg.pinv(J.T @ J) * (solution.fun @ solution.fun) / ddl
    erreurs = np.sqrt(np.diag(covariance))
    eCd = 0.0
    eCm = 0.0
    if avec_Cd:
        eCd = erreurs[4]
    if avec_Cm:
        eCm = erreurs[4 + avec_Cd]
    return {"p": p, "Cd": Cd, "Cm": Cm, "eCd": eCd, "eCm": eCm, "rms": rms}


debut = time.time()
ajustements = {}
for nom in coups:
    ajustements[nom] = {}
    for modele in MODELES:
        ajustements[nom][modele] = ajustement(nom, modele)
    print(nom, "fait", round(time.time() - debut), "s")

# sauvegarde pour les autres programmes
a_sauver = {}
for nom in ajustements:
    a_sauver[nom] = {}
    for modele in MODELES:
        r = ajustements[nom][modele]
        a_sauver[nom][modele] = {"p": r["p"].tolist(), "Cd": float(r["Cd"]), "Cm": float(r["Cm"]),
                                 "eCd": float(r["eCd"]), "eCm": float(r["eCm"]), "rms": float(r["rms"])}
fichier = open(os.path.join(RESULTATS, "ajustements.json"), "w")
json.dump(a_sauver, fichier, indent=1)
fichier.close()


# Tableau 1 du rapport
print()
print("coup   v0 (m/s)  theta0 (deg) | rms M0  rms M1  rms M3 (mm) |  Cd     Cm")
for nom in coups:
    x0, z0, vx0, vz0 = ajustements[nom]["M3"]["p"][:4]
    v0 = np.hypot(vx0, vz0)
    theta0 = np.degrees(np.arctan2(vz0, vx0))
    rms = [ajustements[nom][modele]["rms"]*1000 for modele in MODELES]
    print(f"{nom_rapport(nom):5}  {v0:6.2f}  {theta0:8.1f}      | {rms[0]:6.1f}  {rms[1]:6.1f}  {rms[2]:6.1f}      | "
          f"{ajustements[nom]['M3']['Cd']:.3f}  {ajustements[nom]['M3']['Cm']:+.3f}")

# Tableau 2 du rapport
moyennes = moyenne_par_type(ajustements, coups)
print()
for T in TYPES:
    print(f"{TYPES[T]:10} : Cd = {moyennes[T]['Cd']:.3f} ± {moyennes[T]['eCd']:.3f}   "
          f"Cm = {moyennes[T]['Cm']:+.3f} ± {moyennes[T]['eCm']:.3f}")
tous_Cd = np.array([ajustements[n]["M3"]["Cd"] for n in coups])
print(f"Tous les coups : Cd = {tous_Cd.mean():.3f} ± {tous_Cd.std(ddof=1)/np.sqrt(len(tous_Cd)):.3f}")

# ordres de grandeur au départ
print()
for T in TYPES:
    noms = [n for n in coups if type_coup(n) == T]
    v0 = np.mean([np.hypot(ajustements[n]["M3"]["p"][2], ajustements[n]["M3"]["p"][3]) for n in noms])
    FD_sur_P = moyennes[T]["Cd"] * k * v0**2 / g
    FM_sur_P = abs(moyennes[T]["Cm"]) * k * v0**2 / g
    print(f"{TYPES[T]:10} : v0 = {v0:.2f} m/s, F_D/P = {FD_sur_P:.2f}, F_M/P = {FM_sur_P:.2f}")


# Figure 1 : un coup de chaque type avec les 3 modèles
couleurs_modeles = {"M0": "#888888", "M1": "#0072B2", "M3": "#D55E00"}
styles_modeles = {"M0": (0, (4, 3)), "M1": "-", "M3": "-"}
epaisseurs = {"M0": 1.4, "M1": 1.5, "M3": 2.0}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
for ax, nom in zip(axes, ["SE01", "C01", "B01"]):
    t, x, z = coups[nom].T
    ax.plot(x[::2], z[::2], "o", ms=3.5, mfc="none", mec="k", mew=0.7, label="Mesures", zorder=5)
    t_fin = np.linspace(0, t[-1], 500)
    for modele in MODELES:
        r = ajustements[nom][modele]
        x_calc, z_calc = trajectoire(r["p"][:4], r["Cd"], r["Cm"], t_fin)
        ax.plot(x_calc, z_calc, color=couleurs_modeles[modele], ls=styles_modeles[modele], lw=epaisseurs[modele],
                label=f"{NOMS[modele]} ({r['rms']*1000:.0f} mm)")
    ax.set_title(f"{nom_rapport(nom)} ({TYPES[type_coup(nom)].lower()})")
    ax.set_xlabel("$x$ (m)")
    ax.legend(loc="lower center", fontsize=9)
    ax.grid(True, alpha=0.3)
z_max = max(coups[n][:, 2].max() for n in ["SE01", "C01", "B01"])
axes[0].set_ylabel("$z$ (m)")
axes[0].set_ylim(-0.02, z_max + 0.06)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_modeles_ajustes.png"), dpi=200, bbox_inches="tight")
plt.close()


# Figure 2 : coefficients de chaque coup (B04 en marqueur vide : mêmes données que B03)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
ax1, ax2 = axes
noms = list(coups) + ["B04"]
for i, nom in enumerate(noms):
    r = ajustements["B03" if nom == "B04" else nom]["M3"]
    couleur = COULEURS[type_coup(nom)]
    remplissage = "none" if nom == "B04" else couleur
    ax1.errorbar(i, r["Cd"], r["eCd"], fmt="o", color=couleur, mfc=remplissage, capsize=3)
    ax2.errorbar(i, abs(r["Cm"]), r["eCm"], fmt="o", color=couleur, mfc=remplissage, capsize=3)
for T in TYPES:
    positions = [i for i, n in enumerate(noms) if type_coup(n) == T and n != "B04"]
    ax1.hlines(moyennes[T]["Cd"], positions[0] - 0.3, positions[-1] + 0.3, color=COULEURS[T], alpha=0.6)
    ax2.hlines(abs(moyennes[T]["Cm"]), positions[0] - 0.3, positions[-1] + 0.3, color=COULEURS[T], alpha=0.6)
for ax, titre in [(ax1, "$C_D$"), (ax2, "$C_M$")]:
    ax.set_xticks(range(len(noms)))
    ax.set_xticklabels([nom_rapport(n) for n in noms], rotation=60)
    ax.set_ylabel(titre)
    ax.grid(True, alpha=0.3)
ax2.set_ylim(0, None)
ax1.legend([Line2D([], [], marker="o", ls="", color=COULEURS[T]) for T in TYPES], TYPES.values(), fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_coefficients.png"), dpi=200, bbox_inches="tight")
plt.close()
print("figures 1 et 2 faites")
