import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
from modele import *

plt.rcParams["font.size"] = 11


# Prédiction du point d'impact sur la table (validation du modèle)
# Pour chaque coup :
#   - conditions initiales : 20 premières images seulement (parabole sur x(t) et z(t))
#   - coefficients : moyenne des AUTRES coups du même type (le coup testé n'est pas utilisé)
#   - point d'impact prédit (z = 0) comparé au point d'impact mesuré dans la vidéo
# Il faut avoir roulé ajustement_coefficients.py avant.

coups = lire_coups()
ajustements = lire_ajustements()
moyennes = moyenne_par_type(ajustements, coups)

N_images = 20      # 20 images = 0,083 s à 240 images par seconde
MODELES = ["M0", "M1", "M3"]
NOMS = {"M0": "Chute libre", "M1": "Poids + traînée", "M3": "Poids + traînée + Magnus"}


def conditions_initiales(nom):
    t, x, z = coups[nom][:N_images].T
    px = np.polyfit(t, x, 2)
    pz = np.polyfit(t, z, 2)
    x0 = np.polyval(px, 0)
    z0 = np.polyval(pz, 0)
    v_x0 = px[1]
    v_z0 = pz[1]
    return np.array([x0, z0, v_x0, v_z0])


def impact_mesure(nom):
    # la dernière image est juste avant le rebond : on prolonge les 12 dernières positions jusqu'à z = 0
    t, x, z = coups[nom][-12:].T
    pz = np.polyfit(t, z, 2)
    px = np.polyfit(t, x, 2)
    racines = np.roots(pz)
    racines = racines[np.isreal(racines)].real
    t_impact = racines[np.argmin(abs(racines - t[-1]))]
    return np.polyval(px, t_impact)


predictions = {}
for nom in coups:
    autres = [n for n in coups if type_coup(n) == type_coup(nom) and n != nom]
    Y0 = conditions_initiales(nom)
    predictions[nom] = {"Y0": Y0, "x_reel": impact_mesure(nom)}
    for modele in MODELES:
        Cd = np.mean([ajustements[n][modele]["Cd"] for n in autres])
        Cm = np.mean([ajustements[n][modele]["Cm"] for n in autres])
        x_impact, t_impact = point_impact(Y0, Cd, Cm)
        predictions[nom][modele] = (x_impact, Cd, Cm)
    # test : un seul Cd pour tous les coups (moyenne des 10 autres coups), Cm du type
    Cd_commun = np.mean([ajustements[n]["M3"]["Cd"] for n in coups if n != nom])
    Cm_type = np.mean([ajustements[n]["M3"]["Cm"] for n in autres])
    predictions[nom]["Cd commun"] = (point_impact(Y0, Cd_commun, Cm_type)[0], Cd_commun, Cm_type)

print("coup   impact mesuré (m) | prédit (écart en cm) :", ", ".join(MODELES), ", Cd commun")
erreurs = {}
for modele in MODELES + ["Cd commun"]:
    erreurs[modele] = []
for nom in coups:
    ligne = f"{nom_rapport(nom):5}  {predictions[nom]['x_reel']:.3f}  |"
    for modele in MODELES + ["Cd commun"]:
        ecart = predictions[nom][modele][0] - predictions[nom]["x_reel"]
        erreurs[modele].append(ecart)
        ligne += f"  {predictions[nom][modele][0]:.3f} ({ecart*100:+.1f})"
    print(ligne)

# Tableau 3 du rapport : erreur absolue moyenne (cm)
print()
for T in TYPES:
    indices = [i for i, n in enumerate(coups) if type_coup(n) == T]
    texte = ", ".join(f"{modele} {np.mean(np.abs(np.array(erreurs[modele])[indices]))*100:.1f}" for modele in erreurs)
    print(f"{TYPES[T]:10} : {texte}")
print("Tous       : " + ", ".join(f"{modele} {np.mean(np.abs(erreurs[modele]))*100:.1f}" for modele in erreurs))
print(f"Portée moyenne mesurée : {np.mean([predictions[n]['x_reel'] for n in coups]):.2f} m")


couleurs_modeles = {"M0": "#888888", "M1": "#0072B2", "M3": "#D55E00"}
styles_modeles = {"M0": (0, (4, 3)), "M1": "-", "M3": "-"}
epaisseurs = {"M0": 1.4, "M1": 1.5, "M3": 2.0}

# Figure 3 : un coup test de chaque type
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
for ax, nom in zip(axes, ["SE02", "C02", "B02"]):
    t, x, z = coups[nom].T
    ax.plot(x[::2], z[::2], "o", ms=3.5, mfc="none", mec="k", mew=0.7, label="Mesures")
    ax.plot(x[:N_images], z[:N_images], "o", ms=3.5, color="k", label=f"{N_images} premières images")
    for modele in MODELES:
        x_impact, Cd, Cm = predictions[nom][modele]
        t_s, x_s, z_s = simulation(predictions[nom]["Y0"], Cd, Cm, jusqua_la_table=True)
        ecart = 100*(x_impact - predictions[nom]["x_reel"])
        ax.plot(x_s, z_s, color=couleurs_modeles[modele], ls=styles_modeles[modele], lw=epaisseurs[modele],
                label=f"{NOMS[modele]} ({ecart:+.0f} cm)")
    ax.set_title(f"{nom_rapport(nom)} ({TYPES[type_coup(nom)].lower()}), coup test")
    ax.set_xlabel("$x$ (m)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("$z$ (m)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_prediction_coup_test.png"), dpi=200, bbox_inches="tight")
plt.close()


# Figure 4 : (a) impact prédit vs mesuré, (b) même lancer avec les 3 types d'effet
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.45]})
ax1, ax2 = axes
marqueurs = {"M0": "x", "M1": "s", "M3": "o"}
for modele in MODELES:
    for nom in coups:
        couleur = COULEURS[type_coup(nom)]
        remplissage = couleur if modele == "M3" else "none"
        ax1.plot(predictions[nom]["x_reel"], predictions[nom][modele][0], marqueurs[modele],
                 color=couleur, ms=6.5, mfc=remplissage)
ax1.plot([1.8, 3.7], [1.8, 3.7], "k-", lw=0.8)
ax1.set_xlim(1.8, 3.7)
ax1.set_ylim(1.8, 3.7)
ax1.set_xlabel("Point d'impact mesuré (m)")
ax1.set_ylabel("Point d'impact prédit (m)")
ax1.set_title("(a) Prédiction du point d'impact")
ax1.legend([Line2D([], [], marker=marqueurs[mo], ls="", color="k", mfc="k" if mo == "M3" else "none") for mo in MODELES],
           [NOMS[mo] for mo in MODELES], fontsize=9, loc="upper left")
ax1.grid(True, alpha=0.3)

# même lancer : conditions initiales moyennes des 11 coups
Y0_moyen = np.mean([ajustements[n]["M3"]["p"][:4] for n in coups], axis=0)
t_s, x_s, z_s = simulation(Y0_moyen, 0, 0, jusqua_la_table=True)
ax2.plot(x_s, z_s, color="#888888", ls=(0, (4, 3)), label="Chute libre")
for T in TYPES:
    t_s, x_s, z_s = simulation(Y0_moyen, moyennes[T]["Cd"], moyennes[T]["Cm"], jusqua_la_table=True)
    ax2.plot(x_s, z_s, color=COULEURS[T], lw=1.8, label=TYPES[T])
    print(f"Même lancer, {TYPES[T]} : impact à x = {x_s[-1]:.2f} m")
v0 = np.hypot(Y0_moyen[2], Y0_moyen[3])
theta0 = np.degrees(np.arctan2(Y0_moyen[3], Y0_moyen[2]))
ax2.set_ylim(bottom=0)
ax2.set_xlabel("$x$ (m)")
ax2.set_ylabel("$z$ (m)")
ax2.set_title(f"(b) Même lancer ($v_0$ = {v0:.1f} m/s, {theta0:.0f}°)")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_validation_impact.png"), dpi=200, bbox_inches="tight")
plt.close()
print("figures 3 et 4 faites")
