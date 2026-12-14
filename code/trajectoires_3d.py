import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
from modele import *

plt.rcParams["font.size"] = 11


# Extension en 3D avec les coefficients mesurés en 2D (moyennes par type)
# Équations 3D de la méthodo : F_M = 1/2 Cm rho A v^2 (w x v)/|w x v|, avec Cm > 0
# L'axe de rotation est incliné d'un angle beta vers la verticale (effet sur le côté) :
#   w/|w| = (0, s*cos(beta), sin(beta)),  s = +1 lifté, s = -1 coupé
# Il faut avoir roulé ajustement_coefficients.py avant.

coups = lire_coups()
ajustements = lire_ajustements()
moyennes = moyenne_par_type(ajustements, coups)


def F3(t, Y3, Cd, Cm, w):
    x, y, z, v_x3, v_y3, v_z3 = Y3
    vitesse = np.array([v_x3, v_y3, v_z3])
    v = np.sqrt(v_x3**2 + v_y3**2 + v_z3**2)
    w_x_v = np.cross(w, vitesse)
    norme = np.linalg.norm(w_x_v)
    a_magnus = np.zeros(3)
    if norme > 0:
        a_magnus = k*Cm*v**2*w_x_v/norme
    a_x =      - k*Cd*v*v_x3 + a_magnus[0]
    a_y =      - k*Cd*v*v_y3 + a_magnus[1]
    a_z = -g   - k*Cd*v*v_z3 + a_magnus[2]
    return np.array([v_x3, v_y3, v_z3, a_x, a_y, a_z])


def rk4_step3(F3, t, Y3, h, Cd, Cm, w):
    k1 = F3(t, Y3, Cd, Cm, w)
    k2 = F3(t + h/2, Y3 + h/2 * k1, Cd, Cm, w)
    k3 = F3(t + h/2, Y3 + h/2 * k2, Cd, Cm, w)
    k4 = F3(t + h,   Y3 + h * k3, Cd, Cm, w)
    return Y3 + h/6 * (k1 + 2*k2 + 2*k3 + k4)


def simulation_3d(Y3, Cd, Cm, w):
    Y3 = np.array(Y3, dtype=float)
    t3 = 0.0
    positions = [Y3.copy()]
    while Y3[2] > 0 and len(positions) < 20000:     # tant que la balle n'a pas touché la table
        Y3 = rk4_step3(F3, t3, Y3, h, Cd, Cm, w)
        t3 += h
        positions.append(Y3.copy())
    positions = np.array(positions)
    # point d'impact interpolé entre les deux derniers pas
    f = positions[-2, 2] / (positions[-2, 2] - positions[-1, 2])
    impact = positions[-2] + f*(positions[-1] - positions[-2])
    return positions, impact


# vérification : avec beta = 0, on doit retrouver la trajectoire 2D
r = ajustements["B01"]["M3"]
x0, z0, v_x0, v_z0 = r["p"][:4]
positions, impact = simulation_3d([x0, 0, z0, v_x0, 0, v_z0], r["Cd"], abs(r["Cm"]), np.array([0, 1, 0]))
print(f"Vérification B01 : impact en 3D {impact[0]:.5f} m, en 2D {point_impact(r['p'][:4], r['Cd'], r['Cm'])[0]:.5f} m")

betas = [0, 15, 30, 45]
trajectoires = {}
for T, s in [("B", 1), ("C", -1)]:
    noms = [n for n in coups if type_coup(n) == T]
    x0, z0, v_x0, v_z0 = np.mean([ajustements[n]["M3"]["p"][:4] for n in noms], axis=0)
    Cd = moyennes[T]["Cd"]
    Cm = abs(moyennes[T]["Cm"])
    print(f"{TYPES[T]} (v0 = {np.hypot(v_x0, v_z0):.2f} m/s, Cd = {Cd:.2f}, Cm = {Cm:.2f})")
    for beta in betas:
        b = np.radians(beta)
        w = np.array([0, s*np.cos(b), np.sin(b)])
        positions, impact = simulation_3d([x0, 0, z0, v_x0, 0, v_z0], Cd, Cm, w)
        trajectoires[(T, beta)] = positions
        print(f"   beta = {beta:2} deg : impact x = {impact[0]:.2f} m, y = {impact[1]*100:+.1f} cm")


# Figure 5 : (a) vue en perspective au-dessus de la table, (b) vue de dessus
couleurs = {}
for i, beta in enumerate(betas):
    couleurs[beta] = plt.cm.viridis(i/len(betas))

fig = plt.figure(figsize=(14, 5))
ax1 = fig.add_subplot(1, 2, 1, projection="3d")
# table : 2,74 m x 1,525 m, balle frappée au bout de la table (x = 0) et au centre (y = 0)
ax1.plot([0, 2.74, 2.74, 0, 0], [-0.7625, -0.7625, 0.7625, 0.7625, -0.7625], [0, 0, 0, 0, 0], color="0.4", lw=1)
ax1.plot([1.37, 1.37], [-0.7625, 0.7625], [0, 0], color="0.6", lw=0.8)    # filet
for beta in betas:
    p = trajectoires[("B", beta)]
    ax1.plot(p[:, 0], p[:, 1], p[:, 2], color=couleurs[beta], lw=2)
    ax1.plot([p[-1, 0]], [p[-1, 1]], [0], "o", color=couleurs[beta], ms=5)
ax1.set_xlim(0, 2.9)
ax1.set_ylim(-0.8, 0.8)
ax1.set_zlim(0, 0.9)
ax1.set_yticks([-0.6, 0, 0.6])
ax1.set_zticks([0, 0.4, 0.8])
ax1.set_box_aspect((2.9, 1.6, 0.9))
ax1.view_init(elev=22, azim=-62)
ax1.set_xlabel("$x$ (m)")
ax1.set_ylabel("$y$ (m)")
ax1.set_zlabel("$z$ (m)")
ax1.set_title("(a) Coup lifté, vue en perspective")

ax2 = fig.add_subplot(1, 2, 2)
for T, style in [("B", "-"), ("C", "--")]:
    for beta in betas:
        p = trajectoires[(T, beta)]
        ax2.plot(p[:, 0], p[:, 1]*100, ls=style, color=couleurs[beta], lw=1.8)
ax2.set_xlabel("$x$ (m)")
ax2.set_ylabel("$y$ (cm)")
ax2.set_title("(b) Vue de dessus")
ax2.grid(True, alpha=0.3)
lignes = [Line2D([], [], color=couleurs[beta], lw=2) for beta in betas]
lignes += [Line2D([], [], color="k"), Line2D([], [], color="k", ls="--")]
textes = [rf"$\beta$ = {beta}°" for beta in betas] + ["Lifté", "Coupé"]
ax2.legend(lignes, textes, fontsize=9, ncol=2, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_3d.png"), dpi=200, bbox_inches="tight")
plt.close()
print("figure 5 faite")
