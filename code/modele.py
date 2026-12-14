import numpy as np
import math
import json
import os


# constantes:


R = 0.02            # rayon de la balle
m = 0.0027          # masse de la balle
rho = 1.2           # masse volumique de l'air
pi = math.pi        # pi
g = 9.81            # Constante gravitationelle
h = 2e-4            # pas de temps du RK4 (0,2 ms)
#x,z : position (x horizontal dans le sens du coup, z vertical)
# v_x, v_z : vitesse
# a_x, a_z: accélération

k = rho*pi*(R**2)*(1/(2*m))

# w n'est pas mesuré dans les vidéos, donc on utilise la force de Magnus de la méthodo :
# F_M = 1/2 Cm rho A v^2, perpendiculaire à v. Cm > 0 : force vers le bas (lifté),
# Cm < 0 : force vers le haut (coupé). C'est le même terme que dans Fichier3dMecasup.py
# avec R*w remplacé par v.

TYPES = {"SE": "Sans effet", "C": "Coupé", "B": "Lifté"}
COULEURS = {"SE": "tab:gray", "C": "tab:blue", "B": "tab:red"}

DOSSIER = os.path.dirname(os.path.abspath(__file__))
DONNEES = os.path.join(DOSSIER, "..", "donnees")
RESULTATS = os.path.join(DOSSIER, "..", "resultats")
FIGURES = os.path.join(RESULTATS, "figures")


def type_coup(nom):
    if nom.startswith("SE"):
        return "SE"
    return nom[0]


def nom_rapport(nom):
    # les coups liftés s'appellent B (brossé) dans l'Excel et L dans le rapport
    return nom.replace("B", "L")


def lire_coups():
    # positions mesurées dans Tracker (t, x, z), exportées de l'Excel par extraction_donnees.py
    fichier = open(os.path.join(DONNEES, "donnees_coups.json"))
    brut = json.load(fichier)
    fichier.close()
    coups = {}
    for nom in brut:
        coups[nom] = np.array(brut[nom])
    # B04 : dans l'Excel ses positions sont exactement les mêmes que B03,
    # donc on ne le compte pas une deuxième fois
    if np.array_equal(coups["B03"], coups["B04"]):
        del coups["B04"]
    for nom in coups:
        coups[nom][:, 0] = coups[nom][:, 0] - coups[nom][0, 0]   # t = 0 à la première image
    return coups


# Équations du mouvement en 2D :

def F(t, Y, Cd, Cm):
    x, z, v_x, v_z = Y
    v = np.hypot(v_x, v_z)
    a_x = (-1)*k*Cd*v*v_x + k*Cm*v*v_z
    a_z = (-1)*g - k*Cd*v*v_z - k*Cm*v*v_x
    return np.array([v_x, v_z, a_x, a_z])


def rk4_step(F, t, Y, h, Cd, Cm):
    k1 = F(t, Y, Cd, Cm)
    k2 = F(t + h/2, Y + h/2 * k1, Cd, Cm)
    k3 = F(t + h/2, Y + h/2 * k2, Cd, Cm)
    k4 = F(t + h,   Y + h * k3, Cd, Cm)
    return Y + h/6 * (k1 + 2*k2 + 2*k3 + k4)


def simulation(Y0, Cd, Cm, t_fin=3.0, jusqua_la_table=False, pas=h):
    # Boucle en temps (même méthode que Fichier3dMecasup.py)
    Y = np.array(Y0, dtype=float)
    t = 0.0
    t_s, x_s, z_s = [t], [Y[0]], [Y[1]]
    while t < 3.0:
        Y = rk4_step(F, t, Y, pas, Cd, Cm)
        t += pas
        t_s.append(t)
        x_s.append(Y[0])
        z_s.append(Y[1])
        if jusqua_la_table and Y[1] < 0:      # la balle a touché la table
            break
        if (not jusqua_la_table) and t > t_fin:
            break
    return np.array(t_s), np.array(x_s), np.array(z_s)


def trajectoire(Y0, Cd, Cm, t):
    # position calculée aux mêmes temps que les images de la vidéo
    t_s, x_s, z_s = simulation(Y0, Cd, Cm, t_fin=t[-1] + 1e-3)
    return np.interp(t, t_s, x_s), np.interp(t, t_s, z_s)


def point_impact(Y0, Cd, Cm, pas=h):
    # x où la balle touche la table (z = 0), interpolé entre les deux derniers pas
    t_s, x_s, z_s = simulation(Y0, Cd, Cm, jusqua_la_table=True, pas=pas)
    f = z_s[-2] / (z_s[-2] - z_s[-1])
    x_impact = x_s[-2] + f*(x_s[-1] - x_s[-2])
    t_impact = t_s[-2] + f*(t_s[-1] - t_s[-2])
    return x_impact, t_impact


def lire_ajustements():
    # résultats de ajustement_coefficients.py
    fichier = open(os.path.join(RESULTATS, "ajustements.json"))
    brut = json.load(fichier)
    fichier.close()
    for nom in brut:
        for modele in brut[nom]:
            brut[nom][modele]["p"] = np.array(brut[nom][modele]["p"])
    return brut


def moyenne_par_type(ajustements, coups):
    # moyenne ± écart type / racine(n) des coefficients du modèle complet
    moyennes = {}
    for T in TYPES:
        noms = [n for n in coups if type_coup(n) == T]
        Cd = np.array([ajustements[n]["M3"]["Cd"] for n in noms])
        Cm = np.array([ajustements[n]["M3"]["Cm"] for n in noms])
        moyennes[T] = {"Cd": Cd.mean(), "eCd": Cd.std(ddof=1)/np.sqrt(len(noms)),
                       "Cm": Cm.mean(), "eCm": Cm.std(ddof=1)/np.sqrt(len(noms))}
    return moyennes
