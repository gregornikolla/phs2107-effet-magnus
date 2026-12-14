import openpyxl
import json
import os
from modele import DONNEES


# Lit les positions mesurées dans Tracker (fichier Excel de Jasmin)
# et les met dans donnees_coups.json pour les autres programmes.
# Un onglet par coup : SE01-SE15 (sans effet), C01-C15 (coupé), B01-B15 (brossé / lifté)
# Colonnes A, B, C : t (s), x (m), z (m)
# Seuls les coups où toute la trajectoire est visible ont des données.

classeur = openpyxl.load_workbook(os.path.join(DONNEES, "Analyse_automatique_coups.xlsx"), data_only=True)

coups = {}
for type_ in ["SE", "C", "B"]:
    for i in range(1, 16):
        nom = type_ + str(i).zfill(2)
        if nom not in classeur.sheetnames:
            continue
        feuille = classeur[nom]
        lignes = []
        for ligne in feuille.iter_rows(min_row=1, max_col=3, values_only=True):
            t, x, z = ligne
            # on garde seulement les lignes avec 3 nombres (pas les titres ni les cases vides)
            if all(isinstance(valeur, (int, float)) for valeur in (t, x, z)):
                lignes.append([t, x, z])
        if len(lignes) > 0:
            coups[nom] = lignes
            print(nom, ":", len(lignes), "positions")

fichier = open(os.path.join(DONNEES, "donnees_coups.json"), "w")
json.dump(coups, fichier)
fichier.close()
print("donnees_coups.json écrit,", len(coups), "coups")
