# Effet Magnus au tennis de table — PHS2107

Projet de mécanique supérieure (PHS2107, Polytechnique Montréal, automne 2026) :
prédiction de la trajectoire d'une balle de tennis de table soumise à l'effet Magnus.

Équipe : Anatole Bel, Henri Courchesne, Gregor Nikolla, Jasmin Trahan

## Contenu

```
code/
  Fichier3dMecasup.py        simulation RK4 en 2D et en 3D (premier modèle)
  modele.py                  constantes, équations du mouvement, RK4 (utilisé par les autres fichiers)
  extraction_donnees.py      Excel de Tracker -> donnees/donnees_coups.json
  ajustement_coefficients.py ajustement des 3 modèles, Cd et Cm de chaque coup (tableaux 1-2, figures 1-2)
  prediction_impact.py       prédiction du point d'impact (tableau 3, figures 3-4)
  trajectoires_3d.py         extension en 3D (figure 5)
  validation_rk4.py          validation du code (parabole, pas de temps)
donnees/
  Analyse_automatique_coups.xlsx   positions mesurées dans Tracker (t, x, z), un onglet par coup
  donnees_coups.json               mêmes données, lues par les programmes
resultats/
  ajustements.json           conditions initiales et coefficients ajustés
  figures/                   figures du rapport
```

## Utilisation

Python 3 avec numpy, scipy, matplotlib et openpyxl.

```
cd code
python extraction_donnees.py
python ajustement_coefficients.py     # environ 2-4 minutes
python prediction_impact.py
python trajectoires_3d.py
python validation_rk4.py
```

## Notes

- Repère : `x` dans le sens du coup (longueur de la table), `y` largeur, `z` vertical.
- Les coups brossés (B dans l'Excel) sont appelés liftés (L) dans le rapport.
- Seuls les coups dont toute la trajectoire est visible ont été suivis (4 par type).
  Dans l'Excel, les positions de B04 sont identiques à celles de B03 : B04 n'est pas compté dans les calculs.
- Vidéos (240 images/s, environ 1,1 Go) : non incluses dans le dépôt à cause de leur taille.
