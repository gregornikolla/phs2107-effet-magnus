import numpy as np
from modele import *


# Validation du code RK4 (comme prévu dans la méthodo)
# 1) Cd = Cm = 0 : on doit retrouver la parabole exacte de la chute libre
# 2) pas de temps divisé par deux : le point d'impact ne doit pas changer
# Il faut avoir roulé ajustement_coefficients.py avant.

ajustements = lire_ajustements()

# 1) chute libre
x0, z0, v_x0, v_z0 = ajustements["B03"]["M3"]["p"][:4]
t_s, x_s, z_s = simulation([x0, z0, v_x0, v_z0], 0, 0, t_fin=0.8)
x_exact = x0 + v_x0*t_s
z_exact = z0 + v_z0*t_s - g*t_s**2/2
ecart = max(np.max(np.abs(x_s - x_exact)), np.max(np.abs(z_s - z_exact)))
print(f"Cd = Cm = 0 : écart maximal avec la parabole exacte = {ecart:.1e} m")

# 2) pas de temps
for nom in ["SE01", "C01", "B03"]:
    r = ajustements[nom]["M3"]
    impact_02 = point_impact(r["p"][:4], r["Cd"], r["Cm"], pas=2e-4)[0]
    impact_01 = point_impact(r["p"][:4], r["Cd"], r["Cm"], pas=1e-4)[0]
    impact_2 = point_impact(r["p"][:4], r["Cd"], r["Cm"], pas=2e-3)[0]
    print(f"{nom_rapport(nom)} : impact avec h = 0,2 ms : {impact_02:.6f} m, h = 0,1 ms : {impact_01:.6f} m "
          f"(différence {abs(impact_02 - impact_01)*1e6:.2f} micromètres), h = 2 ms : différence {abs(impact_2 - impact_01)*1000:.2f} mm")
