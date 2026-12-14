import numpy as np
import matplotlib.pyplot as plt
import time
import math


# constantes:


R = 0.02            # rayon de la balle
w = float(251)            # vitesse angulaire 
phi = np.deg2rad(20)       # direction horizontale vers +y
theta = np.deg2rad(30)
wx=w*np.cos(theta)*np.cos(phi)
wy=w*np.cos(theta)*np.sin(phi)
wz=w*np.sin(theta)
rho = float(1.2)        # masse volumique de l'air
pi = math.pi    # pi 
m =  float(0.003)          # masse de la balle
Cd = float(0.415)         # Coefficient de traînée 
Cm = float(-0.310)          # Coefficient magnus 
g = float(10)            # Constante gravitationelle 
#x,y,z : position 
# v_x, v_y, v_z : vitesse
# a_x, a_y, a_z: accélération


k = rho*pi*(R**2)*(1/(2*m))

# Équation en x :



def F(t,Y): 
    x, z, v_x, v_z = Y
    v = np.hypot(v_x, v_z)
    a_x = (-1)*k*Cd*v*v_x + Cm*R*w*k*v_z
    a_z = (-1)*g - k*Cd*v*v_z - Cm*R*w*k*v_x
    return np.array([v_x, v_z, a_x, a_z])

def F3(t,Y3): 
    x, y, z, v_x3, v_y3, v_z3 = Y3
    v = np.sqrt(v_x3**2 + v_y3**2 + v_z3**2)
    a_x =      - k*Cd*v*v_x3 + k*Cm*R*(wy*v_z3 - wz*v_y3)
    a_y =      - k*Cd*v*v_y3 + k*Cm*R*(wz*v_x3 - wx*v_z3)
    a_z = -g   - k*Cd*v*v_z3 + k*Cm*R*(wx*v_y3 - wy*v_x3)
    return np.array([v_x3, v_y3, v_z3, a_x, a_y, a_z])
def rk4_step(F, t, Y, h):
    k1 = F(t,Y)
    k2 = F(t + h/2, Y + h/2 * k1)
    k3 = F(t + h/2, Y + h/2 * k2)
    k4 = F(t + h,   Y + h * k3)
    return Y + h/6 * (k1 + 2*k2 + 2*k3 + k4)

# Boucle en temps
h = 1e-4
t = 0.0
t3 = 0.0
Y = np.array([0.003, 1.397, 6.167, 3.856])   # x0, z0, vx0, vz0
Y3 = np.array([0.003, 0.0, 1.397, 6.167, 0, 3.856]) # x0,y0, z0, vx0, vy0, vz0
t_s, x_s, z_s = [t], [Y[0]], [Y[1]]
t_s3, x_s3, y_s3, z_s3 = [t3], [Y3[0]], [Y3[1]], [Y3[2]]

while Y[1] > 0:                        # tant que la balle n'a pas touché le sol
    Y = rk4_step(F, t, Y, h)
    t += h
    t_s.append(t)
    x_s.append(Y[0])
    z_s.append(Y[1])
while Y3[2] > 0:    
    Y3 = rk4_step(F3, t3, Y3, h)
    t3 += h
    t_s3.append(t3)
    x_s3.append(Y3[0])
    y_s3.append(Y3[1])
    z_s3.append(Y3[2])



fig, axes = plt.subplots(2, 4, figsize=(16, 8))
ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8 = axes.flat
ax1.plot(t_s, z_s)
ax1.set_xlabel("t (s)")
ax1.set_ylabel("z (m)")
ax1.set_title("z en fonction du temps en 2D")
ax1.grid(True)

ax2.plot(t_s, x_s)
ax2.set_xlabel("t (s)")
ax2.set_ylabel("x (m)")
ax2.set_title("x en fonction du temps en 2D")
ax2.grid(True)

ax3.plot(x_s, z_s)
ax3.set_xlabel("x (m)")
ax3.set_ylabel("z (m)")
ax3.set_title("trajectoire en 2D")
ax3.grid(True)

ax4.plot(t_s3, z_s3)
ax4.set_xlabel("t (s)")
ax4.set_ylabel("z (m)")
ax4.set_title("z en fonction du temps en 3D")
ax4.grid(True)

ax5.plot(t_s3, y_s3)
ax5.set_xlabel("t (s)")
ax5.set_ylabel("z (m)")
ax5.set_title("y en fonction du temps en 3D")
ax5.grid(True)

ax6.plot(t_s3, x_s3)
ax6.set_xlabel("t (s)")
ax6.set_ylabel("x (m)")
ax6.set_title("x en fonction du temps en 3D")
ax6.grid(True)

ax7.plot(x_s3, z_s3)
ax7.set_xlabel("x (m)")
ax7.set_ylabel("z (m)")
ax7.set_title("trajectoire en 3D plan xz")
ax7.grid(True)


ax8.plot(x_s3, y_s3)
ax8.set_xlabel("x (m)")
ax8.set_ylabel("y (m)")
ax8.set_title("trajectoire en 3D plan xy")
ax8.grid(True)


plt.tight_layout()
plt.show()
