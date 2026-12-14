# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 13:49:14 2026

@author: osi
"""



import numpy as np
import matplotlib.pyplot as plt

def mark_rmax(ax, rmax_mm, color="blue", angle_deg=45, fontsize=12):
    """Dashed circle of radius Rmax (mm) with a labelled radius arrow."""
    label_box = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85)

    x_half = max(abs(v) for v in ax.get_xlim())
    y_half = max(abs(v) for v in ax.get_ylim())

    if rmax_mm < max(x_half, y_half) * np.sqrt(2):   # some part of the circle is visible
        ax.add_patch(plt.Circle((0, 0), rmax_mm, fill=False, color=color,
                                linestyle="--", linewidth=1.2))
        a = np.deg2rad(angle_deg)
        tip = (rmax_mm * np.cos(a), rmax_mm * np.sin(a))
        ax.annotate("", xy=tip, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=color, linewidth=1.2))
        ax.text(tip[0] / 2, tip[1] / 2, f" Rmax = {rmax_mm:.2f} mm",
                color=color, fontsize=fontsize, rotation=angle_deg,
                rotation_mode="anchor", va="bottom", bbox=label_box)
    else:
        ax.text(0.02, 0.98, f"Rmax = {rmax_mm:.1f} mm (outside grid)",
                transform=ax.transAxes, color=color, va="top",
                fontsize=fontsize, bbox=label_box)

pp = 10e-6
W, H = 1024, 1024

wavelength = 532e-9

x = (np.arange(0, W) - W//2) * pp
y = (np.arange(0, H) - H//2) * pp

r = np.sqrt(x[-1]**2 + y[-1]**2)
X, Y = np.meshgrid(x, y)

# r max are how far the lens rings should be to still be correctly sampled
rmax = lambda lam, z, pp: (lam * z)/(2 * pp)
in_mm = lambda x: np.asarray(x) * 1e3

def fresnel_lens(x, y, z, x_factor=1, y_factor=1):
    jlamz = 1j * wavelength * z
    jkz = 1j *  2*np.pi * 1/wavelength * z
    jpilamz = 1j * np.pi * 1/(wavelength * z)
    
    return np.exp(jkz)/jlamz * np.exp(jpilamz * ((x/x_factor)**2 + (y/y_factor)**2))

Lens1 = fresnel_lens(X, Y, 1) # 1 meter
Lens2 = fresnel_lens(X, Y, 0.1) # 10 cm

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 10), layout="compressed")


ext = in_mm([x[0], x[-1], y[-1], y[0]])

ax1.imshow(np.real(Lens1), cmap="gray", extent=ext)
ax1.set_title(f"z = 1m, R (sensor) = {in_mm(r): .2f} mm Rmax = {in_mm(rmax(wavelength, 1, pp)): .2f} mm")

ax2.imshow(np.real(Lens2), cmap="gray", extent=ext)
ax2.set_title(f"z = 0.1m, R (sensor) = {in_mm(r): .2f} mm Rmax = {in_mm(rmax(wavelength, 0.1, pp)): .2f} mm")

mark_rmax(ax1, in_mm(rmax(wavelength, 1, pp)))
mark_rmax(ax2, in_mm(rmax(wavelength, 0.1, pp)))

fig.supxlabel("x (mm)")
fig.supylabel("y (mm)")
fig.suptitle("Real part of the Fresnel kernel (Fresnel lens), λ = 532 nm, pp = 10 µm")
fig.tight_layout()
plt.show()










