import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# -----------------------------
# Load *NEW* data file
# -----------------------------
path = "/Users/lilyrichard/Library/CloudStorage/OneDrive-KennesawStateUniversity/Advanced_Lab/Infill_Resistance/Data/50%/PAHT-CF/PAHT_CF_50V_2R.csv"
data = np.loadtxt(path, delimiter=",", skiprows=1)

V = data[:, 0]
I = data[:, 1]

# Remove negative currents
mask_pos = I > 0
V = V[mask_pos]
I = I[mask_pos]

# -----------------------------
# Electric Field (d = 1 mm)
# -----------------------------
d = 0.001  # meters
E = V / d

# -----------------------------
# Helper: linear fit & plot
# -----------------------------
def linear_fit(x, y, xlabel, ylabel, title):
    slope, intercept, r, p, std = linregress(x, y)

    plt.figure(figsize=(5,4))
    plt.scatter(x, y, s=12, label="Data")
    plt.plot(x, intercept + slope*x, 
             label=f"Slope={slope:.3f}, Intercept={intercept:.3f}")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"\n--- {title} ---")
    print(f"Slope = {slope}")
    print(f"Intercept = {intercept}")
    print(f"R² = {r*r}\n")


# ===================================================
# POOLE–FRENKEL (PF) FIT
# Voltage range: 8–50 V
# Fit: ln(I/E) vs sqrt(E)
# ===================================================

mask_pf = (V >= 8) & (V <= 50)

x_pf = np.log(I[mask_pf] / E[mask_pf])
y_pf = np.sqrt(E[mask_pf])

linear_fit(x_pf, y_pf, "ln(I/E)", "√E", 
           "Poole–Frenkel Fit (8–50 V)")


# ===================================================
# POWER LAW FIT
# Voltage range: 10–50 V
# Fit: log(I) vs log(V)
# ===================================================

mask_pw = (V >= 10) & (V <= 50)

x_pw = np.log(V[mask_pw])
y_pw = np.log(I[mask_pw])

linear_fit(x_pw, y_pw, "log(V)", "log(I)", 
           "Power Law Fit (10–50 V)")


