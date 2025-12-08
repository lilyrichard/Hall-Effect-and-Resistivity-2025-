import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
# -----------------------------
# P1. IMPORT DATA
# -----------------------------
path = "/Users/lilyrichard/Library/CloudStorage/OneDrive-KennesawStateUniversity/Advanced_Lab/Infill_Resistance/Data/50%/PAHT-CF/PAHT_CF_500V_10R.csv"

data = np.loadtxt(path, delimiter=",", skiprows=1)

V = data[:, 0]
I = data[:, 1]

# Remove negative currents
mask_pos = I > 0
V = V[mask_pos]
I = I[mask_pos]

# -----------------------------
# P2. ELECTRIC FIELD (d = 1 mm)
# -----------------------------
d = 0.001  # meters
E = V / d

# -----------------------------
# P3. I–V SCATTER PLOTS
# -----------------------------
plt.figure(figsize=(5,4))
plt.scatter(V, I, s=10)
plt.xlabel("Voltage (V)")
plt.ylabel("Current (A)")
plt.title("I–V Characteristics (PAHT–CF)")
plt.show()

# Helper: function to perform linear fits and plot
def linear_fit(x, y, xlabel, ylabel, title):
    slope, intercept, r, p, std = linregress(x, y)

    plt.figure(figsize=(5,4))
    plt.scatter(x, y, s=12, label="Data")
    plt.plot(x, intercept + slope*x, label=f"Fit: y = {slope:.3f}x + {intercept:.3f}")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.show()

    print(f"\n{title}")
    print(f"Slope = {slope}")
    print(f"Intercept = {intercept}")
    print(f"R² = {r*r}\n")

# -----------------------------
# P4. FIT EACH MECHANISM
# -----------------------------

# Voltage ranges:
# PF: 8–50 V
# Power Law: 10–50 V
# GDM: 130–500 V
# NDR: 130–500 V (nonlinear)

# ---- Poole–Frenkel (PF) ----
mask_pf = (V >= 8) & (V <= 50)
x_pf = np.sqrt(E[mask_pf])
y_pf = np.log(I[mask_pf] / E[mask_pf])
linear_fit(x_pf, y_pf, "sqrt(E)", "ln(I/E)", "Poole–Frenkel Fit (8–50 V)")

# ---- Power Law ----
mask_pw = (V >= 10) & (V <= 50)
x_pw = np.log(V[mask_pw])
y_pw = np.log(I[mask_pw])
linear_fit(x_pw, y_pw, "log(V)", "log(I)", "Power Law Fit (10–50 V)")

# ---- Gaussian Disorder Model (GDM) ----
mask_gdm = (V >= 130) & (V <= 500)
x_gdm = np.sqrt(E[mask_gdm])
y_gdm = np.log(I[mask_gdm] / (V[mask_gdm]**2))
linear_fit(x_gdm, y_gdm, "sqrt(E)", "ln(I/V²)", "GDM Fit (130–500 V)")

# ---- NDR Exponential Fit ----
# Fit I = I0 + A * exp(-V/V0)
# → Take ln(I - I0) vs V (nonlinear: we use direct curve_fit)
from scipy.optimize import curve_fit

def ndr_model(V, I0, A, V0):
    return I0 + A * np.exp(-V / V0)

V_ndr = V[mask_gdm]
I_ndr = I[mask_gdm]

popt, pcov = curve_fit(ndr_model, V_ndr, I_ndr, p0=[1e-12, 1e-9, 20])
I0_fit, A_fit, V0_fit = popt

print("NDR Fit (130–500 V):")
print("I0 =", I0_fit)
print("A  =", A_fit)
print("V0 =", V0_fit)

# Plot NDR fit
plt.figure(figsize=(5,4))
plt.scatter(V_ndr, I_ndr, s=12, label="Data")
plt.plot(V_ndr, ndr_model(V_ndr, *popt), label="NDR Fit", linewidth=2)
plt.xlabel("Voltage (V)")
plt.ylabel("Current (A)")
plt.title("NDR Exponential Fit (130–500 V)")
plt.legend()
plt.show()


