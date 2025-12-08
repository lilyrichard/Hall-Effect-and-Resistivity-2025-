import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# ---------- LOAD DATA ----------
path = "/Users/lilyrichard/Library/CloudStorage/OneDrive-KennesawStateUniversity/Advanced_Lab/Infill_Resistance/Data/50%/PAHT-CF/PAHT_CF_50V_2R.csv"   # change if needed
data = np.loadtxt(path, delimiter=",", skiprows=1)
V = data[:,0].astype(float)
I = data[:,1].astype(float)

# remove non-positive currents (PF needs I>0)
mask_pos = I > 0
V = V[mask_pos]
I = I[mask_pos]

# ---------- ELECTRIC FIELD ----------
d = 0.001   # sample thickness in meters (1 mm). Change if different.
E = V / d   # E in V/m

# ---------- SELECT PF RANGE (8-50 V) ----------
mask_pf = (V >= 8) & (V <= 50)
V_pf = V[mask_pf]
I_pf = I[mask_pf]
E_pf = E[mask_pf]

# Guard: ensure there are data points
if len(V_pf) == 0:
    raise SystemExit("No PF-range points found (8-50 V). Check your V array or voltage ranges.")

# ---------- COMPUTE TRANSFORMS ----------
# x = sqrt(E), y = ln(I/E)
# ensure we don't divide by zero
valid = (E_pf > 0) & (I_pf > 0)
x = np.sqrt(E_pf[valid])
y = np.log(I_pf[valid] / E_pf[valid])

# Print diagnostics
print("PF diagnostics:")
print("  Points used:", len(x))
print("  sqrt(E) range: {:.3e} to {:.3e} (units: sqrt(V/m))".format(np.min(x), np.max(x)))
print("  ln(I/E) range: {:.3e} to {:.3e}".format(np.min(y), np.max(y)))
print("  Example first 5 x (sqrt(E)):", x[:5])
print("  Example first 5 y (ln(I/E)):", y[:5])

# ---------- DO LINEAR FIT ----------
slope, intercept, r_value, p_value, std_err = linregress(x, y)
print("\nLinear fit results (ln(I/E) vs sqrt(E)):")
print("  slope = {:.6g}".format(slope))
print("  intercept = {:.6g}".format(intercept))
print("  R^2 = {:.6g}".format(r_value**2))

# ---------- PLOT ----------
plt.figure(figsize=(6,4))
plt.scatter(x, y, s=20, label="data")
plt.plot(x, intercept + slope*x, 'r-', label=f"fit: y={slope:.3g}x+{intercept:.3g}")
plt.xlabel("sqrt(E) [sqrt(V/m)]")
plt.ylabel("ln(I/E)")
plt.title("Poole–Frenkel: ln(I/E) vs sqrt(E) (8–50 V)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------- PHYSICAL PARAMETERS (only if slope > 0) ----------
k_B = 1.380649e-23
T = 300.0        # K (change if measurement T is different)
q = 1.602176634e-19
eps0 = 8.8541878128e-12
if slope > 0:
    # slope = beta / (k_B * T)  --> beta = slope * k_B * T
    beta = slope * k_B * T
    # beta = sqrt(q^3 / (pi * eps0 * eps_r))  --> solve for eps_r:
    eps_r = q**3 / (np.pi * eps0 * beta**2)
    print("\nDerived PF physical parameters (assuming slope > 0):")
    print("  beta (eV·(m)^{1/2}? SI units) = {:.6e}".format(beta))
    print("  implied relative permittivity eps_r = {:.6g}".format(eps_r))
else:
    print("\nSlope is negative — cannot compute physical PF parameters. This suggests PF is not supported or units/data are wrong.")
