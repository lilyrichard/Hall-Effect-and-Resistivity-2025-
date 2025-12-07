import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --- User input ---
csv_neg1= "/Users/lilyrichard/Library/CloudStorage/OneDrive-KennesawStateUniversity/Advanced_Lab/10-15_Hall_Effect/Hall_Effect_1mA_copper_1.csv"
csv_neg2= "/Users/lilyrichard/Library/CloudStorage/OneDrive-KennesawStateUniversity/Advanced_Lab/10-15_Hall_Effect/H_E_1mA_copper_2.csv"
csv_pos="/Users/lilyrichard/Library/CloudStorage/OneDrive-KennesawStateUniversity/Advanced_Lab/10-15_Hall_Effect/H_E_1mA_copper_3.csv"
# --- Load data ---
pos = pd.read_csv(csv_pos, skiprows=1)
#neg1 = pd.read_csv(csv_neg1,skiprows=1)
neg2= pd.read_csv(csv_neg2, skiprows=1)


# --- Extract columns ---
x = (pos.iloc[:, 0].astype(float) * 1.1e-3)  # Convert to Tesla
#neg_tot= (neg1.iloc[:, 4].astype(float)+ neg2.iloc[:, 4].astype(float))/2
y = (pos.iloc[:, 4].astype(float)-neg2.iloc[:, 4].astype(float))/2
#y = pos.iloc[:, 4].astype(float) #for plotting just pos
#y= neg2.iloc[:, 4].astype(float)


# --- Linear fit (y = m*x + b) ---
slope, intercept = np.polyfit(x, y, 1)
fit_line = slope * x + intercept

# --- Plot ---
plt.figure(figsize=(7,5))
plt.plot(x, y, 'o', label='Data Average')
plt.plot(x, fit_line, 'r--', label=f'Best fit: y = {slope:.3e}x + {intercept:.3e}')
#plt.ylim(0, .175)
plt.xlabel("Field")
plt.ylabel(f"Average Voltage")
plt.title("Copper Hall Effect")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# --- Print slope and intercept ---
print(f"Slope (m): {slope:.6e}")
print(f"Intercept (b): {intercept:.6e}")