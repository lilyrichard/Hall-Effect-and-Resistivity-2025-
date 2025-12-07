import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --- User input ---
csv_neg= "/Users/lricha95/Library/CloudStorage/OneDrive-KennesawStateUniversity/Advanced_Lab/10-8_Hall_Effect/Hall_Effect_neg_pdoped.csv"  
csv_pos="/Users/lricha95/Library/CloudStorage/OneDrive-KennesawStateUniversity/Advanced_Lab/10-8_Hall_Effect/Hall_Effect_pdoped.csv"
# --- Load data ---
pos = pd.read_csv(csv_pos)
neg = pd.read_csv(csv_neg)

print(pos.iat[0,4])
print(neg.iat[0, 4])

# --- Extract columns ---
x = pos.iloc[1:, 0].astype(float)
y_avg= (-pos.iloc[1:, 4].astype(float)+neg.iloc[2:, 4].astype(float))/2

# --- Linear fit (y = m*x + b) ---
slope, intercept = np.polyfit(x, y_avg, 1)
fit_line = slope * x + intercept

# --- Plot ---
plt.figure(figsize=(7,5))
plt.plot(x, y_avg, 'o', label='Data Average')
plt.plot(x, fit_line, 'r--', label=f'Best fit: y = {slope:.3e}x + {intercept:.3e}')
#plt.ylim(0, .175)
plt.xlabel("Field Current")
plt.ylabel(f"Average Voltage")
plt.title("Silicon Hall Effect")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# --- Print slope and intercept ---
print(f"Slope (m): {slope:.6e}")
print(f"Intercept (b): {intercept:.6e}")