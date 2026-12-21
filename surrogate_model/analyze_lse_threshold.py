import matplotlib.pyplot as plt
import numpy as np

from config import LSE_DIFFERENCE, OUTPUT_DIR, S
from data import load_data



dfs = load_data()
lse_difference = []
mean_salinity = []

for df in dfs.values():
    lse_difference.append(df[LSE_DIFFERENCE].iloc[0])
    mean_salinity.append(df[S].mean())

curve = np.polyfit(lse_difference, mean_salinity, 2)
threshold = -curve[1] / (2 * curve[0])

print(f'Estimated turning point: {threshold:.5f}')

x_line = np.linspace(min(lse_difference), max(lse_difference), 200)
y_line = np.polyval(curve, x_line)

fig, ax = plt.subplots()
ax.scatter(lse_difference, mean_salinity, color = 'blue', label = 'Mean salinity')
ax.plot(x_line, y_line, label = 'Quadratic fit')
ax.axvline(
    threshold,
    linestyle = '--',
    color = 'gray',
    label = f'Turning point: {threshold:.5f}',
)
ax.set_xlabel('Upland LSE - transition-node LSE')
ax.set_ylabel('Mean salinity (g/L)')
ax.set_title('Mean salinity versus LSE difference')
ax.legend()

OUTPUT_DIR.mkdir(parents = True, exist_ok = True)
fig.savefig(OUTPUT_DIR / 'mean_salinity_vs_lse_difference.png', dpi = 300)
#plt.show()
