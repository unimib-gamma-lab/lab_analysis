import numpy as np
import matplotlib.pyplot as plt

# Asse energetico (keV)
E = np.linspace(0, 560, 2000)
sigma = 3.5  # larghezza gaussiana schematica (keV)

def gauss(x, mu, amp, sig=sigma):
    return amp * np.exp(-0.5 * ((x - mu) / sig) ** 2)

# Picchi consigliati sotto i 511 keV
peaks = [
    ("Am-241", 59.5, 1.0, "tab:blue"),
    ("Co-57", 122.1, 0.95, "tab:green"),
    ("Co-57", 136.5, 0.25, "tab:green"),
    ("Ra-226", 186.2, 0.55, "tab:purple"),
    ("Th-228", 238.6, 0.85, "tab:brown"),
    ("Ra-226", 242.0, 0.50, "tab:purple"),
    ("Ra-226", 295.2, 0.65, "tab:purple"),
    ("Ra-226", 351.9, 0.75, "tab:purple"),
    ("Na-22", 511.0, 1.15, "tab:red"),
]

# Continuo Compton schematico per il picco a 511 keV (bordo a ~340.7 keV)
E_edge = 511.0 / (1.0 + 511.0 / (2.0 * 511.0))
compton = np.where(E <= E_edge, 0.18 + 0.08 * (E / E_edge) ** 2, 0.02)

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.fill_between(E, compton, color="tab:red", alpha=0.15, label="Continuo Compton (511 keV)")
ax.axvline(E_edge, color="tab:red", linestyle=":", linewidth=1.3, label=f"Bordo Compton ({E_edge:.1f} keV)")
ax.axvline(511.0, color="crimson", linestyle="--", linewidth=1.3, label="Limite superiore / Overflow (>511 keV)")

plotted_sources = set()
for src, mu, amp, col in peaks:
    y = gauss(E, mu, amp)
    label = src if src not in plotted_sources else None
    plotted_sources.add(src)
    ax.plot(E, y, color=col, linewidth=1.8, label=label)
    ax.text(mu, amp + 0.04, f"{mu:.1f}", ha="center", va="bottom", fontsize=8.5, color=col)

ax.set_xlim(0, 560)
ax.set_ylim(0, 1.38)
ax.set_xlabel("Energia (keV)")
ax.set_ylabel("Conteggi (unità arbitrarie)")
ax.set_title("Schema Picchi di Calibrazione MCA (finestra utile fino a 511 keV)")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="upper left", ncol=2, fontsize=8.5)
plt.tight_layout()
plt.show()
