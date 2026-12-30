import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import stpsf

roman = stpsf.WFI()
roman_filter = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]

waves = np.arange(0.4, 2.5, 0.005) * u.micron

fig, ax = plt.subplots(figsize=(9, 4.5))
colors = plt.cm.rainbow(np.linspace(0, 1, len(roman_filter)))

for color, f in zip(colors, roman_filter):
    band = roman._get_synphot_bandpass(f)
    thru = band(waves).value
    clean = thru > 0
    ax.plot(waves[clean].value, thru[clean], color=color, label=f)
    ax.fill_between(waves[clean].value, thru[clean], alpha=0.25, color=color)

ax.set_xlabel(r"Wavelength ($\mu$m)")
ax.set_ylabel("Throughput")
ax.set_xlim(0.4, 2.5)
ax.set_ylim(0, 1.05)
ax.grid(True, linestyle=":", alpha=0.3)
ax.legend(ncol=4, fontsize=9)
plt.tight_layout()
plt.show()