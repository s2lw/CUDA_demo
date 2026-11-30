import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv")
df["Speedup"] = df["Time_ms"].iloc[0] / df["Time_ms"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Wykres 1: Przepustowość (GB/s)
bars1 = ax1.bar(df["Version"], df["Bandwidth_GBs"], color="#2b5c8f")
ax1.set_title("Efektywna przepustowość pamięci (GB/s)")
ax1.set_ylabel("GB/s")
ax1.set_ylim(0, df["Bandwidth_GBs"].max() * 1.22)
ax1.tick_params(axis='x', rotation=25)
ax1.grid(axis="y", linestyle="--", alpha=0.6)
for bar, pct in zip(bars1, df["Peak_Pct"]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
             f"{bar.get_height():.1f}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)

# Wykres 2: Przyspieszenie względem V0
bars2 = ax2.bar(df["Version"], df["Speedup"], color="#2e8b57")
ax2.set_title("Przyspieszenie (Speedup) względem V0_Naive")
ax2.set_ylabel("Mnożnik (x)")
ax2.set_ylim(0, df["Speedup"].max() * 1.15)
ax2.tick_params(axis='x', rotation=25)
ax2.grid(axis="y", linestyle="--", alpha=0.6)
for bar in bars2:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f"{bar.get_height():.2f}x", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.show()
