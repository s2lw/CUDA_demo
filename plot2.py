occ_df = pd.read_csv("occupancy.csv")

fig, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.plot(occ_df["BlockSize"], occ_df["Bandwidth_GBs"], marker="o", color="#2b5c8f", linewidth=2, label="Przepustowość (GB/s)")
ax1.set_xlabel("Rozmiar bloku (blockDim.x)")
ax1.set_ylabel("Przepustowość (GB/s)", color="#2b5c8f")
ax1.set_xticks(occ_df["BlockSize"])
ax1.grid(True, linestyle="--", alpha=0.5)

ax2 = ax1.twinx()
ax2.plot(occ_df["BlockSize"], occ_df["Occupancy_Pct"], marker="s", linestyle="--", color="#c0392b", label="Teoretyczne Occupancy (%)")
ax2.set_ylabel("Occupancy (%)", color="#c0392b")
ax2.set_ylim(0, 110)

plt.title("Wpływ rozmiaru bloku na Occupancy i przepustowość (V4)")
fig.legend(loc="lower right", bbox_to_anchor=(0.88, 0.15))
plt.tight_layout()
plt.show()
