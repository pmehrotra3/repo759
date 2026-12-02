import matplotlib
matplotlib.use("Agg")  # write to a file, no window
import matplotlib.pyplot as plt

# task2.out lines look like: threads_per_block N time_ms
times = {}
with open("task2.out") as f:
    for line in f:
        parts = line.split()
        if len(parts) != 3:
            continue
        tpb, N, ms = parts
        times.setdefault(int(tpb), ([], []))
        times[int(tpb)][0].append(int(N))
        times[int(tpb)][1].append(float(ms))

fig, ax = plt.subplots(figsize=(7, 5))
for tpb in sorted(times, reverse=True):
    N, ms = times[tpb]
    ax.plot(N, ms, "o-", label=f"{tpb} threads/block")

ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("N")
ax.set_ylabel("Time (ms)")
ax.set_title("reduce time vs. N")
ax.legend()
ax.grid(True, which="major", alpha=0.4)
fig.tight_layout()
fig.savefig("task2.pdf")
