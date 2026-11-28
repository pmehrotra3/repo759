import matplotlib
matplotlib.use("Agg")  # write to a file, no window
import matplotlib.pyplot as plt

# task1.out lines look like: threads_per_block n time_ms
times = {}
with open("task1.out") as f:
    for line in f:
        tpb, n, ms = line.split()
        times.setdefault(int(tpb), ([], []))
        times[int(tpb)][0].append(int(n))
        times[int(tpb)][1].append(float(ms))

fig, ax = plt.subplots(figsize=(7, 5))
for tpb in sorted(times, reverse=True):
    n, ms = times[tpb]
    ax.plot(n, ms, "o-", label=f"{tpb} threads/block")

ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("n")
ax.set_ylabel("Time (ms)")
ax.set_title("matmul time vs. n")
ax.legend()
ax.grid(True, which="major", alpha=0.4)
fig.tight_layout()
fig.savefig("task1.pdf")

# Optional part (d), for the report only: the same plot plus the HW02 CPU times.
# HW02 task3 measured the CPU only at n = 1024; the dashed lines extend those
# points with the n^3 rule (double n -> 8x the time), so they are estimates.
cpu = {"HW02 mmul1 CPU (i,j,k)": 6325.61, "HW02 mmul2 CPU (i,k,j)": 126.441}
all_n = sorted(times[max(times)][0])
for (label, ms_1024), color in zip(cpu.items(), ["C2", "C3"]):
    est = [ms_1024 * (n / 1024) ** 3 for n in all_n]
    ax.plot(all_n, est, "--", color=color, label=label + ", n³ estimate")
    ax.plot([1024], [ms_1024], "s", color=color, markersize=7)
ax.set_title("matmul time vs. n: GPU (HW06) vs. CPU (HW02)")
ax.legend()
fig.savefig("task1_cpu.pdf")
