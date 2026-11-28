import matplotlib
matplotlib.use("Agg")  # write to a file, no window
import matplotlib.pyplot as plt

# task2.out lines look like: threads_per_block n time_ms
times = {}
with open("task2.out") as f:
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
ax.set_title("stencil time vs. n (R = 128)")
ax.legend()
ax.grid(True, which="major", alpha=0.4)
fig.tight_layout()
fig.savefig("task2.pdf")

# Optional part (d), for the report only: the same plot plus the HW02 CPU convolve.
# HW02 ran the sequential 2D convolve once: 1024 x 1024 image (2^20 outputs), 3 x 3 mask,
# 13.8952 ms. Time grows linearly with the number of outputs, so the dashed line is an estimate.
cpu_ms, cpu_n = 13.8952, 1024 * 1024
all_n = sorted(times[max(times)][0])
ax.plot(all_n, [cpu_ms * n / cpu_n for n in all_n], "--", color="C2",
        label="HW02 convolve CPU (3x3 mask), linear estimate")
ax.plot([cpu_n], [cpu_ms], "s", color="C2", markersize=7)
ax.set_xlabel("n (number of output elements)")
ax.set_title("stencil (GPU, HW06) vs. convolve (CPU, HW02)")
ax.legend()
fig.savefig("task2_cpu.pdf")
