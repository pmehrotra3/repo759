import matplotlib
matplotlib.use("Agg")  # write to a file, no window
import matplotlib.pyplot as plt

# task1.out, part (b) lines look like: n int_ms float_ms double_ms
# the part (c) block_dim sweep comes after a "block_dim sweep" line; skip it here
ns, t_int, t_float, t_double = [], [], [], []
with open("task1.out") as f:
    for line in f:
        if line.startswith("block_dim sweep"):
            break
        parts = line.split()
        if len(parts) != 4:
            continue
        ns.append(int(parts[0]))
        t_int.append(float(parts[1]))
        t_float.append(float(parts[2]))
        t_double.append(float(parts[3]))

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(ns, t_int, "o-", label="int (matmul_1)")
ax.plot(ns, t_float, "s-", label="float (matmul_2)")
ax.plot(ns, t_double, "^-", label="double (matmul_3)")

ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("n")
ax.set_ylabel("Time (ms)")
ax.set_title("Tiled matmul time vs. n (block_dim = 32)")
ax.legend()
ax.grid(True, which="major", alpha=0.4)
fig.tight_layout()
fig.savefig("task1.pdf")
