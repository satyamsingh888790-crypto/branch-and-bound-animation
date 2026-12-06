"""
FIFO / LIFO Branch and Bound animation (0/1 knapsack)
-----------------------------------------------------
Shows the state-space tree, the live-node list (queue or stack), the current
best profit and a short message for every step.

Run:
    pip install -r requirements.txt
    python main.py                      # FIFO on the default example
    python main.py --mode lifo          # LIFO
    python main.py --speed 1500         # slower (milliseconds per step)
    python main.py --profits 10,10,12,18 --weights 2,4,6,9 --capacity 15

Keys while the animation runs:  SPACE = pause / resume,  S = save screenshot.

Save the four report figures (figures/frame1.png ... frame4.png) without a window:
    python main.py --save-frames figures
Save an animated GIF:
    python main.py --gif fifo.gif
"""
import argparse
import os
import sys


def parse_args():
    ap = argparse.ArgumentParser(description="FIFO/LIFO branch and bound animation")
    ap.add_argument("--mode", choices=["fifo", "lifo"], default="fifo",
                    help="how live nodes are stored: queue (fifo) or stack (lifo)")
    ap.add_argument("--profits", default="10,10,12,18", help="comma separated profits")
    ap.add_argument("--weights", default="2,4,6,9", help="comma separated weights")
    ap.add_argument("--capacity", type=int, default=15, help="knapsack capacity M")
    ap.add_argument("--speed", type=int, default=1100, help="milliseconds per step")
    ap.add_argument("--save-frames", metavar="DIR",
                    help="save 4 key frames as DIR/frame1.png..frame4.png and exit")
    ap.add_argument("--gif", metavar="FILE", help="save the animation as a GIF and exit")
    return ap.parse_args()


ARGS = parse_args()

import matplotlib
if ARGS.save_frames or ARGS.gif:
    matplotlib.use("Agg")          # no window needed
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Patch

plt.rcParams["keymap.save"] = []   # free the S key for our own screenshot


# ----------------------------------------------------------------------------
# 1. Branch and bound simulation: records one snapshot per step
# ----------------------------------------------------------------------------
def simulate(p, w, M, mode):
    n = len(p)

    def upper_bound(k, P, W):
        """Fractional-knapsack bound of the report (Equation 3)."""
        cap, ub = M - W, P
        for i in range(k, n):                 # items k+1..n (0-based k..n-1)
            if w[i] <= cap:
                cap -= w[i]
                ub += p[i]
            else:
                ub += cap * p[i] / w[i]
                break
        return ub

    nodes = {"": dict(P=0, W=0, UB=upper_bound(0, 0, 0), state="waiting")}
    L = [""]                  # FIFO: front = index 0.  LIFO: top = last element
    best, best_node = 0, ""
    snaps = []

    def snap(msg, current=None):
        snaps.append(dict(
            nodes={k: dict(v) for k, v in nodes.items()},
            L=list(L), best=best, best_node=best_node, msg=msg, current=current))

    snap(f"Root created: UB = {nodes['']['UB']:.0f}, best = 0")

    child_order = ["1", "0"] if mode == "fifo" else ["0", "1"]   # LIFO: take is pushed last

    step = 0
    while L:
        x = L.pop(0) if mode == "fifo" else L.pop()
        step += 1
        name = x or "root"
        nodes[x]["state"] = "current"
        snap(f"Step {step}: {'removed from front' if mode == 'fifo' else 'popped from top'}: "
             f"{name} (UB = {nodes[x]['UB']:.0f})", current=x)

        if nodes[x]["UB"] <= best:
            nodes[x]["state"] = "pruned"
            snap(f"{name}: UB {nodes[x]['UB']:.0f} <= best {best} -> pruned", current=x)
            continue

        nodes[x]["state"] = "expanded"
        k = len(x)
        for c in child_order:
            y = x + c
            P = nodes[x]["P"] + (p[k] if c == "1" else 0)
            W = nodes[x]["W"] + (w[k] if c == "1" else 0)
            if W > M:
                nodes[y] = dict(P=P, W=W, UB=float("nan"), state="infeasible")
                snap(f"{y}: weight {W} > {M} -> infeasible", current=x)
                continue
            ub = upper_bound(k + 1, P, W)
            nodes[y] = dict(P=P, W=W, UB=ub, state="waiting")
            note = ""
            if P > best:
                best, best_node = P, y
                note = f"  new best = {best}"
            if k + 1 < n and ub > best:
                L.append(y)
                snap(f"{y}: P={P}, W={W}, UB={ub:.0f} -> kept{note}", current=x)
            else:
                nodes[y]["state"] = "pruned"
                why = "leaf" if k + 1 == n else f"UB {ub:.0f} <= best {best}"
                snap(f"{y}: P={P}, W={W}, UB={ub:.0f} -> pruned ({why}){note}", current=x)
        # mark current node finished
    items = [i + 1 for i, ch in enumerate(best_node) if ch == "1"]
    final = (f"Finished: optimal profit = {best}, items {items}, "
             f"{len(nodes)} nodes generated (full tree: {2 ** (n + 1) - 1})")
    snap(final)
    return snaps


# ----------------------------------------------------------------------------
# 2. Drawing
# ----------------------------------------------------------------------------
COLORS = {"waiting": "#FFFFFF", "current": "#FFE08A", "expanded": "#BBD3F2",
          "pruned": "#F6C2C2", "infeasible": "#F6C2C2"}


def node_xy(prefix):
    level = len(prefix)
    idx = int(prefix, 2) if prefix else 0
    return (idx + 0.5) / 2 ** level, -level


def draw(snap, n, mode, step_no, total, ax_tree, ax_info):
    ax_tree.clear()
    ax_info.clear()
    ax_tree.set_xlim(0, 1)
    ax_tree.set_ylim(-n - 0.6, 0.6)
    ax_tree.axis("off")
    ax_info.axis("off")
    nodes = snap["nodes"]

    for pre in nodes:                       # edges first
        if pre:
            x0, y0 = node_xy(pre[:-1])
            x1, y1 = node_xy(pre)
            ax_tree.plot([x0, x1], [y0, y1], color="#888888", lw=1, zorder=1)
            ax_tree.text((x0 + x1) / 2 + (0.012 if pre[-1] == "0" else -0.012),
                         (y0 + y1) / 2, "take" if pre[-1] == "1" else "skip",
                         fontsize=5.5, color="#999999", ha="center", va="center", zorder=1)

    fs = 8 if n <= 4 else 6.5
    for pre, d in nodes.items():
        x, y = node_xy(pre)
        state = d["state"]
        face = COLORS[state]
        if pre == snap["best_node"] and pre != "" and state != "current":
            face = "#9BE29B"
        ub = "x" if state == "infeasible" else f"{d['UB']:.0f}"
        label = f"{pre or 'root'}\n{ub}"
        ax_tree.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=3,
                     bbox=dict(boxstyle="round,pad=0.3", fc=face, ec="#1F3864",
                               lw=2 if state == "current" else 1,
                               ls="--" if state in ("pruned", "infeasible") else "-"))
    ax_tree.set_title("State-space tree  (node = decisions x1x2..., number = upper bound)",
                      fontsize=10, color="#1F3864")

    # info panel
    L = snap["L"]
    if mode == "fifo":
        title = "FIFO queue  (front -> rear)"
        shown = L
    else:
        title = "LIFO stack  (top -> bottom)"
        shown = list(reversed(L))
    lst = "  ".join(s or "root" for s in shown) if shown else "(empty)"
    ax_info.text(0.0, 0.98, f"{mode.upper()} Branch and Bound", fontsize=14,
                 fontweight="bold", color="#1F3864", va="top")
    ax_info.text(0.0, 0.88, f"Frame {step_no + 1} / {total}", fontsize=9, va="top", color="gray")
    ax_info.text(0.0, 0.80, title, fontsize=10, fontweight="bold", va="top")
    ax_info.text(0.0, 0.74, lst, fontsize=10, va="top", family="monospace", wrap=True)
    ax_info.text(0.0, 0.58, f"best profit so far = {snap['best']}", fontsize=12,
                 fontweight="bold", va="top", color="#1B6E1B")
    ax_info.text(0.0, 0.48, snap["msg"], fontsize=9.5, va="top", wrap=True)
    legend = [Patch(fc=COLORS["waiting"], ec="#1F3864", label="waiting in list"),
              Patch(fc=COLORS["current"], ec="#1F3864", label="current node"),
              Patch(fc=COLORS["expanded"], ec="#1F3864", label="expanded"),
              Patch(fc=COLORS["pruned"], ec="#1F3864", ls="--", label="pruned / infeasible"),
              Patch(fc="#9BE29B", ec="#1F3864", label="best solution")]
    ax_info.legend(handles=legend, loc="lower left", fontsize=8, frameon=False)


# ----------------------------------------------------------------------------
# 3. Main
# ----------------------------------------------------------------------------
def main():
    p = [int(v) for v in ARGS.profits.split(",")]
    w = [int(v) for v in ARGS.weights.split(",")]
    M = ARGS.capacity
    if len(p) != len(w):
        sys.exit("profits and weights must have the same length")
    if len(p) > 6:
        sys.exit("use at most 6 items so that the tree stays readable")

    order = sorted(range(len(p)), key=lambda i: p[i] / w[i], reverse=True)
    if order != list(range(len(p))):
        print("Items re-sorted by profit/weight (needed for the bound):", [i + 1 for i in order])
        p = [p[i] for i in order]
        w = [w[i] for i in order]
    n = len(p)

    snaps = simulate(p, w, M, ARGS.mode)
    total = len(snaps)

    fig, (ax_tree, ax_info) = plt.subplots(
        1, 2, figsize=(13, 6.8), gridspec_kw={"width_ratios": [3.2, 1.6]})
    fig.suptitle(f"0/1 knapsack, M = {M}, profits {p}, weights {w}", fontsize=10)

    def render(i):
        draw(snaps[i], n, ARGS.mode, i, total, ax_tree, ax_info)

    if ARGS.save_frames:
        os.makedirs(ARGS.save_frames, exist_ok=True)
        picks = [0, total // 4, total // 2, total - 1]
        for k, idx in enumerate(picks, start=1):
            render(idx)
            path = os.path.join(ARGS.save_frames, f"frame{k}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print("saved", path)
        return

    anim = FuncAnimation(fig, render, frames=total, interval=ARGS.speed, repeat=True)

    if ARGS.gif:
        anim.save(ARGS.gif, writer="pillow", fps=max(1, round(1000 / ARGS.speed)))
        print("saved", ARGS.gif)
        return

    state = {"paused": False, "shots": 0}

    def on_key(event):
        if event.key == " ":
            if state["paused"]:
                anim.resume()
            else:
                anim.pause()
            state["paused"] = not state["paused"]
        elif event.key == "s":
            state["shots"] += 1
            name = f"screenshot_{ARGS.mode}_{state['shots']}.png"
            fig.savefig(name, dpi=150, bbox_inches="tight")
            print("saved", name)

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == "__main__":
    main()
