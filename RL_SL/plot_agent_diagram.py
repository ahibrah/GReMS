"""
Clean 3-box agent diagram for PowerPoint presentation.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

OUT_DIR = Path("plots/presentation")
OUT_DIR.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(16, 7.5))
ax.set_xlim(0, 16)
ax.set_ylim(0, 7.5)
ax.axis("off")
fig.patch.set_facecolor("#F0F2F5")

C_INPUT  = "#4C72B0"
C_AGENT  = "#2D6A4F"
C_OUTPUT = "#C44E52"
C_WHITE  = "#FFFFFF"
C_DARK   = "#2B2D42"

def box(ax, x, y, w, h, fc, ec="none", lw=0, alpha=1.0, radius=0.3, zorder=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                  boxstyle=f"round,pad=0,rounding_size={radius}",
                  facecolor=fc, edgecolor=ec, linewidth=lw,
                  alpha=alpha, zorder=zorder))

def bullet(ax, x, y, color, label, bold=False):
    ax.add_patch(plt.Circle((x, y), 0.07, color=color, zorder=6))
    ax.text(x + 0.22, y, label, fontsize=10.5, va="center", zorder=6,
            color=C_DARK, fontweight="bold" if bold else "normal")

def arrow(ax, x1, y, x2):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(
                    arrowstyle="->, head_width=0.4, head_length=0.22",
                    color="#888888", lw=2.5), zorder=5)

# ─── background panels ───
BOX_Y, BOX_H = 0.85, 5.9
for bx, color in [(0.3, C_INPUT), (5.7, C_AGENT), (11.1, C_OUTPUT)]:
    box(ax, bx, BOX_Y, 4.4, BOX_H, C_WHITE, ec=color, lw=2.0, zorder=2)
    # header strip
    box(ax, bx, BOX_Y + BOX_H - 0.78, 4.4, 0.78, color, zorder=3)

# ─── header titles ───
for bx, title in [(0.3, "INPUT"), (5.7, "GNN AGENT  (PPO)"), (11.1, "OUTPUT")]:
    ax.text(bx + 2.2, BOX_Y + BOX_H - 0.38, title,
            ha="center", va="center", fontsize=13.5,
            fontweight="bold", color=C_WHITE, zorder=5)

# ═══════════════════════════════
# INPUT box content
# ═══════════════════════════════
items_in = [
    ("Network graph (nodes + edges)",   True),
    ("Compute speed per node",          False),
    ("Memory per node",                 False),
    ("Link bandwidth",                  False),
    ("Link latency",                    False),
    ("Variable size:  3 – 20 nodes",    False),
]
x_in = 0.3
for i, (label, bold) in enumerate(items_in):
    y_i = BOX_Y + BOX_H - 1.30 - i * 0.62
    bullet(ax, x_in + 0.35, y_i, C_INPUT, label, bold)

# small network sketch at bottom of INPUT box
nodes_xy = {0:(1.05,1.55), 1:(1.90,2.05), 2:(0.72,2.20),
            3:(1.65,1.10), 4:(2.45,1.50)}
edges    = [(0,1),(0,2),(0,3),(1,4),(3,4),(1,2)]
ncols    = {0:"#4C72B0",1:"#6B9FD4",2:"#A8C4E0",3:"#B8D4EC",4:"#5589C0"}
for u, v in edges:
    x0,y0 = nodes_xy[u]; x1,y1 = nodes_xy[v]
    ax.plot([x0,x1],[y0,y1], color="#AABBCC", lw=1.6, zorder=3)
for n,(x,y) in nodes_xy.items():
    ax.add_patch(plt.Circle((x,y),0.15,color=ncols[n],zorder=4,ec="white",lw=1.5))
    ax.text(x,y,f"n{n}",ha="center",va="center",
            fontsize=7,color="white",fontweight="bold",zorder=5)

# ═══════════════════════════════
# AGENT box content
# ═══════════════════════════════
items_ag = [
    ("Reads the graph structure",       True),
    ("Message passing between nodes",   False),
    ("Learns which nodes are central",  False),
    ("Actor:  outputs split decision",  False),
    ("Critic: estimates value",         False),
]
x_ag = 5.7
for i, (label, bold) in enumerate(items_ag):
    y_i = BOX_Y + BOX_H - 1.30 - i * 0.62
    bullet(ax, x_ag + 0.35, y_i, C_AGENT, label, bold)

# training badge
box(ax, x_ag + 0.35, BOX_Y + 0.22, 3.7, 0.65,
    "#D4EDDA", ec=C_AGENT, lw=1.5, zorder=4)
ax.text(x_ag + 2.2, BOX_Y + 0.55,
        "Trained on random networks across\n4 topology families for 25M steps",
        ha="center", va="center", fontsize=10,
        color=C_AGENT, fontweight="bold", zorder=5)

# ═══════════════════════════════
# OUTPUT box content
# ═══════════════════════════════
ax.text(11.1 + 2.2, BOX_Y + BOX_H - 1.10,
        "Split inference plan:", ha="center", va="center",
        fontsize=11, fontweight="bold", color=C_OUTPUT, zorder=5)

groups = [
    ("Group 1", "L1 – L7",   "x1 chunk",   "#4C72B0", "node  n1"),
    ("Group 2", "L8 – L14",  "x1 chunk",   "#DD8452", "node  n1"),
    ("Group 3", "L15 – L21", "x6 chunks",  "#55A868", "n1, n2, n4, n5, n7, n8"),
]
x_out = 11.1
for i, (grp, layers, chunks, col, nodes) in enumerate(groups):
    ry = BOX_Y + BOX_H - 1.85 - i * 1.05
    # row background
    box(ax, x_out + 0.28, ry - 0.42, 3.86, 0.95,
        col, alpha=0.10, ec=col, lw=1.0, zorder=4)
    # colour dot + group name
    ax.add_patch(plt.Circle((x_out+0.58, ry+0.08), 0.10, color=col, zorder=6))
    ax.text(x_out+0.80, ry+0.10, grp,
            fontsize=10, fontweight="bold", color=col, va="center", zorder=6)
    ax.text(x_out+0.80, ry-0.18, f"{layers}   |   {chunks}",
            fontsize=9.5, color="#444444", va="center", zorder=6)
    ax.text(x_out+0.80, ry-0.42, f"-> {nodes}",
            fontsize=8.5, color="#777777", va="center", style="italic", zorder=6)

# goal badge
box(ax, x_out + 0.35, BOX_Y + 0.22, 3.7, 0.65,
    "#FDECEA", ec=C_OUTPUT, lw=1.5, zorder=4)
ax.text(x_out + 2.2, BOX_Y + 0.55,
        "Goal:  minimise inference latency",
        ha="center", va="center", fontsize=10,
        color=C_OUTPUT, fontweight="bold", zorder=5)

# ─── arrows ───
arrow(ax, 4.75, 3.8, 5.65)
arrow(ax, 10.15, 3.8, 11.05)

# ─── bottom property badges — centred under each box ───
# Box centres: INPUT=2.5, AGENT=7.9, OUTPUT=13.3
badges = [
    (2.5,  "Any topology  (BA / WS / RGG / ER)", C_INPUT),
    (7.9,  "Any size  (3 – 20 nodes)",            C_AGENT),
    (13.3, "End-to-end inference latency",         C_OUTPUT),
]
for cx, txt, col in badges:
    ax.text(cx, 0.42, txt, ha="center", va="center", fontsize=10.5,
            color=C_WHITE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.38", fc=col, ec="none", alpha=0.88))

plt.tight_layout(pad=0.2)
for fmt in ["pdf", "png"]:
    out = OUT_DIR / f"agent_diagram.{fmt}"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"Saved -> {out}")
plt.close(fig)
print("Done.")
