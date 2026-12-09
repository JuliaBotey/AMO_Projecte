"""
Estil comú dels gràfics del projecte (matplotlib).
Colors categòrics fixos per mode d'enviament (sempre el mateix color per al
mateix mode) i un sol eix Y per gràfic (quan hi ha magnituds d'escala diferent
es fan subgràfics separats).
"""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Standard, Second, First, Same Day
MODE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
C_OPT = "#257de0"      # solució òptima
C_HIST = "#f47230"     # històric
C_ALT = "#6a4ce2"      # alternatives
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.titlesize": 10.5,
    "axes.titlelocation": "left",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
})


def save(fig, output_dir: str, name: str) -> str:
    path = os.path.join(output_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
