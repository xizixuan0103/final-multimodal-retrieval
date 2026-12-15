"""P2 Matplotlib drawing pattern adapted to retrieval scores."""
import base64
from io import BytesIO
from threading import Lock

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

DRAW_LOCK = Lock()


def score_chart(scores, rows, direction):
    # Keep gallery row order. The result cards are sorted separately.
    with DRAW_LOCK:
        figure = Figure(figsize=(10.4, 3.2), layout="constrained", facecolor="#f9faf9")
        FigureCanvasAgg(figure)
        axes = figure.add_subplot()
        axes.set_facecolor("#f9faf9")
        winner = max(range(len(scores)), key=lambda index: float(scores[index]))
        colors = ["#c3d5de"] * len(scores)
        colors[winner] = "#254f66"
        bars = axes.bar(range(len(scores)), scores, color=colors, width=0.66)
        axes.set_xticks(range(len(scores)), [f"{row:02}" for row in rows])
        axes.set_xlabel("Gallery row")
        axes.set_ylabel("Cosine similarity")
        axes.set_title("Text to image" if direction == "text" else "Image to text",
                       loc="left", fontweight="bold", fontsize=12)
        axes.spines[["top", "right"]].set_visible(False)
        axes.spines[["left", "bottom"]].set_color("#b7c8d0")
        axes.tick_params(colors="#405666", labelsize=9)
        axes.grid(axis="y", alpha=0.2)
        axes.set_axisbelow(True)
        low = min(0, float(min(scores)) - 0.05)
        high = min(1.1, float(max(scores)) + 0.14)
        axes.set_ylim(low, max(0.2, high))
        axes.bar_label(bars, labels=[f"{float(s):.3f}" for s in scores], fontsize=8, padding=4)
        stream = BytesIO()
        figure.savefig(stream, format="png", dpi=130)
        return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
