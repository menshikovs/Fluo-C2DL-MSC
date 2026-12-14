"""Draw assets/architecture.svg and assets/local_evaluation.svg (no dataset material).

usage: python scripts/make_figures.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, SURFACE, LINE = "#191919", "#666666", "#ffffff", "#d9d9d6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00a888"


def svg(width, height, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'font-family="Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-label="{title}">\n'
            f'<title>{title}</title>\n<rect width="{width}" height="{height}" fill="{SURFACE}"/>\n{body}</svg>\n')


def text(x, y, s, size=14, colour=INK, anchor="middle", weight="400"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{colour}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>\n'


def box(x, y, w, h, lines, accent=MUTED):
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#fbfbfa" stroke="{LINE}"/>\n'
    out += f'<rect x="{x}" y="{y}" width="5" height="{h}" rx="2" fill="{accent}"/>\n'
    top = y + h / 2 - (len(lines) - 1) * 9 + 5
    for i, line in enumerate(lines):
        out += text(x + w / 2, top + i * 18, line, 14 if i == 0 else 12, INK if i == 0 else MUTED, weight="600" if i == 0 else "400")
    return out


def arrow(points, colour=MUTED):
    path = "M" + " L".join(f"{x} {y}" for x, y in points)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
    head = f"M{x1} {y1} L{x1 - 8 * dx - 4 * dy} {y1 - 8 * dy - 4 * dx} L{x1 - 8 * dx + 4 * dy} {y1 - 8 * dy + 4 * dx} Z"
    return f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="1.5"/>\n<path d="{head}" fill="{colour}"/>\n'


def architecture():
    b = text(450, 30, "Cell ROI 1.0 inference", 18, weight="600")
    b += box(320, 48, 260, 46, ["Microscopy frame (16-bit)", "per-frame intensity normalisation"])
    b += box(40, 146, 250, 74, ["U24", "primary foreground, Pu", "4,367,641 parameters"], BLUE)
    b += box(325, 146, 250, 74, ["B0", "regional markers, Pm", "4,367,641 parameters"], ORANGE)
    b += box(610, 146, 250, 74, ["GMS25", "gold-guided complementary foreground, Pg", "4,367,641 parameters"], AQUA)
    for x in (165, 450, 735):
        b += arrow([(450, 94), (450, 120), (x, 120), (x, 146)])
    b += box(150, 262, 390, 62, ["Adaptive F2 reconstruction", "markers from Pm, watershed and region merging on Pu"], ORANGE)
    b += arrow([(165, 220), (165, 262)], BLUE) + arrow([(450, 220), (450, 262)], ORANGE)
    b += box(260, 366, 390, 62, ["V12 complementary expansion", "adds Pg-supported pixels to existing instances"], AQUA)
    b += arrow([(345, 324), (345, 366)])
    b += arrow([(735, 220), (735, 397), (650, 397)], AQUA)
    b += arrow([(90, 220), (90, 397), (260, 397)], BLUE)
    b += box(300, 462, 310, 46, ["Field-of-interest filter", "50 px border"])
    b += arrow([(455, 428), (455, 462)])
    b += box(300, 542, 310, 46, ["Frame-to-frame tracking", "assignment on overlap, distance, shape"])
    b += arrow([(455, 508), (455, 542)])
    b += box(300, 622, 310, 46, ["Instance masks and track records", "maskTTT.tif, res_track.txt"])
    b += arrow([(455, 588), (455, 622)])
    b += text(450, 700, "Three networks of the same U-Net architecture: 13,102,923 trainable parameters in total.", 13, MUTED)
    return svg(900, 720, b, "Cell ROI inference architecture")


def marker(x, y, colour, shape):
    ring = f'stroke="{SURFACE}" stroke-width="2"'
    if shape == 0:
        return f'<circle cx="{x}" cy="{y}" r="6" fill="{colour}" {ring}/>\n'
    if shape == 1:
        return f'<rect x="{x - 5.5}" y="{y - 5.5}" width="11" height="11" fill="{colour}" {ring}/>\n'
    return f'<path d="M{x} {y - 7} L{x + 7} {y + 5} L{x - 7} {y + 5} Z" fill="{colour}" {ring}/>\n'


def panel(top, title, subtitle, rows):
    metrics = ["SEG", "DET", "TRA", "OP_CSB", "OP_CTB"]
    left, width, height = 70, 780, 210
    y = lambda v: top + 66 + height * (1.0 - v) / 0.45
    b = text(left, top + 20, title, 15, anchor="start", weight="600") + text(left, top + 39, subtitle, 12, MUTED, "start")
    for v in (0.6, 0.7, 0.8, 0.9, 1.0):
        b += f'<line x1="{left}" x2="{left + width}" y1="{y(v)}" y2="{y(v)}" stroke="{LINE}" stroke-width="1"/>\n'
        b += text(left - 10, y(v) + 4, f"{v:.1f}", 11, MUTED, "end")
    for j, (name, values) in enumerate(rows.items()):
        lx = left + j * 150
        b += marker(lx + 6, top + 54, (BLUE, ORANGE, AQUA)[j], j) + text(lx + 18, top + 58, name, 12, anchor="start")
        for i, metric in enumerate(metrics):
            b += marker(left + width * (i + 0.5) / 5 + (j - 1) * 20, y(values[metric]), (BLUE, ORANGE, AQUA)[j], j)
    for i, metric in enumerate(metrics):
        b += text(left + width * (i + 0.5) / 5, top + 76 + height + 20, metric, 12)
    return b


def evaluation():
    data = json.loads((ROOT / "docs" / "results.json").read_text())
    body = panel(8, "A. Development: cross-sequence evaluation", "Train on one sequence, test on the other; 3 seeds x 2 folds. Development models.", data["historical_loso"]["rows"])
    body += f'<line x1="20" x2="880" y1="330" y2="330" stroke="{INK}" stroke-width="1" stroke-dasharray="4 4"/>\n'
    body += panel(346, "B. Released weights: in-sample", "Evaluated on their own training sequences. Not validation; not comparable with panel A.", data["full_training_in_sample"]["rows"])
    body += text(450, 678, "The value axis starts at 0.55. Exact values: docs/evaluation.md. Official test results: pending.", 11, MUTED)
    return svg(900, 692, body, "Local evaluation under two different protocols")


if __name__ == "__main__":
    (ROOT / "assets" / "architecture.svg").write_text(architecture(), encoding="utf-8", newline="\n")
    (ROOT / "assets" / "local_evaluation.svg").write_text(evaluation(), encoding="utf-8", newline="\n")
    print("written")
