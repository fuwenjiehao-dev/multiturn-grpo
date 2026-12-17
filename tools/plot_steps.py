"""Render the archived gradient norms using the Python standard library."""
import csv
from math import log10
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, TEAL, RED = "#152e40", "#426174", "#006b60", "#a23e12"


def render():
    with (ROOT / "data/steps.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 434" role="img">',
           '<title>Gradient norms before clipping across 120 pilot steps</title>',
           '<desc>Official updates 21 and 37 and corrected updates 3 and 5 exceeded the cap of one.</desc>',
           '<rect width="1000" height="434" fill="#fafbf9"/>',
           '<g font-family="Arial, sans-serif">']

    def label(x, y, s, size=14, color=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')

    label(24, 35, "Before gradient clipping", 23, INK, True)
    label(977, 34, "Qwen3-4B  /  60 updates per arm  /  seed 0", 15, MUTED, anchor="end")
    for j, arm in enumerate(("official", "fix_credited")):
        top = 62 + j * 157
        label(24, top+18, ["Official", "Corrected"][j], 16, TEAL, True)
        points = []
        for v in (100, 1, .01):
            y = top + 56 - 21 * log10(v)
            color = RED if v == 1 else MUTED
            label(137, y+5, f"{v:g}", 13, color, anchor="end")
            stroke = 'stroke-dasharray="6 4"' if v == 1 else 'stroke-opacity=".16"'
            svg.append(f'<path d="M150 {y}H963" stroke="{color}" {stroke}/>')
        for row in rows:
            if row["arm"] != arm:
                continue
            step = int(row["step"])
            v = float(row["grad_norm_before_clip"])
            x = 150 + (step-1)*813/59
            y = top+56-21*log10(v) if v else top+132
            if step == 1 or step % 10 == 0:
                label(round(x,1), top+151, str(step), 13, MUTED, anchor="middle")
            if v:
                points.append(f"{x:.2f},{y:.2f}")
            if v > 1:
                label(round(x+10,1), round(y-5,1), f"{step} / {v:.2f}", 14, RED, True)
            fill = RED if v>1 else TEAL if v else MUTED
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{5 if v>1 else 3}" fill="{fill}"/>')
        svg.append('<polyline points="'+' '.join(points)+f'" stroke="{TEAL}" stroke-opacity=".65" fill="none"/>')
    label(24,415,"Log scale. First steps have zero norm and sit below the axis. Labels show step / norm above the cap of 1.",15,MUTED)
    return "\n".join(svg+["</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT/"docs/gradients.svg").write_bytes(render().encode("utf-8"))
