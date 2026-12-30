"""Render the README speed-up comparison from the eight archived ratios."""
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape
import argparse
import replay


def render():
    rows = replay.load("breadth")
    modes = (("Canonical", "canon_vs_faiss", "#006e65"),
             ("Compatibility", "compat_vs_faiss", "#3755a5"))
    medians = [median(row[key] for row in rows.values()) for _, key, _ in modes]
    if len(rows) != 8 or [round(m, 1) for m in medians] != [24.6, 13.4]:
        raise ValueError("Unexpected collection count or median")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 412" width="960" height="412" role="img">',
           '<title>Speed-up over FAISS on one NVIDIA H200</title>',
           '<desc>512 queries for ten neighbours. Bars start at zero on the same scale. '
           'The median across eight collections is 24.6 times in canonical order and '
           '13.4 times in compatibility order.</desc>',
           '<rect width="960" height="412" fill="#ffffff" rx="10"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif">']

    def label(x, y, text, size=16, color="#172d42", weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>')

    label(24, 36, "Speed-up over FAISS", 23, weight=700)
    label(934, 35, "1 H200  /  512 queries  /  K = 10", 16, "#455869", anchor="end")
    label(24, 80, "Collection", weight=700)
    for j, (name, _, color) in enumerate(modes):
        label(198 + 380*j, 80, name, 17, color, 700)
    for i, (name, row) in enumerate(rows.items()):
        y = 105 + 33*i
        if i % 2 == 0:
            svg.append(f'<rect x="12" y="{y-16}" width="936" height="33" fill="#f1f5f8"/>')
        label(24, y+6, name)
        for j, (_, key, color) in enumerate(modes):
            x = 198 + 380*j
            value = row[key]
            if not 0 < value <= 32:
                raise ValueError(f"Check the chart scale for {name}")
            svg.append(f'<rect x="{x}" y="{y-8}" width="{8.7*value:.3f}" height="16" rx="2" fill="{color}"/>')
            label(x+356, y+6, f"{value:.1f}×", 16, color, 700, "end")
    svg.append('<path d="M 12 358 H 948" stroke="#b7c7d4"/>')
    label(24, 389, "Median", 17, weight=700)
    for j, (_, _, color) in enumerate(modes):
        label(554+380*j, 389, f"{medians[j]:.1f}×", 20, color, 700, "end")
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.parse_args().output.write_text(render(), encoding="utf-8")
