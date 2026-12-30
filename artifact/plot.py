"""Draw a portable scaling figure from the same measurements as replay.py."""
from math import log10
from pathlib import Path
from xml.sax.saxutils import escape
import argparse
import replay


def render():
    cells = replay.scaling(replay.load("scaling"))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 760" width="1060" height="760" role="img">',
           '<title>Spica and two FAISS baselines on Deep, 10,000 queries</title>',
           '<desc>Strong and weak scaling for 100 and 1,000 neighbours. Lower times are better. '
           'The two horizontal axes count GPUs. Vertical axes show seconds on logarithmic scales.</desc>',
           '<rect width="1060" height="760" fill="#fff"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#172d42">']

    def text(x, y, string, size=14, anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(str(string))}</text>')

    def line(x, y, end, bottom, color="#dce4e9", width=1, dash="none"):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{end}" y2="{bottom}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def mark(x, y, i):
        color = colors[i]
        if i in (0, 2):
            svg.append(f'<circle cx="{x}" cy="{y}" r="{4 if i == 0 else 5}" '
                       f'fill="{color if i == 0 else "white"}" stroke="{color}" stroke-width="2"/>')
        else:
            svg.append(f'<rect x="{x-3}" y="{y-3}" width="6" height="6" fill="{color}" '
                       f'stroke="{color}" transform="rotate(45 {x} {y})"/>')

    colors = ("#007765", "#ac470c", "#2c5bad", "#6e607c")
    text(34, 39, "Exact search across 1 to 16 GPUs", 26, weight=700)
    text(34, 66, "Deep   /   10,000 queries   /   H200   /   seconds per call, lower is better", 16)
    for i, name in enumerate(replay.ORDERS):
        x = 36 + 254*i
        line(x, 101, x+36, 101, colors[i], 2.5, "6 4" if i >= 2 else "none")
        mark(x+18, 101, i)
        text(x+48, 106, name, 16)
    for col, k in enumerate((100, 1000)):
        for row, study in enumerate(("strong", "weak")):
            x0, y0 = 81+col*512, 176+row*274
            caption = "125M total" if not row else "41.7M per GPU"
            text(x0-46, y0-23, f"{caption}   /   K = {k:,}", 17, weight=700)
            def y(v):
                return round(y0+196-196*log10(v/.025)/log10(50/.025), 3)
            for tick in (.03, .1, .3, 1, 3, 10, 30):
                line(x0, y(tick), x0+418, y(tick))
                text(x0-10, y(tick)+5, tick, anchor="end")
            for a, w in enumerate(replay.WIDTHS):
                text(x0+a*102+5, y0+217, w, anchor="middle")
            for i, name in reversed(list(enumerate(replay.ORDERS))):
                prev = None
                for a, w in enumerate(replay.WIDTHS):
                    val = cells[study, name, k, w]
                    x = x0+5+a*102+(-3 if i == 2 else 3 if i == 3 else 0)
                    point = y(val["seconds"])
                    if prev:
                        line(*prev, x, point, colors[i], 2.4, "6 4" if i >= 2 else "none")
                    line(x, y(val["minimum"]), x, y(val["maximum"]), colors[i], 2)
                    mark(x, point, i)
                    prev = x, point
    text(530, 698, "GPUs", 16, "middle", 700)
    text(34, 734, "Log scale. Points show medians of three repeats. Vertical bars span their range.", 15)
    return "\n".join(svg + ["</g></svg>\n"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    args.file.write_text(render(), encoding="utf-8")
