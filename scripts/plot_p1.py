"""Draw the pilot frontier directly from measured artifacts."""

import json
from pathlib import Path

from phase1 import out


def main():
    metrics = json.loads((out / "metrics.json").read_text())
    prof = json.loads((out / "profile.json").read_text())
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 530" font-family="sans-serif" font-size="13" fill="#183049">',
        '<rect width="900" height="530" fill="#f8fafc"/>',
    ]

    def text(x, y, s):
        svg.append(f'<text x="{x}" y="{y}">{s}</text>')

    text(24, 27, "Quality by median CPU time, one thread")
    text(410, 27, "Blue = fixed cycle      Green = hindsight at that horizon")
    for row, model in enumerate(["16k", "123k"]):
        times = [v["p50_95_99"][0] for v in prof[model]["1"]]
        for col, (suite, label) in enumerate(
            [
                ("exact", "WDL preservation"),
                ("puzzle", "First move match"),
                ("game", "Expected score"),
            ]
        ):
            x = 55 + col * 295
            y = 82 + row * 230
            text(x, y - 20, model + " / " + label)
            d = metrics[suite + model]
            for f in [0, 0.25, 0.5, 0.75, 1]:
                yy = y + 150 * (1 - f)
                text(x - 38, yy + 4, f"{f:.2f}")
                svg.append(f'<path d="M{x} {yy}h220" stroke="#d4dee7"/>')
            text(x, y + 170, "0 ms")
            text(x + 162, y + 170, f"{max(times):.1f} ms")
            for key, color in [("oracle", "#078359"), ("fixed", "#1668bc")]:
                pts = [
                    (x + 220 * t / max(times), y + 150 * (1 - q))
                    for t, q in zip(times, d[key], strict=True)
                ]
                coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
                svg.append(
                    f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>'
                )
                for a, b in pts:
                    svg.append(f'<circle cx="{a}" cy="{b}" r="2.4" fill="{color}"/>')
    text(
        24,
        515,
        "Development pilot. Hindsight uses future labels. Its time coordinate uses the fixed baseline cost for reference.",
    )
    Path("docs/phase1-curves.svg").write_text("\n".join(svg + ["</svg>"]))


if __name__ == "__main__":
    main()
