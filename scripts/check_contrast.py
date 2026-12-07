"""Contrast gate for the detector tokens. Fails under 4.5:1 for text and 3:1 for components."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKENS = ROOT / "ui" / "src" / "tokens.css"

TEXT_PAIRS = (
    ("text", "base"),
    ("muted", "base"),
    ("accent", "base"),
    ("real", "base"),
    ("uncertain", "base"),
    ("fake", "base"),
    ("plot-line", "plot"),
    ("accent-ink", "accent"),
)
COMPONENT_PAIRS = (
    ("accent", "base"),
    ("focus", "base"),
    ("real", "base"),
    ("uncertain", "base"),
    ("fake", "base"),
)


def _channel(value: float) -> float:
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def luminance(hex_color: str) -> float:
    hex_color = hex_color.strip().lstrip("#")
    red, green, blue = (int(hex_color[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * _channel(red) + 0.7152 * _channel(green) + 0.0722 * _channel(blue)


def ratio(a: str, b: str) -> float:
    left, right = luminance(a), luminance(b)
    high, low = max(left, right), min(left, right)
    return (high + 0.05) / (low + 0.05)


def parse(css: str) -> dict[str, dict[str, str]]:
    blocks: dict[str, dict[str, str]] = {}
    for match in re.finditer(r"([^{]+)\{([^}]+)\}", css):
        name = "dark" if "dark" in match.group(1) else "light"
        tokens = {}
        for key, value in re.findall(r"--([a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})", match.group(2)):
            tokens[key] = value.lower()
        blocks[name] = tokens
    return blocks


def main() -> int:
    themes = parse(TOKENS.read_text(encoding="utf-8"))
    failures = []
    for theme, tokens in themes.items():
        for fg, bg in TEXT_PAIRS:
            value = ratio(tokens[fg], tokens[bg])
            print(f"{theme} text {fg} on {bg}: {value:.2f}")
            if value < 4.5:
                failures.append(f"{theme} {fg} on {bg} is {value:.2f}, need 4.5")
        for fg, bg in COMPONENT_PAIRS:
            value = ratio(tokens[fg], tokens[bg])
            print(f"{theme} component {fg} vs {bg}: {value:.2f}")
            if value < 3.0:
                failures.append(f"{theme} component {fg} vs {bg} is {value:.2f}, need 3")
    if failures:
        print("FAIL")
        for line in failures:
            print(line)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
