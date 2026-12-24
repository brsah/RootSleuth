"""The logo and the picture on the sign-in page. Fixed text only: nothing from users or models."""

from __future__ import annotations

from base64 import b64encode

TAGLINE = "AI agents that find the root cause of incidents"

# A magnifying glass whose handle grows into roots
LOGO = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" fill="none">
  <rect width="48" height="48" rx="13" fill="#1d5c4b"/>
  <circle cx="24" cy="18" r="9" stroke="#fff" stroke-width="3.2"/>
  <circle cx="24" cy="18" r="3" fill="#6fdcb8"/>
  <path d="M24 27v13M24 31c0 4-3 6-8 6.500M24 31c0 4 3 6 8 6.500" stroke="#6fdcb8"
    stroke-width="3" stroke-linecap="round"/>
</svg>"""

_NODES = (  # name, x, y, fill, text
    ("frontend", 70, 150, "#f3b43f", "#2a1c00"),
    ("checkout", 245, 90, "#f3b43f", "#2a1c00"),
    ("cart", 245, 215, "#234f43", "#cfe2da"),
    ("payment", 430, 45, "#e5484d", "#ffffff"),
    ("shipping", 430, 130, "#234f43", "#cfe2da"),
    ("database", 430, 215, "#234f43", "#cfe2da"),
)
_QUIET = (
    "M120 158 C165 175 160 215 195 215",
    "M295 97 C335 110 345 130 380 130",
    "M295 215 H380",
)
_FAULT = ("M120 142 C165 125 155 95 195 90", "M295 82 C335 72 345 48 380 45")


# Pictures are separate documents, so their styles live inside them.
_MOTION = """<style>
text { font-family: "Source Sans 3", "Segoe UI", system-ui, sans-serif }
.flow { stroke-dasharray: 5 9; animation: flow 1.6s linear infinite }
.pulse { transform-box: fill-box; transform-origin: center;
  animation: pulse 2.4s ease-out infinite }
@keyframes flow { to { stroke-dashoffset: -28 } }
@keyframes pulse {
  from { transform: scale(.75); opacity: .7 }
  to { transform: scale(1.6); opacity: 0 }
}
@media (prefers-reduced-motion: reduce) { .flow, .pulse { animation: none } }
</style>"""


def _image(svg: str, alt: str, name: str) -> str:
    """Streamlit removes inline SVG from a page, but keeps images."""
    data = b64encode(svg.encode()).decode()
    return f'<img class="{name}" alt="{alt}" src="data:image/svg+xml;base64,{data}">'


def _node(name: str, x: int, y: int, fill: str, text: str) -> str:
    return (
        f'<rect x="{x - 50}" y="{y - 19}" width="100" height="38" rx="11" fill="{fill}"/>'
        f'<text x="{x}" y="{y + 5}" text-anchor="middle" font-size="14.5" font-weight="600" '
        f'fill="{text}">{name}</text>'
    )


def trace() -> str:
    """Services, with the path from the alert on the left to its cause on the right."""
    quiet = "".join(f'<path d="{d}" stroke="#3b6c5e" stroke-width="2"/>' for d in _QUIET)
    fault = "".join(
        f'<path class="flow" d="{d}" stroke="#f3b43f" stroke-width="3" stroke-linecap="round"/>'
        for d in _FAULT
    )
    pulse = (
        '<rect class="pulse" x="380" y="26" width="100" height="38" rx="11" '
        'stroke="#e5484d" stroke-width="2"/>'
    )
    nodes = "".join(_node(*node) for node in _NODES)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="10 0 520 250" fill="none">'
        f"{_MOTION}{quiet}{fault}{pulse}{nodes}</svg>"
    )
    return _image(svg, "A failure in frontend and checkout, traced back to payment", "trace")


def brand() -> str:
    return f'<div class="brand">{_image(LOGO, "", "logo")}<span>RootSleuth</span></div>'


def hero() -> str:
    return f'<div class="hero">{brand()}<p class="line">{TAGLINE}</p>{trace()}</div>'
