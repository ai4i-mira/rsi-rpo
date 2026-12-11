"""Minimal SVG path parser for the provider logos (scripts/logos/*.svg, Simple Icons, 24x24 viewBox).
Returns a matplotlib Path with the y axis flipped, so the logo can be drawn as a PathPatch."""

import math
import re
from pathlib import Path as FilePath

from matplotlib.path import Path

NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
ARGS = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}


def _tokens(d):
    i = 0
    while i < len(d):
        ch = d[i]
        if ch.isalpha():
            yield ch
            i += 1
        elif ch in " ,\t\n":
            i += 1
        else:
            m = NUM.match(d, i)
            yield float(m.group())
            i = m.end()


def _read_args(d):
    """Split a path string into (command, [args]) pairs, handling compact arc flags such as '0 01.5.5'."""
    out, cmd, buf, flags_pos = [], None, [], set()
    i = 0
    while i < len(d):
        ch = d[i]
        if ch.isalpha():
            if cmd is not None:
                out.append((cmd, buf))
            cmd, buf = ch, []
            i += 1
            continue
        if ch in " ,\t\n":
            i += 1
            continue
        n = ARGS[cmd.upper()]
        if cmd.upper() == "A" and len(buf) % 7 in (3, 4) and ch in "01":
            buf.append(float(ch))
            i += 1
            continue
        m = NUM.match(d, i)
        buf.append(float(m.group()))
        i = m.end()
    if cmd is not None:
        out.append((cmd, buf))
    return out


def _arc(x1, y1, rx, ry, phi, fa, fs, x2, y2):
    """Endpoint arc to cubic Bezier segments (SVG implementation notes, F.6)."""
    if rx == 0 or ry == 0:
        return [(x2, y2)], [Path.LINETO]
    rx, ry = abs(rx), abs(ry)
    cp, sp = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    x1p, y1p = cp * dx + sp * dy, -sp * dx + cp * dy
    lam = x1p ** 2 / rx ** 2 + y1p ** 2 / ry ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx ** 2 * ry ** 2 - rx ** 2 * y1p ** 2 - ry ** 2 * x1p ** 2
    den = rx ** 2 * y1p ** 2 + ry ** 2 * x1p ** 2
    coef = math.sqrt(max(0, num / den)) * (-1 if fa == fs else 1)
    cxp, cyp = coef * rx * y1p / ry, -coef * ry * x1p / rx
    cx, cy = cp * cxp - sp * cyp + (x1 + x2) / 2, sp * cxp + cp * cyp + (y1 + y2) / 2

    def ang(ux, uy, vx, vy):
        a = math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        return a

    t1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dt = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not fs and dt > 0:
        dt -= 2 * math.pi
    elif fs and dt < 0:
        dt += 2 * math.pi
    n = max(1, int(math.ceil(abs(dt) / (math.pi / 2))))
    step = dt / n
    k = 4 / 3 * math.tan(step / 4)
    verts, codes = [], []
    t = t1
    for _ in range(n):
        c1, s1, c2, s2 = math.cos(t), math.sin(t), math.cos(t + step), math.sin(t + step)
        pts = [(c1 - k * s1, s1 + k * c1), (c2 + k * s2, s2 - k * c2), (c2, s2)]
        for px, py in pts:
            px, py = px * rx, py * ry
            verts.append((cp * px - sp * py + cx, sp * px + cp * py + cy))
        codes += [Path.CURVE4] * 3
        t += step
    return verts, codes


def parse(d):
    verts, codes = [], []
    x = y = sx = sy = 0.0
    last_ctrl, last_cmd = None, ""
    for cmd, args in _read_args(d):
        rel, C = cmd.islower(), cmd.upper()
        n = ARGS[C]
        groups = [args[i:i + n] for i in range(0, len(args), n)] if n else [[]]
        for gi, a in enumerate(groups):
            ox, oy = (x, y) if rel else (0, 0)
            if C == "M" and gi == 0:
                x, y = a[0] + ox, a[1] + oy
                sx, sy = x, y
                verts.append((x, y)); codes.append(Path.MOVETO)
            elif C in "ML":
                x, y = a[0] + ox, a[1] + oy
                verts.append((x, y)); codes.append(Path.LINETO)
            elif C == "H":
                x = a[0] + (x if rel else 0)
                verts.append((x, y)); codes.append(Path.LINETO)
            elif C == "V":
                y = a[0] + (y if rel else 0)
                verts.append((x, y)); codes.append(Path.LINETO)
            elif C == "C":
                p1, p2, p = (a[0] + ox, a[1] + oy), (a[2] + ox, a[3] + oy), (a[4] + ox, a[5] + oy)
                verts += [p1, p2, p]; codes += [Path.CURVE4] * 3
                last_ctrl, (x, y) = p2, p
            elif C == "S":
                p1 = (2 * x - last_ctrl[0], 2 * y - last_ctrl[1]) if last_cmd in "CS" and last_ctrl else (x, y)
                p2, p = (a[0] + ox, a[1] + oy), (a[2] + ox, a[3] + oy)
                verts += [p1, p2, p]; codes += [Path.CURVE4] * 3
                last_ctrl, (x, y) = p2, p
            elif C == "Q":
                q, p = (a[0] + ox, a[1] + oy), (a[2] + ox, a[3] + oy)
                verts += [q, p]; codes += [Path.CURVE3] * 2
                last_ctrl, (x, y) = q, p
            elif C == "T":
                q = (2 * x - last_ctrl[0], 2 * y - last_ctrl[1]) if last_cmd in "QT" and last_ctrl else (x, y)
                p = (a[0] + ox, a[1] + oy)
                verts += [q, p]; codes += [Path.CURVE3] * 2
                last_ctrl, (x, y) = q, p
            elif C == "A":
                p = (a[5] + ox, a[6] + oy)
                v, c = _arc(x, y, a[0], a[1], a[2], int(a[3]), int(a[4]), *p)
                verts += v; codes += c
                x, y = p
            elif C == "Z":
                verts.append((sx, sy)); codes.append(Path.CLOSEPOLY)
                x, y = sx, sy
            last_cmd = C
            if C not in "CSQT":
                last_ctrl = None
    return Path([(vx, 24 - vy) for vx, vy in verts], codes)


def logo(name):
    text = (FilePath(__file__).parent / "logos" / f"{name}.svg").read_text(encoding="utf-8")
    return parse(re.search(r'\bd="([^"]+)"', text).group(1))
