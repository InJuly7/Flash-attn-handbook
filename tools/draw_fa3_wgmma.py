"""Draw the fixed 64x16 WGMMA MHA lesson with each actual CTA thread and register."""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#cbc8ed", "#ccebd7", "#fff0b6", "#f2cbd3"]
CELL_W, CELL_H, WIDTH = 55, 25, 2200
svg = []


def label(x, y, value, size=15, bold=False, anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{"bold" if bold else "normal"}" text-anchor="{anchor}">{escape(str(value))}</text>')


def rect(x, y, w, h, fill, stroke="#d5deea"):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}"/>')


def panel(y, title, height):
    rect(26, y, WIDTH - 52, height, "white")
    rect(26, y, WIDTH - 52, 42, "#e6edf7")
    label(44, y + 29, title, 21, True)


def grid(x, y, rows, cols, entries, title, row_name="r", col_name="c"):
    label(x, y - 48, title, 19, True)
    label(x - 13, y - 21, f"{row_name} / {col_name}", 13, anchor="end")
    for c in range(cols):
        label(x + c * CELL_W + CELL_W / 2, y - 9, c, 13, anchor="middle")
    for r in range(rows):
        label(x - 8, y + r * CELL_H + 17, r, 13, anchor="end")
        for c in range(cols):
            thread, value = entries[r][c]
            xx, yy = x + c * CELL_W, y + r * CELL_H
            rect(xx, yy, CELL_W, CELL_H, COLORS[thread // 32], "#ffffff")
            label(xx + CELL_W / 2, yy + 17, value, 10, anchor="middle")


def kmajor(r, c):
    return (r // 8) * 128 + (c // 8) * 64 + (r % 8) * 8 + c % 8


def owner(r, c):
    warp = r // 16
    lane = (r % 8) * 4 + (c % 8) // 2
    j = c // 8
    reg = (r % 16 // 8) * 2 + c % 2
    return warp * 32 + lane, j, reg


def transfer(name, rows, elems, transpose=False):
    source, physical = [], [None] * (rows * 16)
    for r in range(rows):
        row = []
        for c in range(16):
            tid = (r * 16 + c) // elems
            row.append((tid, f"T{tid}"))
            offset = kmajor(c, r) if transpose else kmajor(r, c)
            assert physical[offset] is None
            physical[offset] = (tid, f"{name}[{r},{c}]")
        source.append(row)
    assert all(x is not None for x in physical)
    return source, [physical[i:i + 16] for i in range(0, len(physical), 16)]


def arrow(x, y, title):
    svg.append(f'<path d="M{x} {y} H{x+105}" stroke="#526477" stroke-width="3" marker-end="url(#arrow)"/>')
    label(x + 52, y - 12, title, 14, anchor="middle")


header = 120
y = header
for name, rows, elems, transpose in (("Q", 64, 8, False), ("K", 16, 2, False), ("V", 16, 2, True)):
    height = 140 + rows * CELL_H
    panel(y, f"GMem {name} → SMem {name}  |  {rows}×16 FP16; {elems} half / thread; 128 threads", height)
    logical, physical = transfer(name, rows, elems, transpose)
    grid(80, y + 114, rows, 16, logical, f"GMem {name}[{rows},16]  · head-local coordinates")
    grid(1240, y + 114, rows, 16, physical, "SMem physical order  · 16 half per displayed row", "offset/16", "offset%16")
    arrow(1000, y + 140, "K-major" if not transpose else "Vᵀ K-major")
    y += height + 23

panel(y, "QK → Online Softmax → PV  |  m64n8k16 SS × 2; each T owns 8 FP32 values", 1810)
scores = []
for r in range(64):
    row = []
    for c in range(16):
        tid, j, reg = owner(r, c)
        row.append((tid, f"T{tid} f{reg}"))
    scores.append(row)
grid(80, y + 114, 64, 16, scores, "S[64,16] / O[64,16]  · each 8-column tile j = 0 / 1")
grid(1240, y + 114, 64, 16, [
    [((r // 16) * 32 + (r % 8) * 4 + (c % 8) // 2, f"T{owner(r,c)[0]} f{owner(r,c)[2]}")
     for c in range(16)] for r in range(64)], "O GMem writer after final l normalization")
arrow(1000, y + 220, "PV & normalize")
label(80, y + 1750, "r = 16*warp + lane/4; c = 2*(lane%4); f0/f1 = [r,c:c+2]; f2/f3 = [r+8,c:c+2].", 17)
label(80, y + 1778, "The four lanes in a row group reduce m/l; P is converted to FP16 and stored using kmajor_offset(r,c).", 17)
y += 1833

panel(y, "Lane → R_S[j][f] / R_O[j][f]  |  exact output coordinates for all 128 threads", 1000)
for warp in range(4):
    x = 65 + (warp % 2) * 1085
    yy = y + 96 + (warp // 2) * 450
    label(x, yy - 15, f"Warp {warp} (T{warp*32}–T{warp*32+31})", 17, True)
    for j in range(2):
        for f in range(4):
            label(x + 65 + (j * 4 + f) * 113 + 56, yy + 3, f"[{j}][{f}]", 13, anchor="middle")
    for lane in range(32):
        thread = warp * 32 + lane
        r = warp * 16 + lane // 4
        c = 2 * (lane % 4)
        label(x + 54, yy + 17 + lane * 12, f"T{thread}", 10, anchor="end")
        for j in range(2):
            for f in range(4):
                rr, cc = r + (f // 2) * 8, j * 8 + c + f % 2
                assert owner(rr, cc) == (thread, j, f)
                xx = x + 65 + (j * 4 + f) * 113
                rect(xx, yy + 8 + lane * 12, 113, 12, COLORS[warp], "#ffffff")
                label(xx + 56, yy + 17 + lane * 12, f"[{rr},{cc}]", 10, anchor="middle")
y += 1025

# 64 x 16 output elements are covered exactly once by the 128 x 8 fragment entries.
assert len({owner(r, c) for r in range(64) for c in range(16)}) == 1024
head = f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{y}" viewBox="0 0 {WIDTH} {y}"><title>FA3 WGMMA attention layout</title><style>text{{font-family:Arial, sans-serif;fill:#233446}}</style><defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 Z" fill="#526477"/></marker></defs><rect width="{WIDTH}" height="{y}" fill="#eef1f5"/>'
svg.insert(0, head)
label(36, 42, "FA3 · WGMMA SS · GMem / SMem / Register layout", 32, True)
label(36, 72, "B=1 · H=2 · Nq=64 · Nk=48 · D=16 · Br=64 · Bc=16 · 128 threads · SM90a · tile=0", 20)
for w, color in enumerate(COLORS):
    rect(36 + w * 230, 90, 24, 18, color)
    label(66 + w * 230, 105, f"W{w} / T{32*w}–T{32*w+31}", 15)
svg.append("</svg>")
(ROOT / "flash-attn-v3/figure/fa3_wgmma_layout.svg").write_text("\n".join(svg) + "\n")
