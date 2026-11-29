"""Synthetic embossed square-boss plate for the grinding workbench exercise.

The plate is a regular grid of square bosses.  Each boss carries the same small
right-facing bevel, which is the fixed reading point used by the grinding
workbench.  High bosses still stand proud and give a strong positive
opposed-light response on that bevel; already-flat bosses read near zero.  A
deliberate detector gap leaves one cell without an original reading, and two
high bosses are named retainer specimens.

A second, post-grind pair renders the same plate after the planned passes:
scheduled bosses are lowered to the flat field while retainers and untouched
cells keep their original relief.
"""

from datetime import datetime, timedelta, timezone

import numpy as np

from .frame import Frame, Scene
from .demo import photograph

BOSS_SOURCE = "rakingledger-boss-plate-v1"
BOSS_LABEL = "Plate RL-14 · Embossed square-boss grinding coupon"

GRID_ROWS, GRID_COLUMNS = 4, 6
PITCH = 44
MARGIN = 18
HEIGHT = MARGIN * 2 + GRID_ROWS * PITCH
WIDTH = MARGIN * 2 + GRID_COLUMNS * PITCH

# High bosses.  The first nine form three disjoint L triples the three-foot head
# covers directly.  The last four make a full 2x2 high block at the lower right;
# a named retainer there can stay original while the other three form one pass.
HIGH_TRIPLES = [
    ((0, 0), (0, 1), (1, 0)),
    ((0, 3), (0, 4), (1, 4)),
    ((2, 1), (2, 2), (3, 1)),
]
RETAINER_BLOCK = ((2, 4), (2, 5), (3, 4), (3, 5))
HIGH_BOSSES = frozenset(
    cell for triple in HIGH_TRIPLES for cell in triple
) | frozenset(RETAINER_BLOCK)
# ANVIL-A sits inside a fixed L triple that must be ground (original is lost);
# ANVIL-B is the lower-right retainer that the order can leave standing.
NAMED_RETAINERS = {(0, 3): "ANVIL-A", (2, 4): "ANVIL-B"}
# A flat cell whose original reading is deliberately missing (detector gap).
UNMEASURED_CELL = (1, 2)

BOSS_HALF = 13
BEVEL_WIDTH = 7
BEVEL_SLOPE = 1.0
BASE_BRASS = np.array((0.62, 0.47, 0.28))
FLAT_BRASS = np.array((0.58, 0.55, 0.48))


def cell_origin(row, column):
    return MARGIN + column * PITCH, MARGIN + row * PITCH


def boss_fields(ground_cells=()):
    """Build albedo and height planes, lowering any scheduled high bosses."""
    rows, cols = np.indices((HEIGHT, WIDTH), dtype=float)
    albedo = np.empty((HEIGHT, WIDTH, 3), dtype=float)
    albedo[:] = BASE_BRASS
    # Gentle plate-wide mottling so full-frame lighting statistics stay meaningful.
    albedo += (0.02 * np.sin(cols * 0.11) * np.cos(rows * 0.09))[..., None]
    height = np.zeros((HEIGHT, WIDTH), dtype=float)

    ground = frozenset(ground_cells)
    for row in range(GRID_ROWS):
        for column in range(GRID_COLUMNS):
            x0, y0 = cell_origin(row, column)
            cx, cy = x0 + PITCH // 2, y0 + PITCH // 2
            in_boss = (np.abs(cols - cx) <= BOSS_HALF) & (np.abs(rows - cy) <= BOSS_HALF)
            is_high = (row, column) in HIGH_BOSSES and (row, column) not in ground
            if is_high:
                # Flat proud top covering most of the boss.
                top = in_boss & (cols < cx - BOSS_HALF + BEVEL_WIDTH)
                height[top] = 2.6
                # Right-facing bevel on the boss's right edge: height rises toward
                # the right, so the outward normal points right and the bevel
                # darkens under the left lamp and brightens under the right lamp,
                # giving a positive (left minus right) opposed-light response.
                bevel = in_boss & (cols >= cx - BOSS_HALF + BEVEL_WIDTH)
                rise = (cols[bevel] - (cx - BOSS_HALF)) / BEVEL_WIDTH
                height[bevel] = 0.4 + BEVEL_SLOPE * rise * 2.2
                albedo[in_boss] = BASE_BRASS
            else:
                # Flat boss, level with the surrounding plate.
                albedo[in_boss] = FLAT_BRASS
                height[in_boss] = 0.0
    return albedo, height


def detector_support():
    support = np.ones((HEIGHT, WIDTH), dtype=bool)
    x0, y0 = cell_origin(*UNMEASURED_CELL)
    # Cover the right-bevel reading window of the unmeasured cell.
    support[y0 + PITCH // 2 - 6 : y0 + PITCH // 2 + 6,
            x0 + PITCH // 2 + 2 : x0 + PITCH // 2 + 14] = False
    return support


def _pair(albedo, height, support, suffix, start, mm_per_pixel=0.02):
    frames = []
    for i, (title, azimuth) in enumerate((
        (f"RL-14 · Left light 180° {suffix}".strip(), 180),
        (f"RL-14 · Right light 0° {suffix}".strip(), 0),
    )):
        photo = photograph(albedo, height, azimuth, 45)
        scene = Scene.read({
            "name": title,
            "captured_at": (start + timedelta(minutes=3 * i)).isoformat(),
            "instrument": "Synthetic reflectance camera",
            "orientation": "upright", "light_mode": "raking",
            "light_azimuth_deg": azimuth, "light_elevation_deg": 45,
            "mm_per_pixel": mm_per_pixel,
            "notes": "Procedural embossed square-boss coupon; fixed right-bevel reading points.",
        }, synthetic=True)
        frames.append(Frame(photo, support.copy(), scene))
    return frames


def boss_plate_frames():
    """Original opposed pair plus the same pair after a clean trial grind.

    The trial grind lowers exactly the bosses that a retainer-aware order
    schedules: every high boss except the protectable lower-right retainer, so a
    verification against the saved order comes back clean.
    """
    start = datetime(2026, 11, 21, 9, 0, tzinfo=timezone.utc)
    support = detector_support()
    before_albedo, before_height = boss_fields()
    before = _pair(before_albedo, before_height, support, "original", start)

    # Lower every scheduled high boss while keeping the protectable retainer
    # (the named boss in the lower-right block) at its original relief.
    protected = frozenset((row, column) for (row, column), name in NAMED_RETAINERS.items()
                          if (row, column) in RETAINER_BLOCK)
    scheduled = tuple(sorted(HIGH_BOSSES - protected))
    after_albedo, after_height = boss_fields(ground_cells=scheduled)
    after_support = np.ones((HEIGHT, WIDTH), dtype=bool)
    after = _pair(after_albedo, after_height, after_support, "after trial grind",
                  start + timedelta(hours=2))
    return before, after


def grid_parameters():
    """Parameter payload that aligns the workbench grid to this plate."""
    return {
        "grid_rows": GRID_ROWS,
        "grid_columns": GRID_COLUMNS,
        "cell_pitch_px": PITCH,
        "origin_x": MARGIN,
        "origin_y": MARGIN,
        "read_offset_x_px": BOSS_HALF - BEVEL_WIDTH // 2 + 1,
        "read_offset_y_px": 0,
        "read_window_px": 9,
        "minimum_response": 0.11,
        "minimum_read_coverage": 0.8,
        "retainers": [
            {"grid_row": row, "grid_column": column, "name": name}
            for (row, column), name in sorted(NAMED_RETAINERS.items())
        ],
    }
