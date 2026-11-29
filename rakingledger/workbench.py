"""Embossed square-boss grinding workbench.

This module turns opposed raking-light photographs of an embossed test plate
into an exact-cover grinding order for a three-foot equal-stroke grinding head,
and then verifies a trial grind against the same fixed reading points.

The plate is described as a grid of square cells.  A boss occupies the centre of
each cell.  The grinding head locks to a cell centre with one of four compass
orientations; its three feet land on the three corners of that cell that form a
right triangle, leaving the fourth (empty) corner untouched.  One pass therefore
grinds exactly the three bosses at those corner cells, and any boss covered by
two passes would be ground low twice -- so a valid order is an exact cover.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .colour import rgb_luma
from .lighting import light_position
from .values import InputError, integer, rounded, value_range

#: Compass orientation name -> the single cell corner that is left empty.
#: Corner order is (row offset, column offset) with row/column measured from the
#: top-left, so "top-left" is (0, 0), "bottom-right" is (1, 1), and so on.
EMPTY_CORNER = {
    "feet-top-right": (0, 1),
    "feet-bottom-right": (1, 1),
    "feet-bottom-left": (1, 0),
    "feet-top-left": (0, 0),
}
CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))
ORIENTATIONS = tuple(EMPTY_CORNER)
STATES = ("high", "flat", "unmeasured", "retainer")


class WorkbenchError(InputError):
    """A grinding-planner request is internally inconsistent."""


@dataclass(frozen=True)
class Grid:
    rows: int
    columns: int
    pitch_px: float
    origin_x: float
    origin_y: float
    read_x_px: float
    read_y_px: float
    read_w_px: float
    read_h_px: float

    @property
    def cells(self):
        return [(r, c) for r in range(self.rows) for c in range(self.columns)]


# --------------------------------------------------------------------------- #
# Parameter and geometry handling
# --------------------------------------------------------------------------- #

def read_grid(params):
    rows = integer(params.get("grid_rows", 6), "Boss grid rows", 1, 64)
    columns = integer(params.get("grid_columns", 6), "Boss grid columns", 1, 64)
    if rows * columns > 1600:
        raise WorkbenchError("Use at most 1600 boss cells in one grinding order.")
    pitch = value_range(params.get("cell_pitch_px", 40), "Cell pitch (px)", 4, 1000)
    origin_x = value_range(params.get("origin_x", 0), "Grid origin column (px)", -1000, 100000)
    origin_y = value_range(params.get("origin_y", 0), "Grid origin row (px)", -10000, 100000)
    read_x = value_range(params.get("read_offset_x_px", 8), "Reading point horizontal offset (px)", -500, 500)
    read_y = value_range(params.get("read_offset_y_px", 0), "Reading point vertical offset (px)", -500, 500)
    read_w = value_range(params.get("read_window_px", 9), "Reading window size (px)", 1, 200)
    read_h = value_range(params.get("read_window_height_px", read_w), "Reading window height (px)", 1, 200)
    return Grid(rows, columns, pitch, origin_x, origin_y, read_x, read_y, read_w, read_h)


def cell_centre(grid, row, column):
    """Image (x, y) of a cell centre, i.e. the boss position."""
    x = grid.origin_x + (column + 0.5) * grid.pitch_px
    y = grid.origin_y + (row + 0.5) * grid.pitch_px
    return x, y


def reading_window(grid, row, column, shape):
    """Integer pixel slice of the fixed reading point on the right bevel."""
    cx, cy = cell_centre(grid, row, column)
    px = cx + grid.read_x_px
    py = cy + grid.read_y_px
    half_w, half_h = grid.read_w_px / 2.0, grid.read_h_px / 2.0
    left = int(np.floor(px - half_w + 0.5))
    top = int(np.floor(py - half_h + 0.5))
    width = max(1, int(np.round(grid.read_w_px)))
    height = max(1, int(np.round(grid.read_h_px)))
    right, bottom = left + width, top + height
    height_px, width_px = shape
    if left < 0 or top < 0 or right > width_px or bottom > height_px:
        return None
    return slice(top, bottom), slice(left, right)


def pass_feet(row, column, orientation):
    """The three (grid row, grid column) boss cells ground by one locked pass."""
    empty = EMPTY_CORNER[orientation]
    return tuple(
        (row + dr, column + dc) for (dr, dc) in CORNERS if (dr, dc) != empty
    )


def pass_corners(row, column):
    """All four (row, column) cell corners that a head could be locked over."""
    return tuple((row + dr, column + dc) for (dr, dc) in CORNERS)


# --------------------------------------------------------------------------- #
# Opposed-light reading
# --------------------------------------------------------------------------- #

def frame_lighting(frame):
    azimuth, elevation, _ = light_position(frame.metadata)
    intensity = rgb_luma(frame.rgb)
    return {
        "name": frame.metadata.name,
        "azimuth_degrees": rounded(azimuth, 3),
        "elevation_degrees": rounded(elevation, 3),
        "frame_pixels": int(frame.valid.size),
        "supported_pixels": int(frame.valid.sum()),
        "median_luminance": rounded(float(np.nanmedian(np.where(frame.valid, intensity, np.nan))), 5),
        "mean_luminance": rounded(float(np.nanmean(np.where(frame.valid, intensity, np.nan))), 5),
    }


def _opposed_views(left, right):
    first = frame_lighting(left)
    second = frame_lighting(right)
    angle = abs((first["azimuth_degrees"] - second["azimuth_degrees"] + 180) % 360 - 180)
    if abs(angle - 180) > 5 or abs(first["elevation_degrees"] - second["elevation_degrees"]) > 3:
        raise WorkbenchError("Use opposing lamp azimuths within five degrees and matched elevation.")
    if left.shape != right.shape:
        raise WorkbenchError("The left and right raking photographs must share the same grid.")
    return first, second


def _window_response(left, right, window):
    if window is None:
        return None
    valid = left.valid[window] & right.valid[window]
    requested = int(np.size(valid))
    if not requested:
        return None
    coverage = int(valid.sum()) / requested
    if not np.any(valid):
        return {"response": None, "coverage": rounded(coverage, 4), "measured_pixels": 0, "requested_pixels": requested}
    left_luma = rgb_luma(left.rgb)[window][valid]
    right_luma = rgb_luma(right.rgb)[window][valid]
    response = float(np.median((left_luma - right_luma) / (left_luma + right_luma + 1e-12)))
    return {
        "response": rounded(response, 5),
        "coverage": rounded(coverage, 4),
        "measured_pixels": int(valid.sum()),
        "requested_pixels": requested,
    }


def read_bosses(grid, left, right, params):
    """Read every fixed boss point and classify it from the positive gate."""
    _opposed_views(left, right)
    cutoff = value_range(params.get("minimum_response", 0.11), "Positive response gate", 0.01, 0.85)
    minimum_coverage = value_range(params.get("minimum_read_coverage", 0.8), "Reading coverage", 0.05, 1.0)
    retainer_names = _retainer_names(params, grid)
    readings = {}
    for row, column in grid.cells:
        window = reading_window(grid, row, column, left.shape)
        measured = _window_response(left, right, window)
        if measured is None or measured["response"] is None or measured["coverage"] < minimum_coverage:
            state = "unmeasured"
            response = None if measured is None else measured["response"]
        else:
            response = measured["response"]
            state = "high" if response >= cutoff else "flat"
        readings[(row, column)] = {
            "grid_row": row,
            "grid_column": column,
            "state": state,
            "response": response,
            "coverage": None if measured is None else measured["coverage"],
            "measured_pixels": 0 if measured is None else measured["measured_pixels"],
            "requested_pixels": 0 if measured is None else measured["requested_pixels"],
            "retainer_name": retainer_names.get((row, column)),
        }
    return readings, cutoff


def _retainer_names(params, grid):
    raw = params.get("retainers", [])
    if not isinstance(raw, list):
        raise WorkbenchError("Named retainer bosses must be a list.")
    names = {}
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            raise WorkbenchError("Each retainer needs a grid row, column and name.")
        row = integer(item.get("grid_row"), "Retainer grid row", 0, grid.rows - 1)
        column = integer(item.get("grid_column"), "Retainer grid column", 0, grid.columns - 1)
        name = str(item.get("name", "")).strip()
        if not name or len(name) > 60:
            raise WorkbenchError("Each named retainer needs a name of up to 60 characters.")
        key = (row, column)
        if key in seen:
            raise WorkbenchError(f"Retainer boss ({row}, {column}) is named more than once.")
        seen.add(key)
        names[key] = name
    return names


# --------------------------------------------------------------------------- #
# Exact-cover grinding order
# --------------------------------------------------------------------------- #

def candidate_passes(grid, readings):
    """Every legal head placement whose three feet are all high bosses."""
    high = {cell for cell, item in readings.items() if item["state"] == "high"}
    passes = []
    for row in range(grid.rows - 1):
        for column in range(grid.columns - 1):
            for orientation in ORIENTATIONS:
                feet = pass_feet(row, column, orientation)
                if all(foot in high for foot in feet):
                    passes.append({
                        "grid_row": row,
                        "grid_column": column,
                        "orientation": orientation,
                        "empty_corner": list(EMPTY_CORNER[orientation]),
                        "feet": [list(foot) for foot in feet],
                    })
    return passes


# Safety bound so an adversarial or densely infeasible layout cannot hang the
# request.  Feasible production plates (a few dozen bosses) resolve in a handful
# of steps; this only triggers on pathological exhaustive searches.
ALGORITHM_X_STEPS = 60_000


def algorithm_x(target_cells, options):
    """Exact cover via Algorithm X with a minimum-remaining-values column.

    ``options`` maps an option id to the frozenset of cells it covers.  Every
    option must be a subset of ``target_cells``.  Returns the list of option ids
    that partition ``target_cells`` exactly once, or ``None`` if impossible.

    The cover/uncover bookkeeping mirrors Dancing Links on plain Python sets:
    choosing an option removes its cells and every overlapping option, recording
    exactly the removed memberships so a failed branch restores the prior state.
    """
    remaining = set(target_cells)
    options_of = {cell: set() for cell in target_cells}
    cells_of = dict(options)
    for option_id, cells in options.items():
        for cell in cells:
            options_of[cell].add(option_id)
    steps = 0

    def search():
        nonlocal steps
        if not remaining:
            return []
        steps += 1
        if steps > ALGORITHM_X_STEPS:
            raise WorkbenchError("The grinding layout is too large to search in one request; reduce the grid.")
        pivot = min(remaining, key=lambda cell: len(options_of[cell]))
        for option_id in sorted(options_of[pivot]):
            covered = cells_of[option_id]
            removed_cells = set(covered)
            removed_links = []
            for cell in covered:
                for other in options_of[cell]:
                    for shared in cells_of[other]:
                        if shared != cell and shared in remaining and option_id != other:
                            options_of[shared].discard(other)
                            removed_links.append((shared, other))
            for cell in covered:
                remaining.remove(cell)
            result = search()
            remaining.update(removed_cells)
            for cell, other in removed_links:
                options_of[cell].add(other)
            if result is not None:
                return [option_id] + result
        return None

    if any(not options_of[cell] for cell in target_cells):
        return None
    return search()


def exact_cover(grid, readings):
    """Return an exact cover of the high bosses, sacrificing as few retainers as possible.

    A valid order is an exact cover: every high boss appears in exactly one pass,
    and no flat or unmeasured boss is ever touched (candidate passes only contain
    high bosses).

    Named retainer bosses are high bosses that should stay original.  The search
    first tries to cover every *non-retainer* high boss while protecting every
    named retainer.  When that cannot cover the whole high set, retainers are
    relaxed in increasing order of how many originals are lost, and the first
    solution that exactly covers all high bosses is returned together with the
    retainer cells whose originals would be lost.  If no exact cover exists even
    after allowing retainers to be ground, ``(None, ())`` is returned and no
    order is issued.
    """
    high = frozenset(cell for cell, item in readings.items() if item["state"] == "high")
    named = frozenset(cell for cell in high if readings[cell]["retainer_name"])
    passes = candidate_passes(grid, readings)
    pass_cells = {
        index: frozenset(tuple(foot) for foot in item["feet"])
        for index, item in enumerate(passes)
    }

    def cover_with(protected):
        # Drop any pass touching a protected retainer, then exactly cover the
        # remaining high bosses using the surviving L-triangle options.
        targets = high - protected
        options = {
            index: cells for index, cells in pass_cells.items()
            if not (cells & protected) and cells <= targets
        }
        chosen = algorithm_x(targets, options)
        if chosen is None:
            return None
        for index in chosen:
            if pass_cells[index] & protected:
                return None
        return chosen

    ordered_named = sorted(named, key=lambda cell: (readings[cell]["retainer_name"], cell))

    # Level 0: keep every named retainer original and cover all other high bosses.
    chosen = cover_with(named)
    if chosen is not None:
        return [passes[idx] for idx in chosen], ()

    # Levels 1..N: give up the fewest retainers that still permits a full exact
    # cover of every high boss (including the sacrificed retainers themselves).
    for sacrifice_count in range(1, len(ordered_named) + 1):
        best = None
        best_lost = None
        for sacrificed in combinations(ordered_named, sacrifice_count):
            protected = named - frozenset(sacrificed)
            candidate = cover_with(protected)
            if candidate is None:
                continue
            # cover_with already guarantees an exact cover of every high boss
            # except the protected retainers, and that no pass touches a protected
            # cell.  Choose the lexicographically first name set on ties.
            if best is None or tuple(readings[c]["retainer_name"] for c in sacrificed) < tuple(
                readings[c]["retainer_name"] for c in best_lost
            ):
                best = candidate
                best_lost = sacrificed
        if best is not None:
            return [passes[idx] for idx in best], tuple(best_lost)
    return None, ()


def plan_order(grid, readings, params):
    high = [cell for cell, item in readings.items() if item["state"] == "high"]
    flat = [cell for cell, item in readings.items() if item["state"] == "flat"]
    missing = [cell for cell, item in readings.items() if item["state"] == "unmeasured"]
    retainer_high = [cell for cell in high if readings[cell]["retainer_name"]]
    order, lost = exact_cover(grid, readings)
    feasible = order is not None
    covered = set()
    protected = frozenset(cell for cell in retainer_high if cell not in lost)
    if feasible:
        for item in order:
            for foot in item["feet"]:
                covered.add(tuple(foot))
        # Defensive invariant: a valid order must never touch a boss twice, never
        # reach a flat/unmeasured cell, never grind a protected retainer, and must
        # exactly cover every high boss that is not kept as a retainer original.
        ground_count = sum(len(item["feet"]) for item in order)
        must_cover = frozenset(high) - protected
        if ground_count != len(covered):
            feasible = False
        if any(cell not in high for cell in covered):
            feasible = False
        if protected & covered:
            feasible = False
        if covered != set(must_cover):
            feasible = False
    lost_names = [readings[cell]["retainer_name"] for cell in lost]
    retained = [
        readings[cell]["retainer_name"] for cell in retainer_high if cell not in lost
    ]
    return {
        "feasible": bool(feasible),
        "passes": order if feasible else [],
        "high_bosses": [list(cell) for cell in high],
        "flat_bosses": [list(cell) for cell in flat],
        "unmeasured_bosses": [list(cell) for cell in missing],
        "retainer_bosses": [
            {"grid_row": r, "grid_column": c, "name": readings[(r, c)]["retainer_name"]}
            for r, c in retainer_high
        ],
        "retained_names": retained,
        "lost_retainer_names": lost_names,
        "lost_retainer_cells": [list(cell) for cell in lost],
    }


# --------------------------------------------------------------------------- #
# Saved-result planes and verification
# --------------------------------------------------------------------------- #

def plan_planes(grid, readings, plan, shape):
    """Image-sized evidence planes; ``shape`` matches the source raking frames."""
    shape = tuple(int(dim) for dim in shape)
    main = np.full(shape, np.nan, dtype=np.float32)
    support = np.zeros(shape, dtype=bool)
    high_mask = np.zeros(shape, dtype=bool)
    flat_mask = np.zeros(shape, dtype=bool)
    unmeasured_mask = np.zeros(shape, dtype=bool)
    retainer_mask = np.zeros(shape, dtype=bool)
    ground_mask = np.zeros(shape, dtype=bool)
    target = {
        "high": high_mask, "flat": flat_mask, "unmeasured": unmeasured_mask,
    }
    radius = max(1, int(round(grid.pitch_px * 0.32)))
    for (row, column), item in readings.items():
        cx, cy = cell_centre(grid, row, column)
        x, y = int(round(cx)), int(round(cy))
        yy, xx = np.ogrid[: shape[0], : shape[1]]
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        if item["state"] != "unmeasured":
            main[disk] = item["response"]
            support[disk] = True
        target[item["state"]][disk] = item["state"] in target
        if item["retainer_name"]:
            retainer_mask[disk] = True
    if plan["feasible"]:
        for item in plan["passes"]:
            for row, column in item["feet"]:
                cx, cy = cell_centre(grid, row, column)
                x, y = int(round(cx)), int(round(cy))
                yy, xx = np.ogrid[: shape[0], : shape[1]]
                ground_mask[(xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2] = True
    return {
        "main": main, "support": support, "warm": high_mask, "cold": flat_mask,
        "uncertain": unmeasured_mask, "selection": retainer_mask, "path": ground_mask,
    }


def verify_trial(grid, before_readings, plan, left_after, right_after, params):
    """Check a trial grind at the same fixed points against response bands."""
    _opposed_views(left_after, right_after)
    flat_band_low = value_range(params.get("flat_band_low", -0.08), "Flat response band low", -0.9, 0.9)
    flat_band_high = value_range(params.get("flat_band_high", 0.08), "Flat response band high", -0.9, 0.95)
    if flat_band_high <= flat_band_low:
        raise WorkbenchError("The flat response band high limit must exceed its low limit.")
    gate = value_range(params.get("minimum_response", 0.11), "Original positive response gate", 0.01, 0.85)
    minimum_coverage = value_range(params.get("minimum_read_coverage", 0.8), "Reading coverage", 0.05, 1.0)
    if not plan["feasible"]:
        raise WorkbenchError("The referenced grinding order was never issued, so it cannot be verified.")

    intended = set()
    for item in plan["passes"]:
        for foot in item["feet"]:
            intended.add(tuple(foot))

    rows = []
    buckets = {
        "ground_ok": [], "retained_ok": [], "misground": [],
        "missed": [], "unreadable": [],
    }
    for (row, column), before in before_readings.items():
        window = reading_window(grid, row, column, left_after.shape)
        measured = _window_response(left_after, right_after, window)
        after_response = None if measured is None else measured["response"]
        after_coverage = None if measured is None else measured["coverage"]
        readable = (
            measured is not None and after_response is not None
            and after_coverage is not None and after_coverage >= minimum_coverage
        )
        was_high = before["state"] == "high"
        was_ground = (row, column) in intended
        entry = {
            "grid_row": row,
            "grid_column": column,
            "before_state": before["state"],
            "before_response": before["response"],
            "after_response": after_response,
            "after_coverage": after_coverage,
            "retainer_name": before["retainer_name"],
            "scheduled_to_grind": was_ground,
        }
        if not readable:
            verdict = "unreadable"
        elif not was_high:
            # Flat bosses and missing originals must never have been touched.
            if was_ground:
                verdict = "misground"
                entry["reason"] = "A boss that was already flat or had no original reading was ground."
            else:
                verdict = "retained_ok"
                entry["reason"] = "Left untouched as required."
        elif was_ground:
            if flat_band_low <= after_response <= flat_band_high:
                verdict = "ground_ok"
                entry["reason"] = "Ground boss now reads inside the flat response band."
            else:
                verdict = "misground"
                entry["reason"] = "Ground boss still reads outside the flat response band."
        else:
            # A high boss not in the order: a named retainer kept original, or a miss.
            if after_response >= gate:
                verdict = "retained_ok"
                entry["reason"] = "Unground high boss still reaches the original positive gate."
            else:
                verdict = "missed"
                entry["reason"] = "A high boss left unground no longer reaches the positive gate."
        entry["verdict"] = verdict
        buckets[verdict].append([row, column])
        rows.append(entry)

    issues = {
        "misground": buckets["misground"],
        "missed": buckets["missed"],
        "unreadable": buckets["unreadable"],
    }
    clean = not any(issues.values())
    return {
        "clean": bool(clean),
        "flat_band": [rounded(flat_band_low, 4), rounded(flat_band_high, 4)],
        "positive_gate": rounded(gate, 4),
        "verdicts": buckets,
        "bosses": rows,
        "frame_lighting": [frame_lighting(left_after), frame_lighting(right_after)],
    }, issues
