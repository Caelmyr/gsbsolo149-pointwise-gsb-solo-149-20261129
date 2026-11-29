"""Application services for the embossed-boss grinding workbench.

These functions bind the pure geometry in :mod:`rakingledger.workbench` to the
persistent survey store: they load the opposed raking-light captures, build the
fixed reading points, issue an exact-cover grinding order as a saved finding
(only when the whole plate can be covered), and verify a later trial grind at
the same points.
"""

from . import workbench as wb
from .operations import compare_planes
from .store import hash_data, json_text
from .values import InputError, mapping, record_id, sequence
import numpy as np


def _captures(store, workspace_id, raw_ids, label, count):
    ids = [record_id(item, label) for item in sequence(raw_ids, label, count, count)]
    if len(set(ids)) != len(ids):
        raise InputError(f"Choose two different captures for the {label} pair.")
    handles = [store.find_capture(key, workspace_id) for key in ids]
    frames = [store.load_frame(handle) for handle in handles]
    return ids, handles, frames


def _frame_card(frame):
    card = wb.frame_lighting(frame)
    card["mm_per_pixel"] = frame.metadata.mm_per_pixel
    card["synthetic"] = bool(frame.metadata.synthetic)
    return card


def build_plan(store, workspace_id, payload):
    """Read the bosses and compute the grinding order without saving it."""
    data = mapping(payload, "Grinding order request")
    ids, handles, (left, right) = _captures(
        store, workspace_id, data.get("captures"), "Opposed raking-light captures", 2
    )
    grid = wb.read_grid(data.get("params", {}))
    params = mapping(data.get("params", {}), "Grinding parameters")
    readings, gate = wb.read_bosses(grid, left, right, params)
    plan = wb.plan_order(grid, readings, params)
    stats = _plan_statistics(grid, readings, plan, gate)
    report = {
        "title": "Three-foot grinding order",
        "unit": "boss cells",
        "decision": {
            "usable": bool(plan["feasible"]),
            "reason": (
                "The full plate of high bosses admits an exact-cover grinding order."
                if plan["feasible"]
                else "The high bosses cannot be covered without overlap or an unmeasured/flat cell; no order is issued."
            ),
        },
        "statistics": stats,
        "grid": {
            "rows": grid.rows, "columns": grid.columns, "pitch_px": grid.pitch_px,
            "origin_x": grid.origin_x, "origin_y": grid.origin_y,
            "read_offset_x_px": grid.read_x_px, "read_offset_y_px": grid.read_y_px,
            "read_window_px": grid.read_w_px, "read_window_height_px": grid.read_h_px,
        },
        "positive_gate": gate,
        "frame_lighting": [_frame_card(left), _frame_card(right)],
        "plan": plan,
        "bosses": [readings[cell] for cell in grid.cells],
        "legend": (
            "Each pass locks the three-foot head to a cell centre and grinds the three "
            "bosses at the named triangle; the empty corner is recorded. Bosses already "
            "flat or lacking an original reading are never scheduled, and no boss is ground twice."
        ),
    }
    arrays = wb.plan_planes(grid, readings, plan, left.shape)
    return handles, params, report, arrays, grid, readings, plan


def _plan_statistics(grid, readings, plan, gate):
    counts = {"high": 0, "flat": 0, "unmeasured": 0}
    for item in readings.values():
        counts[item["state"]] += 1
    return {
        "grid_rows": grid.rows,
        "grid_columns": grid.columns,
        "boss_cells": grid.rows * grid.columns,
        "high_bosses": counts["high"],
        "flat_bosses": counts["flat"],
        "unmeasured_bosses": counts["unmeasured"],
        "named_retainers": len(plan["retainer_bosses"]),
        "retained_originals": len(plan["retained_names"]),
        "lost_originals": len(plan["lost_retainer_names"]),
        "grinding_passes": len(plan["passes"]),
        "order_feasible": bool(plan["feasible"]),
        "positive_response_gate": gate,
    }


def issue_order(store, workspace_id, payload):
    """Persist the order as a finding, refusing when the plate cannot be covered."""
    handles, params, report, arrays, grid, readings, plan = build_plan(store, workspace_id, payload)
    if not plan["feasible"]:
        raise InputError(
            "No grinding order was issued: the high bosses cannot be exactly covered with the "
            "three-foot head without overlapping a boss or touching a flat/unmeasured cell."
        )
    result = store.create_result(workspace_id, "grind-plan", handles, params, report, arrays)
    return result, report


def verify_order(store, workspace_id, payload):
    """Verify a saved order against a new pair of same-grid raking photographs."""
    data = mapping(payload, "Trial grind verification")
    result_id = record_id(data.get("result_id"), "grinding order")
    result = store.find_result(result_id)
    if result.workspace_id != workspace_id:
        raise InputError("The selected grinding order belongs to a different survey.")
    if result.operation != "grind-plan":
        raise InputError("Select a saved three-foot grinding order to verify.")
    handles_before = store.verify_result_sources(result)
    if len(handles_before) != 2:
        raise InputError("The saved grinding order does not reference its original light pair.")
    saved_grid = result.report["grid"]
    grid = wb.Grid(
        saved_grid["rows"], saved_grid["columns"], saved_grid["pitch_px"],
        saved_grid["origin_x"], saved_grid["origin_y"],
        saved_grid["read_offset_x_px"], saved_grid["read_offset_y_px"],
        saved_grid["read_window_px"], saved_grid["read_window_height_px"],
    )
    # Re-read the original pair at the fixed points so the check is independently reproducible.
    left_before, right_before = (store.load_frame(handle) for handle in handles_before)
    params = dict(result.params)
    readings, gate = wb.read_bosses(grid, left_before, right_before, params)
    plan = result.report["plan"]

    after_ids, after_handles, after_frames = _captures(
        store, workspace_id, data.get("captures"), "Trial raking-light captures", 2
    )
    left_after, right_after = after_frames
    if left_after.shape != left_before.shape or right_after.shape != right_before.shape:
        raise InputError("The trial photographs must use the same image grid as the original pair.")
    verify_params = dict(params)
    for key in ("flat_band_low", "flat_band_high"):
        if key in data:
            verify_params[key] = data[key]
    verification, issues = wb.verify_trial(
        grid, readings, plan, left_after, right_after, verify_params
    )

    # Bind the trial evidence to the new captures and record the full verdict.
    report = {
        "title": "Trial grind verification",
        "unit": "boss cells",
        "decision": {
            "usable": bool(verification["clean"]),
            "reason": (
                "Every scheduled boss reads flat and every retained original still passes the gate."
                if verification["clean"]
                else "The trial grind shows misground, missed or unreadable bosses; the order cannot be verified."
            ),
        },
        "statistics": {
            "ground_ok": len(verification["verdicts"]["ground_ok"]),
            "retained_ok": len(verification["verdicts"]["retained_ok"]),
            "misground": len(issues["misground"]),
            "missed": len(issues["missed"]),
            "unreadable": len(issues["unreadable"]),
            "verification_clean": bool(verification["clean"]),
            "flat_band_low": verification["flat_band"][0],
            "flat_band_high": verification["flat_band"][1],
            "positive_gate": verification["positive_gate"],
        },
        "grid": result.report["grid"],
        "order_result_id": result.id,
        "order_fingerprint": result.fingerprint,
        "issues": issues,
        "verdicts": verification["verdicts"],
        "bosses": verification["bosses"],
        "frame_lighting": verification["frame_lighting"],
        "legend": (
            "Misground (a flat/unmeasured boss touched, or a ground boss still outside the flat band), "
            "missed (a high boss left unground that lost the positive gate) and unreadable bosses are listed separately."
        ),
    }
    arrays = _verification_planes(grid, readings, verification, left_after.shape)
    saved = store.create_result(workspace_id, "grind-verify", after_handles, verify_params, report, arrays)
    return saved, report


def _verification_planes(grid, readings, verification, shape):
    shape = tuple(int(dim) for dim in shape)
    main = np.full(shape, np.nan, dtype=np.float32)
    support = np.zeros(shape, dtype=bool)
    misground = np.zeros(shape, dtype=bool)
    missed = np.zeros(shape, dtype=bool)
    unreadable = np.zeros(shape, dtype=bool)
    good = np.zeros(shape, dtype=bool)
    radius = max(1, int(round(grid.pitch_px * 0.32)))
    verdict_map = {
        (entry["grid_row"], entry["grid_column"]): entry["verdict"]
        for entry in verification["bosses"]
    }
    layer_for = {
        "misground": misground, "missed": missed, "unreadable": unreadable,
        "ground_ok": good, "retained_ok": good,
    }
    for (row, column), before in readings.items():
        cx, cy = wb.cell_centre(grid, row, column)
        x, y = int(round(cx)), int(round(cy))
        yy, xx = np.ogrid[: shape[0], : shape[1]]
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        verdict = verdict_map[(row, column)]
        layer_for[verdict][disk] = True
        if verdict != "unreadable":
            after = next(
                entry["after_response"] for entry in verification["bosses"]
                if entry["grid_row"] == row and entry["grid_column"] == column
            )
            if after is not None:
                main[disk] = after
                support[disk] = True
        else:
            unreadable[disk] = True
    return {
        "main": main, "support": support, "unusual": misground, "warm": missed,
        "uncertain": unreadable, "path": good,
    }


def reproduce_workbench(store, result):
    """Independently rerun a grinding finding from its bound source captures."""
    handles = store.verify_result_sources(result)
    if result.operation == "grind-plan":
        _, _, report, arrays, _, _, _ = build_plan(
            store, result.workspace_id,
            {"captures": [handle.id for handle in handles], "params": result.params},
        )
    elif result.operation == "grind-verify":
        # Recompute from the saved order and the bound trial captures.
        order = store.find_result(result.report["order_result_id"])
        frames = [store.load_frame(handle) for handle in handles]
        saved_grid = order.report["grid"]
        grid = wb.Grid(
            saved_grid["rows"], saved_grid["columns"], saved_grid["pitch_px"],
            saved_grid["origin_x"], saved_grid["origin_y"],
            saved_grid["read_offset_x_px"], saved_grid["read_offset_y_px"],
            saved_grid["read_window_px"], saved_grid["read_window_height_px"],
        )
        before_handles = store.verify_result_sources(order)
        before_frames = [store.load_frame(handle) for handle in before_handles]
        readings, _ = wb.read_bosses(grid, before_frames[0], before_frames[1], order.params)
        verification, _ = wb.verify_trial(
            grid, readings, order.report["plan"], frames[0], frames[1], result.params
        )
        arrays = _verification_planes(grid, readings, verification, frames[0].shape)
        report = result.report
    else:  # pragma: no cover - guarded by the caller
        raise InputError("This finding is not a grinding workbench result.")

    expected = store.load_result_arrays(result)
    normalized = {
        key: np.asarray(value, dtype=expected[key].dtype) if key in expected else value
        for key, value in arrays.items()
    }
    files = compare_planes(expected, normalized)
    same_report = json_text(report) == json_text(result.report)
    return {
        "match": same_report and all(plane["match"] for plane in files),
        "report_match": same_report,
        "current_report_hash": hash_data(json_text(report).encode()),
        "stored_report_hash": hash_data(json_text(result.report).encode()),
        "compared_planes": files,
    }
