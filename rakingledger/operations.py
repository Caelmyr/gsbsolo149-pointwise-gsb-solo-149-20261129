"""Workbench operation metadata, dispatch and numerical reproduction."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import colour, colour_change, cover, contours, inlets, lighting, lineaments, mosaic, patch_grid, native_check, objects, optical_quality, profiles, quality, reflectance, registration, render, routes, scale, surfaces, texture, transects
from .store import hash_data, json_text
from .values import InputError, mapping, record_id, sequence


@dataclass(frozen=True)
class Operation:
    title: str
    group: str
    minimum: int
    maximum: int
    drawing: str
    handler: object
    defaults: dict
    layer: str | None
    unit: str

    def public(self):
        return {
            "title": self.title, "group": self.group, "minimum": self.minimum,
            "maximum": self.maximum, "drawing": self.drawing, "defaults": self.defaults,
            "layer": self.layer, "unit": self.unit,
        }


TOOLS = OrderedDict([
    ("opposed-relief", Operation("Opposed-light relief response", "Raking light", 2, 2, "polygon", lighting.opposed_map,
                                 {"minimum_response":.11,"low_light":.035,"high_light":.94}, "warm", "signed relative response")),
    ("surface-normal", Operation("Surface normal estimate", "Raking light", 3, 10, "polygon", lighting.normal_map,
                                  {"minimum_views":3,"maximum_fit_rms":.035}, "selection", "degrees")),
    ("light-balance", Operation("Opposed-light balance card", "Raking light", 2, 2, "polygon", lighting.lighting_agreement,
                                 {"maximum_response":.08,"minimum_original":.87}, "unusual", "relative response")),
    ("axis-profile", Operation("Light-axis relief transect", "Tool mark profiles", 2, 2, "line", profiles.axis_profile,
                                {"spacing_mm":.016}, "path", "signed relative response")),
    ("face-point", Operation("Paired-light face point", "Tool mark profiles", 2, 2, "point", profiles.face_point,
                              {"radius":0,"minimum_support":.85,"face_threshold":.14}, "selection", "signed relative response")),
    ("face-islands", Operation("Directional face islands", "Tool mark profiles", 2, 2, "polygon", profiles.flange_areas,
                                {"minimum_component_px":7,"minimum_response":.12}, "warm", "signed relative response")),
    ("dark-pockets", Operation("Measured dark pockets", "Surface and patina", 1, 1, "polygon", surfaces.enclosed_dark_areas,
                                {"surface_limit":.18,"rim_level":.27,"minimum_pixels":4}, "selection", "linear luma")),
    ("patina-glare", Operation("Stable patina versus new glare", "Surface and patina", 2, 2, "polygon", surfaces.reflectance_split,
                                {"light_shift":.14,"chroma_tolerance":9}, "glint", "linear luma difference")),
    ("wear-margin", Operation("Native wear texture and margin", "Surface and patina", 1, 1, "polygon", surfaces.wear_margin,
                                {"deviation_radius":5,"minimum_deviation":.075,"edge_margin_mm":.04}, "selection", "linear luma departure")),
    ("transect", Operation("Cross-boundary profile", "Surface and patina", 1, 1, "line", transects.transect,
                          {"spacing_mm": .012, "half_width_mm": .024, "blue_patina_threshold": .02, "min_change": .019}, "edge", "relative cue")),
    ("boundary-compare", Operation("Compare boundary transects", "Surface and patina", 2, 2, "line", transects.boundary_difference,
                               {"second_shift_x":0,"second_shift_y":0,"blue_patina_threshold":.02,"half_width_mm":.024}, None, "relative cue")),
    ("channel", Operation("Patina patch continuity", "Surface and patina", 1, 1, "pair", inlets.check_channel,
                         {"blue_patina_threshold":.018}, "path", "relative cue")),
    ("basin", Operation("Connected blue patina regions", "Surface and patina", 1, 1, "polygon", inlets.classify_basins,
                       {"blue_patina_threshold":.025,"minimum_pixels":14}, "blue_patina", "relative cue")),
    ("section-point", Operation("Surface point check", "Surface and patina", 1, 1, "point", transects.section_pin,
                              {"radius":1,"threshold":.02}, None, "relative cue")),
    ("area", Operation("Surface area ledger", "Surface and patina", 1, 1, "polygon", cover.area_ledger,
                      {"warm_floor":.10,"blue_floor":.06,"minimum_cover":.75}, "warm_patina", "magenta cue")),
    ("classify", Operation("Material by reference colour", "Surface and patina", 1, 1, "polygon", cover.classify_cover,
                          {"distance_cutoff":5,"ambiguity":1.1}, "uncertain", "colour score")),
    ("support", Operation("Original coverage gaps", "Surface and patina", 1, 1, "polygon", cover.survey_gap,
                         {"reliable_margin_mm":.12}, "gaps", "mm")),
    ("patch", Operation("Colour patch readings", "Photometry", 1, 1, "polygon", colour.patch_colour,
                       {"maximum_chroma":10.5}, "unusual", "L*")),
    ("neutral", Operation("Neutral-panel balance", "Photometry", 1, 1, "polygon", colour.neutral_balance,
                         {"gain_limit":1.55}, "clipping", "L*")),
    ("exposure", Operation("Broad exposure consistency", "Photometry", 1, 1, "polygon", colour.exposure_falloff,
                          {"radius":12,"limit":.18}, "shade", "relative luma")),
    ("tone", Operation("Image tone clipping", "Photometry", 1, 1, "none", render.histogram_review,
                      {"palette":"relief","low":.06,"high":.55}, None, "linear luma")),
    ("glint", Operation("Specular glint", "Photometry", 1, 1, "polygon", reflectance.glint_map,
                       {"light_limit":.65,"departure":.17,"minimum_pixels":6}, "glint", "linear luma")),
    ("shadow", Operation("Shadow interpretation", "Photometry", 1, 1, "polygon", reflectance.shadows,
                        {"reference_radius":12,"shadow_ratio":.67,"blue_change":.19}, "shade", "relative luma")),
    ("hue", Operation("Local hue departure", "Photometry", 1, 1, "polygon", reflectance.glare_gradient,
                     {"radius":4.2,"minimum":.15}, "unusual", "degrees")),
    ("registration", Operation("Repeat surface registration", "Repeat examination", 2, 2, "none", registration.registration_report,
                               {"model":"translation","shift_x":0,"shift_y":0}, None, "linear luma")),
    ("light-compare", Operation("Paired image luminance", "Repeat examination", 2, 2, "polygon", registration.paired_light,
                               {"model":"translation","shift_x":0,"shift_y":0,"delta_light":.12}, "selection", "linear luma difference")),
    ("overlay", Operation("Optical layer overlay", "Repeat examination", 2, 2, "none", registration.overlay_payload,
                         {"shift_x":0,"shift_y":0,"weight":.5}, None, "linear luma")),
    ("lab-pair", Operation("Matched photo colour change", "Repeat examination", 2, 2, "polygon", colour_change.matched_lab,
                          {"model":"translation","shift_x":0,"shift_y":0,"minimum_delta":8}, "unusual", "ΔE Lab")),
    ("overlap", Operation("Adjacent fragment overlap", "Repeat examination", 2, 9, "none", mosaic.assemble_survey,
                         {"max_conflict":.12,"feather_px":10}, "uncertain", "linear luma")),
    ("texture", Operation("Surface microtexture", "Surface detail", 1, 1, "polygon", texture.surface_roughness,
                         {"radius":2.4,"rough_limit":.04}, "ripple", "local luma departure")),
    ("direction", Operation("Printed structure direction", "Surface detail", 1, 1, "polygon", texture.surface_direction,
                           {"confidence":.61,"radius":4.5}, "ripple", "degrees")),
    ("spectrum", Operation("Surface spacing spectrum", "Surface detail", 1, 1, "polygon", texture.ripple_spectrum,
                          {"minimum_cycle_pixels":4,"maximum_cycle_pixels":50}, "selection", "linear luma")),
    ("edge-density", Operation("Image edge density", "Surface detail", 1, 1, "polygon", texture.edge_density,
                              {"radius":2.5,"threshold":.07}, "edge", "local luma gradient")),
    ("scale", Operation("Surface scale cross-check", "Scale", 1, 1, "none", scale.scale_crosscheck,
                       {"min_coverage":.88,"relative_tolerance":.055}, "path", "linear luma")),
    ("known-area", Operation("Known-area calibration check", "Scale", 1, 1, "polygon", scale.polygon_scale,
                            {"reference_area_mm2":.55,"minimum_coverage":.75}, "selection", "linear luma")),
    ("distance", Operation("Measured section distance", "Scale", 1, 1, "line", scale.distance_read,
                          {"spacing_mm":.012}, None, "linear luma")),
    ("objects", Operation("Measured footprint shapes", "Surface and patina", 1, 1, "polygon", objects.outlines,
                          {"descriptor":"blue_patina","threshold":.041,"min_pixels":12}, "selection", "relative cue")),
    ("margin", Operation("Footprint inner support", "Surface and patina", 1, 1, "polygon", objects.footprint_core,
                         {"descriptor":"blue_patina","margin_mm":.048}, "selection", "mm")),
    ("cover-grid", Operation("Surface-square cover", "Surface and patina", 1, 1, "polygon", patch_grid.cover_grid,
                             {"spacing_mm":.16,"minimum_support":.73}, "blue_patina", "fraction")),
    ("square-colour", Operation("Surface-square colour agreement", "Surface and patina", 1, 1, "polygon", patch_grid.patch_consistency,
                               {"spacing_mm":.16,"departure":12}, "unusual", "Lab distance")),
    ("edges", Operation("Connected image edges", "Surface detail", 1, 1, "polygon", lineaments.measured_edge_network,
                        {"strong_edge":.082,"near_edge":.026,"smoothing":1.2}, "edge", "luma gradient")),
    ("landmarks", Operation("Surface landmark density", "Surface detail", 1, 1, "polygon", lineaments.survey_distinctness,
                            {"footprint_px":9,"strong":.05}, "selection", "gradient interaction")),
    ("flatness", Operation("Flat target consistency", "Photometry", 1, 1, "polygon", quality.flatness_grid,
                          {"cell_px":24,"maximum_deviation":.09}, "uncertain", "linear luma")),
    ("focus", Operation("Optical focus field", "Photometry", 1, 1, "polygon", quality.focus_grid,
                       {"cell_px":32,"minimum_structure":.025}, "uncertain", "relative support")),
    ("edge-resolution", Operation("Optical edge resolution", "Photometry", 1, 1, "pair", optical_quality.inspect_edge,
                                  {"half_width_px":6.5,"minimum_contrast":.10}, "selection", "linear luma")),
    ("symmetry", Operation("Opposite-side contrast", "Photometry", 1, 1, "polygon", quality.symmetry_check,
                           {"delta_light":.065}, "uncertain", "linear luma")),
    ("contours", Operation("Luminance contour paths", "Surface detail", 1, 1, "polygon", contours.draw_contours,
                           {"smoothing":.85}, "path", "linear luma")),
    ("route", Operation("Continuous sample trace", "Surface and patina", 1, 1, "pair", routes.photo_route,
                       {"maximum_blue_patina_cue":.027,"minimum_clearance_mm":.028}, "path", "mm")),
    ("clearance", Operation("Boundary clearance profile", "Surface and patina", 1, 1, "pair", routes.line_of_sight,
                           {"min_clearance_mm":.024}, None, "mm")),
    ("transport", Operation("Portable photo fidelity", "Photometry", 1, 1, "none", native_check.transport,
                           {"delta_limit":.05}, "unusual", "Lab distance")),
    ("colour-variation", Operation("Local colour variability", "Photometry", 1, 1, "polygon", native_check.contextual_colour_spread,
                                  {"averaging":3.5,"limit":5}, "unusual", "Lab chroma")),
])


def known_operation(name):
    if not isinstance(name, str) or name not in TOOLS:
        raise InputError("Choose an available measurement operation.")
    return TOOLS[name]


# Operations owned by the grinding workbench rather than the generic measure
# dispatch.  Both bind exactly two opposed raking-light captures.
WORKBENCH_OPERATIONS = {"grind-plan": 2, "grind-verify": 2}


def operation_capture_limits(name):
    """Return (minimum, maximum) source captures for any saved operation."""
    if isinstance(name, str) and name in WORKBENCH_OPERATIONS:
        count = WORKBENCH_OPERATIONS[name]
        return count, count
    return known_operation(name).minimum, known_operation(name).maximum


def compute(store, workspace_id, operation, capture_ids, parameters):
    tool = known_operation(operation)
    frame_ids = [
        record_id(item, "capture")
        for item in sequence(capture_ids, "Selected captures", tool.minimum, tool.maximum)
    ]
    if len(set(frame_ids)) != len(frame_ids):
        raise InputError("Choose different captures for this comparison.")
    handles = [store.find_capture(key, workspace_id) for key in frame_ids]
    frames = [store.load_frame(handle) for handle in handles]
    options = dict(tool.defaults)
    options.update(mapping(parameters, "Measurement parameters"))
    if tool.maximum > 2:
        report, arrays = tool.handler(frames, options)
    else:
        report, arrays = tool.handler(*frames, options)
    if np.asarray(arrays["main"]).shape != frames[0].shape:
        raise RuntimeError("An operation returned a plane outside its reference coordinate grid.")
    report["unit"] = tool.unit
    report["default_layer"] = tool.layer
    source = [
        {"id": handle.id, "name": handle.measurement.name, "capture_time": handle.measurement.captured_at}
        for handle in handles
    ]
    report["captures"] = source
    return handles, options, report, arrays


def compare_planes(expected, current):
    features = []
    for name in sorted(set(expected) | set(current)):
        a = expected.get(name)
        b = current.get(name)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            features.append({"plane": name, "match": False, "reason": "Plane dimensions, data type or name changed."})
        elif np.array_equal(a, b, equal_nan=True):
            features.append({"plane": name, "match": True, "size": list(a.shape)})
        else:
            finite = np.isfinite(a) & np.isfinite(b)
            unequal_support = np.count_nonzero(np.isfinite(a) != np.isfinite(b))
            deviation = np.abs(a[finite].astype(float) - b[finite].astype(float))
            features.append(
                {
                    "plane": name, "match": False, "max_abs_change": float(deviation.max()) if len(deviation) else None,
                    "different_support": int(unequal_support), "size": list(a.shape),
                }
            )
    return features


def reproduce(store, result):
    store.verify_result_sources(result)
    expected = store.load_result_arrays(result)
    _, _, report, arrays = compute(store, result.workspace_id, result.operation, result.captures, result.params)
    normalized = {
        key: np.asarray(value, dtype=expected[key].dtype) if key in expected else value for key, value in arrays.items()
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
