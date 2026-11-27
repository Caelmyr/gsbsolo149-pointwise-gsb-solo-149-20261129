"""Enclosed depressions, surface wear and material-patina observations."""

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, find_objects, label

from .colour import local_average, luminance_from_frame, rgb_lab, rgb_saturation
from .cover import area_mm2, share
from .spatial import distance_to_invalid, read_polygon
from .values import InputError, integer, rounded, value_range


def enclosed_dark_areas(frame, params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    cutoff=value_range(params.get("surface_limit",.18),"Maximum luminance inside a dark pocket",.01,.7)
    rim_level=value_range(params.get("rim_level",cutoff+.09),"Minimum native rim luminance",cutoff+.01,.95)
    area_floor=integer(params.get("minimum_pixels",4),"Minimum connected dark pixels",1,30000)
    values,actual=luminance_from_frame(frame)
    measured=region&actual
    labels,count=label(measured&(values<=cutoff))
    areas=np.bincount(labels.ravel(),minlength=count+1)
    interior=binary_erosion(region)
    eligible=np.zeros_like(measured)
    unknown=region&~measured
    records=[]
    scale=frame.metadata.mm_per_pixel
    for key,(rows,columns) in enumerate(find_objects(labels),1):
        if areas[key]<area_floor:
            continue
        bounds=(slice(max(0,rows.start-1),min(frame.shape[0],rows.stop+1)),
                slice(max(0,columns.start-1),min(frame.shape[1],columns.stop+1)))
        member=labels[bounds]==key
        rim=binary_dilation(member)&~member
        complete=(interior[bounds][member].all() and rim.any() and measured[bounds][rim].all()
                  and (values[bounds][rim]>=rim_level).all())
        if not complete:
            unknown[bounds]|=member
            continue
        eligible[bounds]|=member
        y,x=np.nonzero(member)
        records.append({"centre":[rounded(x.mean()+bounds[1].start,4),rounded(y.mean()+bounds[0].start,4)],
                        "original_pixels":int(areas[key]),"area_mm2":rounded(area_mm2(areas[key],scale),6)})
    return {
        "title":"Measured dark pockets","annotation":outline.tolist(),
        "statistics":{"enclosed_dark_pockets":len(records),"original_area_px":int(measured.sum()),
                      "qualified_pocket_px":int(eligible.sum())},
        "pockets":records[:100],"legend":"A dark spot needs a fully supported brighter rim. Darkness by itself does not establish depression.",
    }, {"main":np.where(measured,values,np.nan),"support":measured,"selection":eligible,"uncertain":unknown}


def reflectance_split(first, second, params):
    outline,region=read_polygon(params.get("points"),first.shape)
    if first.shape!=second.shape or abs(first.metadata.mm_per_pixel/second.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use paired captures already aligned to the same metal surface grid.")
    brightness_shift=value_range(params.get("light_shift",.14),"Minimum increase in native lightness",.005,.75)
    stable=value_range(params.get("chroma_tolerance",9),"Maximum stable colour shift",.1,70)
    one,support1=luminance_from_frame(first)
    two,support2=luminance_from_frame(second)
    supported=region&support1&support2
    lab1=rgb_lab(first.rgb)
    lab2=rgb_lab(second.rgb)
    distance=np.linalg.norm(lab2[...,1:]-lab1[...,1:],axis=-1)
    reflectance=(two-one)
    glare=supported&(reflectance>=brightness_shift)&(rgb_saturation(second.rgb)<rgb_saturation(first.rgb))
    stable_patina=supported&~glare&(distance<=stable)
    return {
        "title":"Stable patina versus new glare","annotation":outline.tolist(),
        "statistics":{"paired_original_px":int(supported.sum()),"stable_colour_px":int(stable_patina.sum()),
                      "new_reflection_px":int(glare.sum()),"missing_original_px":int((region&~supported).sum())},
        "legend":"This separates stable measured chroma from newly brighter desaturated pixels. Stable colour is an optical observation.",
    }, {"main":np.where(supported,reflectance,np.nan),"support":supported,"glint":glare,"selection":stable_patina,
        "uncertain":region&~supported,"chroma_shift":np.where(supported,distance,np.nan)}


def wear_margin(frame, params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    scale=frame.metadata.mm_per_pixel
    neighbourhood=value_range(params.get("deviation_radius",5),"Local illumination radius in pixels",1,35)
    minimum=value_range(params.get("minimum_deviation",.075),"Minimum native brightness change",.005,.65)
    margin=value_range(params.get("edge_margin_mm",.04),"Edge clearance in millimetres",.0,30)
    luma,actual=luminance_from_frame(frame)
    smooth,credible=local_average(luma,actual,neighbourhood,.80)
    applies=region&actual&credible
    departure=luma-smooth
    evidence=applies&(np.abs(departure)>=minimum)
    clearance=distance_to_invalid(applies,scale)
    inside=evidence&(clearance>=margin)
    edge=evidence&~inside
    retained=inside.sum()
    return {
        "title":"Native wear texture and margin","annotation":outline.tolist(),
        "statistics":{"coverage":share(applies.sum(),region.sum()),"texture_indications":int(evidence.sum()),
                      "fully_interior_indications":int(retained),"near_source_edge":int(edge.sum()),
                      "interior_area_mm2":rounded(area_mm2(retained,scale),6)},
        "legend":"Original local brightness departures near missing source are kept separate from fully interior marks.",
    }, {"main":np.where(applies,departure,np.nan),"support":applies,"selection":inside,"uncertain":edge,
        "clearance_mm":np.where(applies,clearance,np.nan)}
