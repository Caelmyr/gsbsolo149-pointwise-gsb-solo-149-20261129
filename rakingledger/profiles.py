"""Native paired-light readings on the surface and along a measured lamp axis."""

import numpy as np
from scipy.ndimage import label

from .cover import area_mm2
from .lighting import pair_fields
from .spatial import along_line, image_points, read_polygon, sample
from .values import InputError, finite_list, integer, rounded, value_range


def runs(mask):
    bounds=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(bounds[::2],bounds[1::2],strict=True)


def axis_profile(first, second, params):
    points=image_points(params.get("points"),first.shape,"Light-axis transect endpoints",2,2)
    step=value_range(params.get("spacing_mm",first.metadata.mm_per_pixel),"Station spacing (mm)",.002,12)
    a,b,actual,usable,response,slope=pair_fields(first,second,params)
    tangent=points[1]-points[0]
    length=float(np.linalg.norm(tangent))
    if length<3:
        raise InputError("Use an original transect at least three pixels long.")
    az=np.deg2rad(a.azimuth)
    alignment=float((tangent/length)@np.array([np.cos(az),np.sin(az)]))
    if abs(alignment)<.98:
        raise InputError("Draw the straight transect along the recorded lamp axis.")
    pixel_scale=first.metadata.mm_per_pixel
    geometry=along_line(points,step/pixel_scale,pixel_scale)
    rate,_=sample(-np.sign(alignment)*slope,usable,geometry.pixels,.98)
    first_values,_=sample(a.intensity,usable,geometry.pixels,.98)
    second_values,_=sample(b.intensity,usable,geometry.pixels,.98)
    known=np.isfinite(rate)
    out=np.full(len(rate),np.nan)
    spans=[]
    for start,stop in runs(known):
        out[start]=0.
        pieces=(rate[start:stop-1]+rate[start+1:stop])*.5*np.diff(geometry.distances[start:stop])
        out[start+1:stop]=np.cumsum(pieces)
        spans.append({"first_mm":rounded(geometry.distances[start],6),"last_mm":rounded(geometry.distances[stop-1],6),
                      "signed_transfer_mm":rounded(out[stop-1],6),"stations":int(stop-start)})
    all_supported=bool(known.all())
    faintest=float(np.nanmin(np.minimum(first_values[known],second_values[known]))) if known.any() else None
    highlight=np.zeros(first.shape,dtype=bool)
    x,y=np.rint(geometry.pixels[known]).astype(int).T
    highlight[y,x]=True
    return {
        "title":"Light-axis relief transect","annotation":points.tolist(),
        "statistics":{"stations":len(rate),"usable_original_pairs":int(known.sum()),"continuous_supported_runs":len(spans),
                      "end_to_end_transfer_mm":rounded(out[-1],6) if all_supported else None,
                      "faintest_original_luminance":rounded(faintest,6) if faintest is not None else None},
        "profile":{"offset_mm":finite_list(geometry.distances,5),"slope":finite_list(rate,6),
                   "relative_height_mm":finite_list(out,6),"first_light":finite_list(first_values,6),
                   "second_light":finite_list(second_values,6)},
        "supported_runs":spans,
        "decision":{"usable":all_supported,"reason":"The complete profile has paired source evidence." if all_supported else
                    "The transect cannot be integrated across a missing pair."},
        "legend":"Relative height along an opposed-light axis is estimated under matched exposure and matte reflection, with each measured run zeroed independently.",
    }, {"main":np.where(usable,response,np.nan),"support":usable,"path":highlight,"directional_slope":slope,
        "uncertain":actual&~usable}


def face_point(first, second, params):
    x=integer(params.get("x",first.shape[1]//2),"Original column",0,first.shape[1]-1)
    y=integer(params.get("y",first.shape[0]//2),"Original row",0,first.shape[0]-1)
    radius=integer(params.get("radius",0),"Point radius (px)",0,18)
    minimum=value_range(params.get("minimum_support",.85),"Required paired point support",.05,1)
    cutoff=value_range(params.get("face_threshold",.14),"Minimum face response",.01,.8)
    a,b,original,known,response,slope=pair_fields(first,second,params)
    rows,cols=np.ogrid[:first.shape[0],:first.shape[1]]
    region=(cols-x)**2+(rows-y)**2<=radius**2
    accepted=region&known
    count=int(accepted.sum())
    fraction=count/int(region.sum())
    value=float(np.median(response[accepted])) if count else None
    usable=count>0 and fraction>=minimum
    if usable:
        facing="towards first lamp" if value>=cutoff else "towards second lamp" if value<=-cutoff else "weak local response"
    else:
        facing="insufficient original pair"
    return {
        "title":"Paired-light face point","annotation":[[x,y]],
        "statistics":{"requested_px":int(region.sum()),"originally_paired_px":int((region&original).sum()),
                      "usable_px":count,"usable_fraction":rounded(fraction,6),
                      "first_original_luminance":rounded(np.median(a.intensity[accepted]),6) if count else None,
                      "second_original_luminance":rounded(np.median(b.intensity[accepted]),6) if count else None,
                      "paired_response":rounded(value,6) if value is not None else None,"local_face":facing},
        "position":[x,y],"lamp_azimuths":[a.azimuth,b.azimuth],
        "decision":{"usable":usable,"reason":"The local face is measured in both original views." if usable else
                    "No usable pair at the original point."},
    }, {"main":np.where(accepted,response,np.nan),"support":accepted,"selection":accepted,
        "uncertain":region&~accepted,"directional_slope":np.where(accepted,slope,np.nan)}


def flange_areas(first, second, params):
    outline,region=read_polygon(params.get("points"),first.shape)
    _,_,original,usable,response,_=pair_fields(first,second,params)
    minimum=integer(params.get("minimum_component_px",7),"Smallest reportable face area",2,20000)
    cutoff=value_range(params.get("minimum_response",.12),"Face polarity threshold",.005,.8)
    groups=[]
    map_labels=np.zeros(first.shape,dtype=np.int32)
    scale=first.metadata.mm_per_pixel
    for direction,sign in (("toward first lamp",1),("toward second lamp",-1)):
        regions,num=label(region&usable&(response*sign>=cutoff))
        counts=np.bincount(regions.ravel(),minlength=num+1)
        keys=np.flatnonzero(counts[1:]>=minimum)+1
        for key in sorted(keys,key=lambda key:-counts[key])[:80]:
            member=regions==key
            y,x=np.nonzero(member)
            map_labels[member]=sign*(1+len(groups))
            groups.append({"direction":direction,"centre":[rounded(x.mean(),3),rounded(y.mean(),3)],
                           "support_px":int(counts[key]),"observed_area_mm2":rounded(area_mm2(counts[key],scale),6)})
    return {
        "title":"Directional face islands","annotation":outline.tolist(),
        "statistics":{"originally_paired_px":int((region&original).sum()),"reported_faces":len(groups),
                      "reported_face_px":int(np.count_nonzero(map_labels))},
        "islands":groups,
        "legend":"Sign islands separate contiguous areas which face the two different lamp directions.",
    }, {"main":np.where(region&usable,response,np.nan),"support":region&usable,"warm":map_labels>0,
        "cold":map_labels<0,"face_labels":map_labels}
