"""Measured paired-light response and directional photometric fitting."""

from dataclasses import dataclass

import numpy as np

from .colour import luminance_from_frame
from .cover import area_mm2, share
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


@dataclass(frozen=True)
class LightView:
    label: str
    azimuth: float
    elevation: float
    direction: np.ndarray
    intensity: np.ndarray
    supported: np.ndarray
    usable: np.ndarray


def light_position(scene):
    if scene.light_mode != "raking" or scene.light_azimuth_deg is None or scene.light_elevation_deg is None:
        raise InputError("A raking light capture needs its actual lamp azimuth and height above the surface.")
    azimuth = float(scene.light_azimuth_deg) % 360
    elevation = float(scene.light_elevation_deg)
    a, h = np.deg2rad([azimuth, elevation])
    direction = np.array([np.cos(h)*np.cos(a), np.cos(h)*np.sin(a), np.sin(h)])
    return azimuth, elevation, direction


def light_views(frames, params):
    dark = value_range(params.get("low_light", .035), "Lowest useful original luminance", .002, .40)
    bright = value_range(params.get("high_light", .94), "Highest useful original luminance", dark + .015, .999)
    shape = frames[0].shape
    scale = frames[0].metadata.mm_per_pixel
    if len(frames)*np.prod(shape)>4_000_000:
        raise InputError("Use fewer sources or smaller frames for a single lighting fit.")
    views = []
    for frame in frames:
        if frame.shape != shape or abs(frame.metadata.mm_per_pixel / scale - 1) > .005:
            raise InputError("Select same-grid captures at the same camera sampling.")
        azimuth, elevation, direction = light_position(frame.metadata)
        intensity, actual = luminance_from_frame(frame)
        unclipped = np.max(frame.rgb,axis=-1)<255
        usable = actual & unclipped & (intensity >= dark) & (intensity <= bright)
        views.append(LightView(frame.metadata.name,azimuth,elevation,direction,intensity,actual,usable))
    return views


def pair_fields(first, second, params):
    a,b = light_views([first,second],params)
    angle = abs((a.azimuth-b.azimuth+180)%360-180)
    if abs(angle-180)>5 or abs(a.elevation-b.elevation)>3 or max(a.elevation,b.elevation)>75:
        raise InputError("Use opposing azimuths within five degrees and lamp elevations within three degrees.")
    original = a.supported & b.supported
    usable = a.usable & b.usable
    difference = np.where(usable,(a.intensity-b.intensity)/(a.intensity+b.intensity+1e-12),np.nan)
    elevation = np.deg2rad((a.elevation+b.elevation)/2)
    directional_slope = np.tan(elevation)*difference
    return a,b,original,usable,difference,directional_slope


def opposed_map(first, second, params):
    outline, region = read_polygon(params.get("points"), first.shape)
    a,b,actual,usable,diff,slope = pair_fields(first, second, params)
    cutoff = value_range(params.get("minimum_response", .11), "Minimum opposing-light response", .01, .85)
    measured = region & usable
    positive = measured & (diff >= cutoff)
    negative = measured & (diff <= -cutoff)
    reference = first.metadata.mm_per_pixel
    values = np.abs(diff[measured])
    return {
        "title":"Opposed-light relief response","annotation":outline.tolist(),
        "statistics":{
            "actual_pairs":int((region&actual).sum()),"usable_pairs":int(measured.sum()),
            "strong_positive_px":int(positive.sum()),"strong_negative_px":int(negative.sum()),
            "median_absolute_response":rounded(np.median(values),5) if values.size else None,
            "measured_area_mm2":rounded(area_mm2(measured.sum(),reference),6),
        },
        "lamp_pair":[{"azimuth_degrees":view.azimuth,"height_degrees":view.elevation,"name":view.label} for view in (a,b)],
        "legend":"Response of comparable original opposite views. A directional slope assumes matte reflectance and matched light strength.",
    }, {"main":np.where(measured,diff,np.nan),"support":measured,"warm":positive,"cold":negative,
        "uncertain":region&~measured,"directional_slope":np.where(measured,slope,np.nan)}


def normal_fit(views, region, min_views, max_residual):
    height,width=region.shape
    design=np.stack([view.direction for view in views])
    if np.linalg.matrix_rank(design)<3:
        raise InputError("Use at least three direction vectors that are linearly independent.")
    available=np.stack([view.usable for view in views]).reshape(len(views),-1)
    values=np.stack([view.intensity for view in views]).reshape(len(views),-1)
    signatures=np.sum(available.astype(np.int32)<<np.arange(len(views),dtype=np.int32)[:,None],axis=0)
    count=np.count_nonzero(available,axis=0)
    eligible=region.ravel()&(count>=min_views)
    output=np.full((3,height*width),np.nan)
    residual=np.full(height*width,np.nan)
    magnitude=np.full_like(residual,np.nan)
    for signature in np.unique(signatures[eligible]):
        directions=np.flatnonzero(signature & (1 << np.arange(len(views))))
        observed=design[directions]
        if np.linalg.matrix_rank(observed)<3 or np.linalg.cond(observed)>22:
            continue
        ids=np.flatnonzero(eligible&(signature==signatures))
        signals=values[np.ix_(directions,ids)]
        matrix=np.linalg.pinv(observed)@signals
        estimate=observed@matrix
        error=np.sqrt(np.mean((signals-estimate)**2,axis=0))
        strength=np.linalg.norm(matrix,axis=0)
        credible=(error<=max_residual)&(strength>=.02)&(matrix[2]>0)
        points=ids[credible]
        output[:,points]=matrix[:,credible]/strength[credible]
        residual[ids]=error
        magnitude[points]=strength[credible]
    return output.reshape(3,height,width), residual.reshape(height,width), magnitude.reshape(height,width), count.reshape(height,width)


def normal_map(frames, params):
    views=light_views(frames,params)
    minimum=integer(params.get("minimum_views",3),"Minimum actual views",3,len(frames))
    maximum=value_range(params.get("maximum_fit_rms",.035),"Maximum matte fit RMS",.001,.3)
    outline,region=read_polygon(params.get("points"),frames[0].shape)
    normals,residual,albedo,count=normal_fit(views,region,minimum,maximum)
    nx,ny,nz=normals
    support=region&np.isfinite(nz)
    slope=np.rad2deg(np.arctan2(np.hypot(nx,ny),nz))
    azimuth=np.mod(np.rad2deg(np.arctan2(ny,nx)),360)
    values=slope[support]
    return {
        "title":"Surface normal estimate","annotation":outline.tolist(),
        "statistics":{"fitted_original_px":int(support.sum()),"requested_px":int(region.sum()),
            "fraction_fitted":share(support.sum(),region.sum()),"median_tilt_degrees":rounded(np.median(values),4) if values.size else None,
            "fit_rejected_px":int((region&np.isfinite(residual)&~support).sum())},
        "directions":[{"name":v.label,"azimuth":v.azimuth,"elevation":v.elevation,
                       "usable_samples":int((v.usable&region).sum())} for v in views],
        "legend":"The diffuse-reflection fit gives orientation at measured points. It does not estimate absolute depth.",
    }, {"main":np.where(support,slope,np.nan),"support":support,"selection":support,"uncertain":region&~support,
        "normal_x":nx,"normal_y":ny,"normal_z":nz,"azimuth":np.where(support,azimuth,np.nan),
        "reflectance_estimate":albedo,"fit_residual":np.where(region,residual,np.nan),"actual_views":np.where(region,count,0)}


def lighting_agreement(first, second, params):
    outline, region=read_polygon(params.get("points"),first.shape)
    a,b,actual,usable,response,_=pair_fields(first,second,params)
    highest=value_range(params.get("maximum_response",.08),"Maximum balance response on a flat control",.005,.8)
    required=value_range(params.get("minimum_original",.87),"Required original flat reference coverage",.1,1)
    measured=region&usable
    values=response[measured]
    mean_abs=np.median(np.abs(values)) if values.size else None
    credible=mean_abs is not None and measured.sum()/region.sum()>=required and mean_abs<=highest
    return {
        "title":"Opposed-light balance card","annotation":outline.tolist(),
        "statistics":{"original_pixels":int((region&actual).sum()),"balanced_comparison_pixels":int(measured.sum()),
                      "median_signed_response":rounded(np.median(values),5) if values.size else None,
                      "typical_abs_response":rounded(mean_abs,5) if mean_abs is not None else None,
                      "original_fraction":share(measured.sum(),region.sum())},
        "decision":{"usable":bool(credible),"reason":"Flat card is balanced in both source lights." if credible else
                    "The flat card lacks usable pairs or has directional lighting imbalance."},
    }, {"main":np.where(measured,response,np.nan),"support":measured,"unusual":measured&(np.abs(response)>highest)}
