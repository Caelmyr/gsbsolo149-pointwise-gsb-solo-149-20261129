"""Render explicitly synthetic engraved-coupon images under measured lamp directions."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from .colour import linear_to_srgb
from .frame import Frame, Scene


TRAINING_SOURCE="rakingledger-metal-rl08-v1"
TRAINING_LABEL="Plate RL-08 · Synthetic raking-light coupon"
WIDTH,HEIGHT=430,288


def engraving_field():
    rows,cols=np.indices((HEIGHT,WIDTH),dtype=float)
    brass=np.empty((HEIGHT,WIDTH,3),dtype=float)
    brass[:]=(.70,.50,.294)
    mottling=.025*np.sin(cols*.17)*np.cos(rows*.12)+.04*np.sin(cols*.023+rows*.031)
    brass+=mottling[...,None]
    weather=((cols-64)/32)**2+((rows-67)/21)**2<=1
    brass[weather]=(.26,.59,.57)+mottling[weather,None]
    worn=((cols-336)/24)**2+((rows-103)/35)**2<1
    brass[worn] *= .73
    dark=((cols-122)**2+(rows-213)**2<=6**2)|((cols-156)**2+(rows-218)**2<=4**2)
    brass[dark]*=.23
    brass[18:45,13:40]=(.62,.62,.62)

    shape=Image.new('L',(WIDTH,HEIGHT),0)
    pen=ImageDraw.Draw(shape)
    pen.line([(87,178),(113,87),(139,178),(98,144),(129,144)],fill=245,width=5)
    pen.line([(161,86),(161,178),(199,178),(204,152),(200,130),(161,128)],fill=255,width=5)
    pen.line([(228,88),(227,178),(260,175)],fill=255,width=4)
    pen.arc((280,89,345,183),start=68,end=286,fill=253,width=5)
    pen.rounded_rectangle((52,70,377,199),radius=19,outline=175,width=3)
    cut=gaussian_filter(np.asarray(shape,dtype=float)/255,1.6)
    height=-2.35*cut
    height+=1.2*np.exp(-(((cols-307)/24)**2+((rows-220)/14)**2))
    height+=1.6*np.exp(-(((cols-239)/39)**2+((rows-50)/20)**2))
    height+=.07*np.sin(rows*.30+cols*.34)*np.cos(cols*.089)
    return brass,height


def photograph(albedo, height, azimuth, elevation, frontal=False):
    dy,dx=np.gradient(height)
    normals=np.stack([-dx,-dy,np.ones_like(height)],axis=-1)
    normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
    a,h=np.deg2rad([azimuth,elevation])
    bulb=np.array([np.cos(h)*np.cos(a),np.cos(h)*np.sin(a),np.sin(h)])
    response=normals@bulb
    sent=np.clip(response,.012,1)[...,None]
    colour=np.clip(albedo*sent*(1.06 if frontal else 1.0),0,1)
    return np.array(Image.fromarray(linear_to_srgb(colour)),dtype=np.uint8)


def survey_frames():
    albedo,height=engraving_field()
    scenes=[
        ("RL-08 · Right light 0°","raking",0,45),
        ("RL-08 · Left light 180°","raking",180,45),
        ("RL-08 · Lower light 90°","raking",90,45),
        ("RL-08 · Upper light 270°","raking",270,45),
        ("RL-08 · Diffuse overview","diffuse",0,90),
    ]
    start=datetime(2026,11,2,16,0,tzinfo=timezone.utc)
    items=[]
    for i,(title,mode,angle,elevation) in enumerate(scenes):
        detector=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i in (2,3):
            detector[138:159,351:367]=False
        photo=photograph(albedo,height,angle,elevation,mode=="diffuse")
        before=Scene.read({
            "name":title,"captured_at":(start+timedelta(minutes=3*i)).isoformat(),
            "instrument":"Synthetic reflectance camera","orientation":"upright","light_mode":mode,
            "light_azimuth_deg":angle,"light_elevation_deg":elevation,"mm_per_pixel":.016,
            "notes":"Procedural engraved metal coupon under specified synthetic illumination.",
        },synthetic=True)
        items.append(Frame(photo,detector,before))
    return items
