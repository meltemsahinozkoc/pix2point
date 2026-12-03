"""Thirty-second Pix2Point explainer. Run with Manim Community Edition (README.md).

All imagery is procedural. Surface colors in the final schematic encode classes
for the illustration; they are not outputs from a trained model.
"""
from __future__ import annotations
import os
from contextlib import nullcontext
from pathlib import Path

import manimpango
from manim import *
import numpy as np
from PIL import Image, ImageDraw

config.background_color = WHITE
INK, MUTED, BLUE, ORANGE, GREEN, PLUM = "#192A36", "#516675", "#176F9E", "#B25624", "#19745D", "#79569E"
PALE = "#D2DCE2"
FONT = "Latin Modern Sans"
ROLE = {"wall":"#8B78C3", "floor":"#439CB7", "table":"#D78F3B", "board":"#36A182"}
MATERIAL = {"wall":"#B6B8A9", "floor":"#9C9183", "table":"#AE7850", "board":"#457E78"}

def p(x,y): return np.array([x,y,0.])
def label(s,x,y,size=27,colour=INK,maxw=None):
    obj=Text(s,font=FONT,font_size=size,color=colour,disable_ligatures=True)
    if maxw is not None and obj.width>maxw: obj.scale_to_fit_width(maxw)
    return obj.move_to(p(x,y))
def caption(s,y=-3.30): return label(s,0,y,26,MUTED,12.9)
def line(a,b,colour=PALE,width=2.4): return Line(p(*a),p(*b),color=colour,stroke_width=width)
def arrow(a,b,colour=INK):
    return Arrow(p(*a),p(*b),buff=0,color=colour,stroke_width=3.4,
                 max_tip_length_to_length_ratio=.20,tip_length=.14)
def node(x,y,w,h,title,sub,color):
    frame=RoundedRectangle(width=w,height=h,corner_radius=.13,stroke_color=color,stroke_width=2.8,fill_color=color,fill_opacity=.045).move_to(p(x,y))
    return VGroup(frame,label(title,x,y+.14,27,INK,w-.18),label(sub,x,y-.23,20,color,w-.18))
def headers(k,title):
    tag=label(k,0,3.50,19,BLUE)
    return VGroup(tag,label(title,0,2.81,41,INK,13.4))
def descriptor(x,y,kind):
    # Encoded marks represent vector channels without promising specific feature values.
    heights=[.22,.52,.29,.37,.62,.31,.48,.25] if kind=="target" else [.26,.47,.33,.34,.55,.35,.42,.29]
    color=BLUE if kind=="target" else ORANGE
    return VGroup(*[RoundedRectangle(width=.13,height=h,corner_radius=.04,stroke_width=0,
                fill_color=color,fill_opacity=.88).move_to(p(x+(i-3.5)*.19,y+h/2-.30)) for i,h in enumerate(heights)])
def normal_glyph(x,y,s=1):
    c=p(x,y)
    u=np.array([.55,.13,0])*s; v=np.array([-.14,.24,0])*s
    plane=Polygon(c-u-v,c+u-v,c+u+v,c-u+v,color=PLUM,stroke_width=1.5,fill_opacity=.11)
    points=VGroup(*[Dot(c+i*u/3+j*v/3,radius=.028*s,color=PLUM) for i,j in [(-2,-1),(-1,1),(0,0),(1,-2),(2,1),(-2,2),(1,2)]])
    axis=Arrow(c,c+UP*.79*s+LEFT*.11*s,buff=0,color=PLUM,stroke_width=2.5,tip_length=.10*s)
    return VGroup(plane,points,axis,Arrow(c,c-UP*.59*s+RIGHT*.08*s,buff=0,color=PLUM,stroke_width=2.5,tip_length=.10*s))
def scene_faces():
    faces=[]
    def add(k,a,b,c): faces.append((k,np.array(a,float),np.array(b,float),np.array(c,float)))
    add("floor",(-2.5,-1.7,0),(5,0,0),(0,3.4,0))
    add("wall",(-2.5,1.7,0),(5,0,0),(0,0,2.7))
    add("wall",(-2.5,-1.7,0),(0,3.4,0),(0,0,2.7))
    add("board",(-1.1,1.67,1.05),(2.55,0,0),(0,0,1.05))
    for x in [-.83,.78]:
        for y in [-1.05,-.06]:
            add("table",(x,y,0),(.12,0,0),(0,0,.91))
            add("table",(x+.12,y,0),(0,.12,0),(0,0,.91))
    add("table",(-.98,-1.19,.89),(2.02,0,0),(0,0,.12))
    add("table",(1.04,-1.19,.89),(0,1.4,0),(0,0,.12))
    add("table",(-.98,-1.19,1.01),(2.02,0,0),(0,1.4,0))
    return faces

def room_image(mode="rgb",az=0.,pixels=700,anchor_only=False):
    """Orthographic drawing of one room: solid image, sampled XYZRGB, or class illustration."""
    rng=np.random.default_rng(48)
    a=.60+az
    def project(v):
        v=np.asarray(v);x,y,z=v[...,0],v[...,1],v[...,2]
        return np.stack((np.cos(a)*x+np.sin(a)*y, .29*np.sin(a)*x-.29*np.cos(a)*y-.91*z),axis=-1)
    faces=scene_faces()
    q=np.vstack([project([o,o+u,o+v,o+u+v]) for _,o,u,v in faces])
    lo,hi=q.min(0),q.max(0); size=(pixels,round(pixels*(hi[1]-lo[1])/(hi[0]-lo[0])))
    def xy(v): return (project(v)-lo)/(hi-lo)*(np.array(size)-28)+14
    if anchor_only:
        # Return the projection of a real point on the synthetic tabletop.
        a=xy(np.array([.62,-.74,1.01]))
        return (a[0]/size[0]-.5,.5-a[1]/size[1])
    def rgb(h): return tuple(bytes.fromhex(h.lstrip("#")))
    def shade(c,t):return tuple(int(np.clip(k*t,0,255)) for k in c)
    canvas=Image.new("RGB",size,"white");draw=ImageDraw.Draw(canvas)
    for j,(role,o,u,v) in enumerate(faces):
        c=rgb(ROLE[role] if mode=="labels" else MATERIAL[role])
        if mode=="image":
            corners=xy([o,o+u,o+u+v,o+v]);draw.polygon([tuple(w) for w in corners],fill=shade(c,.94 if j==2 else 1),outline=shade(c,.72),width=2)
        else:
            n=max(20,int(np.linalg.norm(np.cross(u,v))*80))
            pts=o+rng.random((n,1))*u+rng.random((n,1))*v
            for X,Y in xy(pts):
                rad=2.4 if role in ("board","table") else 2.1
                draw.ellipse((X-rad,Y-rad,X+rad,Y+rad),fill=shade(c,rng.uniform(.78,1.02)))
    return np.asarray(canvas)
def room(mode,x,y,w,az=0):
    return ImageMobject(room_image(mode,az)).set(width=w).move_to(p(x,y))
def marker(obj,az=0):
    u,v=room_image(az=az,anchor_only=True)
    z=obj.get_center()+np.array([u*obj.width,v*obj.height,0])
    return VGroup(Circle(radius=.145,stroke_width=4.2,color=INK).move_to(z),
                  Circle(radius=.107,stroke_width=3.2,color="#F9BC39").move_to(z),
                  Dot(z,radius=.032,color=INK))
def leg(s,x,y,color): return VGroup(Dot(p(x-.49,y),radius=.06,color=color),label(s,x+.08,y,19,INK,.95))
def flow_links(coords,colour=INK):
    return VGroup(*[arrow(a,b,colour) for a,b in coords])

class GeometryDistillation(Scene):
    def construct(self):
        fp=os.environ.get("LMSANS_FONT")
        ctx=register_font(fp) if fp else nullcontext()
        with ctx:
            assert FONT in manimpango.list_fonts(), "Install Latin Modern Sans or set LMSANS_FONT."
            self.story()
    def story(self):
        # Every shot has an explicit time budget and a readable final hold.
        a=headers("PIX2POINT   /   01  INPUTS","One room, two measurements")
        self.add(a)
        pic=room("image",-3.30,.25,4.65); cloud=room("rgb",3.30,.25,4.65)
        tags=VGroup(label("Registered RGB views",-3.3,-1.69,30,BLUE),label("3D points: XYZ + RGB",3.3,-1.69,30,ORANGE))
        note=caption("Pose and depth identify the same visible 3D point in each image.")
        m1=marker(pic); m2=marker(cloud)
        keypoint=label("same point",0,.61,19,MUTED,1.50)
        self.play(FadeIn(pic,shift=RIGHT*.18),FadeIn(cloud,shift=LEFT*.18),FadeIn(tags),run_time=1)
        self.play(FadeIn(note),GrowFromCenter(m1),run_time=.5)
        self.play(TransformFromCopy(m1,m2,path_arc=.42),FadeIn(keypoint),run_time=.8);self.wait(1.2)
        self.play(FadeOut(Group(a,pic,cloud,tags,note,m1,m2,keypoint)),run_time=.5)  # 4.0
        b=headers("PIX2POINT   /   02  PRETRAINING","Teach a 3D encoder with image features")
        self.add(b)
        yy,by=.98,-.97
        top0=node(-5.60,yy,2.06,1.05,"RGB views","registered",BLUE)
        top1=node(-2.66,yy,2.44,1.05,"DINOv2-S","frozen teacher",BLUE)
        top2=node(.67,yy,2.83,1.05,"Patch → point","pool visible views",BLUE)
        bot0=node(-5.6,by,2.06,1.05,"XYZ + RGB","unlabeled points",ORANGE)
        bot1=node(-2.66,by,2.44,1.05,"DGCNN","trainable encoder",ORANGE)
        bot2=node(.67,by,2.83,1.05,"Projection","256 → 384 channels",ORANGE)
        ts=VGroup(descriptor(3.48,yy,"target"),label("Fixed target",3.48,yy-.70,20,BLUE))
        bs=VGroup(descriptor(3.48,by,"student"),label("Student vector",3.48,by-.70,20,ORANGE))
        tlinks=flow_links([((-4.50,yy),(-3.96,yy)),((-1.36,yy),(-.83,yy)),((2.17,yy),(2.62,yy))],BLUE)
        blinks=flow_links([((-4.50,by),(-3.96,by)),((-1.36,by),(-.83,by)),((2.17,by),(2.62,by))],ORANGE)
        metric=VGroup(line((4.48,yy),(4.71,yy)),line((4.71,yy),(4.71,by)),line((4.48,by),(4.71,by)),
                      label("Cosine",5.72,.16,25,INK,1.45),label("distance",5.72,-.18,25,INK,1.65))
        def appear(seq,sec): self.play(LaggedStart(*[FadeIn(m,shift=RIGHT*.08) for m in seq],lag_ratio=.23),run_time=sec)
        appear([top0,tlinks[0],top1,tlinks[1],top2,tlinks[2],ts],2)
        appear([bot0,blinks[0],bot1,blinks[1],bot2,blinks[2],bs],2)
        note=caption("Match features at the same visible 3D point. Only the student learns.")
        self.play(FadeIn(metric),FadeIn(note),run_time=.7)
        # Read the comparison left-to-right; neither highlight is an update to the teacher.
        self.play(Indicate(ts[0],scale_factor=1.1,color=BLUE),Indicate(bs[0],scale_factor=1.1,color=ORANGE),run_time=.8)
        self.wait(3)
        self.play(FadeOut(Group(*list(self.mobjects))),run_time=.5) # 13.0
        c=headers("PIX2POINT   /   03  SUPERVISED FINE-TUNING","One encoder now learns two tasks")
        self.add(c)
        inp=node(-5.62,.18,2.13,1.02,"XYZ + RGB","labeled points",ORANGE)
        enc=node(-2.68,.18,2.45,1.12,"DGCNN","distilled weights",ORANGE)
        sem=node(.66,1.05,2.49,1.04,"Semantic head","13 scores per point",GREEN)
        nor=node(.66,-1.02,2.49,1.04,"Normal head","3 values per point",PLUM)
        lead=arrow((-4.48,.18),(-4.00,.18),ORANGE)
        fork=VGroup(line((-1.44,.18),(-1.11,.18),ORANGE),line((-1.11,-1.02),(-1.11,1.05),ORANGE),
                    arrow((-1.11,1.05),(-.64,1.05),GREEN),arrow((-1.11,-1.02),(-.64,-1.02),PLUM))
        semloss=node(4.45,1.05,3.28,1.04,"Cross-entropy","class labels",GREEN)
        nloss=node(4.45,-1.02,3.28,1.04,"Masked normal loss","reliable local PCA axes",PLUM)
        sa=arrow((1.97,1.05),(2.74,1.05),GREEN);na=arrow((1.97,-1.02),(2.74,-1.02),PLUM)
        appear([inp,lead,enc,fork,sem,sa,semloss],2.0)
        appear([nor,na,nloss],1.6)
        f=VGroup(normal_glyph(-3.70,-2.05,.76),label("Opposite normals count as the same axis.",.65,-2.04,22,MUTED,6.35))
        self.play(Create(f[0][0]),FadeIn(f[0][1]),GrowArrow(f[0][2]),GrowArrow(f[0][3]),FadeIn(f[1]),run_time=.7)
        n=caption("Training loss = segmentation loss + 0.2 × normal loss.")
        self.play(FadeIn(n),run_time=.7)
        self.play(Indicate(enc,scale_factor=1.04,color=ORANGE),run_time=.8)
        self.wait(4.7)
        self.play(FadeOut(Group(*list(self.mobjects))),run_time=.5) # 24.0
        d=headers("PIX2POINT   /   04  INFERENCE","At test time, only the segmenter remains")
        self.add(d)
        raw=room("rgb",-4.89,.42,3.28); out=room("labels",4.77,.42,3.28)
        encoder=node(-1.50,.42,2.16,1.08,"DGCNN","fine-tuned",ORANGE)
        head=node(1.12,.42,2.20,1.08,"Semantic head","13 class scores",GREEN)
        lines=flow_links([((-3.20,.42),(-2.64,.42)),((-.36,.42),(-.04,.42)),((2.28,.42),(3.05,.42))])
        tags=VGroup(label("XYZ + RGB",-4.89,-1.03,25,ORANGE),label("Class per point",4.77,-1.03,25,GREEN))
        note=caption("No images, teacher, or normal head are needed.")
        key=VGroup(*[leg(k.title(),x,-2.01,ROLE[k]) for x,k in zip([-2.4,-.8,.8,2.4],["wall","floor","table","board"])])
        foot=label("Illustrative class colors on a synthetic room; not a measured prediction.",0,-2.56,17,MUTED,12)
        appear([raw,lines[0],encoder,lines[1],head,lines[2],out,tags],1.8)
        self.play(FadeIn(key),FadeIn(foot),FadeIn(note),run_time=.7); self.wait(3.5) # end 30.0
