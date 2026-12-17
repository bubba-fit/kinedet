#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 1. Standalone Blender 5.2 Cycles gym generator and EXR decoder.

Run with external Python (numpy, OpenEXR, opencv-python-headless) and --blender.
Blender uses only its bundled Python libraries. No external assets.
Meter scale. Coordinates are Z up, +Y towards the rear mirror.
Mesh primitives adapted from the supplied original v1 procedural generator.
"""
import argparse, json, math, os, random, subprocess, sys, tempfile, time
from pathlib import Path
from functools import lru_cache
from math import cos, sin, pi, tau
import numpy as np

CLASSES='barbell_endcap barbell_shaft dumbbell kettlebell bench pull_up_bar cable_handle plate'.split()
MODES=['squat','deadlift','bench_press','curl','swing','hang','cable','empty','press','unloaded','plate_tree','empty']
X,Y,Z=(0,pi/2,0),(pi/2,0,0),(0,0,0)
SIDES=(-1,1)
@lru_cache(None)
def mesh(kind, sides):
    import bmesh
    import bpy

    data = bpy.data.meshes.new(kind)
    bm = bmesh.new()
    if kind == "box":
        bmesh.ops.create_cube(bm, size=1)
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.04, segments=2, affect="EDGES")
    elif kind == "ball":
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=18, radius=1)
    elif kind == "ring":
        # Rounded annulus, including the inner bore. Local axis is Z.
        inner = sides / 100
        profile = [
            (inner, -0.46),
            (inner + 0.02, -0.5),
            (0.96, -0.5),
            (1, -0.39),
            (1, 0.39),
            (0.96, 0.5),
            (inner + 0.02, 0.5),
            (inner, 0.46),
        ]
        rows = [
            [bm.verts.new((r * cos(i * tau / 48), r * sin(i * tau / 48), z)) for r, z in profile]
            for i in range(48)
        ]
        for a, b in zip(rows, rows[1:] + rows[:1]):
            for j in range(len(a)):
                bm.faces.new((a[j - 1], b[j - 1], b[j], a[j]))
    else:
        bmesh.ops.create_cone(bm, cap_ends=True, segments=sides, radius1=1, radius2=1, depth=1)
        bmesh.ops.bevel(
            bm,
            geom=[e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 0.01],
            offset=0.055,
            segments=2,
            affect="EDGES",
        )
    bm.normal_update()
    for face in bm.faces:
        face.smooth = kind in ("ring", "ball") or (kind == "rod" and sides > 8 and abs(face.normal.z) < 0.99)
    bm.to_mesh(data)
    bm.free()
    data.materials.append(None)
    return data

@lru_cache(None)
def mat(color, metal=0., rough=.55, texture=0, glow=0., knurl=False, glass=False):
    import bpy
    m=bpy.data.materials.new("Finish")
    tree=m.node_tree
    nodes,link=tree.nodes,tree.links.new
    shader=nodes.get('Principled BSDF')
    for key,val in [('Base Color',(*color,1)),('Roughness',rough),('Metallic',metal),
                    ('Emission Color',(*color,1)),('Emission Strength',glow)]:
        shader.inputs[key].default_value=val
    if metal>.7: shader.inputs['Anisotropic'].default_value=.38
    if glass:
        # Glass-air interface on a polished reflective backing. The dielectric
        # coat retains direct, sharp reflections without duplicate object IDs.
        shader.inputs['Coat Weight'].default_value=1
        shader.inputs['Coat IOR'].default_value=1.52
        shader.inputs['Coat Roughness'].default_value=.014
    if texture:
        tex=nodes.new('ShaderNodeTexCoord')
        noise=nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=texture
        noise.inputs['Detail'].default_value=3.2
        link(tex.outputs['Generated'],noise.inputs['Vector'])
        height=noise.outputs['Fac']
        if knurl:
            mix=nodes.new('ShaderNodeMath'); mix.operation='MULTIPLY'
            for i,twist in enumerate([.68,-.68]):
                mapping=nodes.new('ShaderNodeMapping')
                mapping.inputs['Rotation'].default_value=(0,twist,0)
                wave=nodes.new('ShaderNodeTexWave')
                wave.inputs['Scale'].default_value=texture
                link(tex.outputs['Generated'],mapping.inputs['Vector'])
                link(mapping.outputs[0],wave.inputs['Vector'])
                link(wave.outputs['Fac'],mix.inputs[i])
            height=mix.outputs[0]
        bump=nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value=.4
        bump.inputs['Distance'].default_value=.0009 if metal>.5 else .002
        link(height,bump.inputs['Height'])
        link(bump.outputs['Normal'],shader.inputs['Normal'])
        ramp=nodes.new('ShaderNodeValToRGB')
        for elem,f in zip(ramp.color_ramp.elements,(.57,1.36)):
            elem.color=(*[v*f for v in color],1)
        link(noise.outputs['Fac'],ramp.inputs[0])
        link(ramp.outputs[0],shader.inputs['Base Color'])
    return m

def device_setup(scene,device):
    import bpy
    if device=='CPU':
        scene.cycles.device='CPU'
        return ['CPU']
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type=device
    prefs.refresh_devices()
    names=[]
    for d in prefs.devices:
        d.use=(d.type==device)
        if d.use: names.append(d.name)
    if not names: raise RuntimeError('No '+device+' device, refusing silent CPU fallback')
    scene.cycles.device='GPU'
    return names

class Gym:
    def __init__(self,opt):
        import bpy
        if bpy.app.version[:2]!=(5,2): raise RuntimeError('Expected Blender 5.2')
        scene=self.scene=bpy.context.scene
        self.opt=opt
        self.camera=scene.camera
        for obj in list(scene.objects):
            if obj!=self.camera: bpy.data.objects.remove(obj,do_unlink=True)
        scene.render.engine=opt['engine']
        self.devices=device_setup(scene,opt['device'])
        scene.cycles.samples=opt['samples']
        scene.cycles.use_denoising=True
        scene.cycles.denoiser='OPENIMAGEDENOISE'
        scene.cycles.max_bounces=5
        scene.cycles.glossy_bounces=3
        scene.cycles.diffuse_bounces=2
        scene.cycles.sample_clamp_indirect=6
        scene.render.resolution_percentage=100
        scene.render.use_motion_blur=True
        scene.render.motion_blur_shutter=.45
        layer=scene.view_layers[0]
        layer.use_pass_cryptomatte_object=True
        layer.pass_cryptomatte_depth=6
        settings=scene.render.image_settings
        settings.media_type='MULTI_LAYER_IMAGE'
        settings.file_format='OPEN_EXR_MULTILAYER'
        settings.color_depth='32'
        settings.exr_codec='ZIPS'
        self.objects=[]
        self.steel=mat((.57,.6,.64),.96,.22,95)
        self.grip=mat((.29,.31,.32),.83,.43,38,knurl=True)
        self.rubber=mat((.017,.019,.025),.04,.69,110)
        self.iron=mat((.088,.087,.083),.69,.52,78)
        self.paint=[mat(c,.28,.35,42) for c in [( .021,.027,.039),(.18,.2,.22),(.62,.034,.018),(.01,.11,.52),(.014,.31,.1),(.82,.53,.019),(.71,.72,.73)]]
        self.world()
    def world(self):
        # HDR procedural sky and indoor bounce from large ceiling panels.
        nodes=self.scene.world.node_tree.nodes
        bg=nodes.get('Background')
        sky=nodes.new('ShaderNodeTexSky')
        sky.sun_elevation=.72
        self.scene.world.node_tree.links.new(sky.outputs[0],bg.inputs[0])
        bg.inputs[1].default_value=.055
    def label(self,category):
        self.labels.append(category)
        return len(self.labels)

    def part(self, label, pos, scale, mat, rot=Z, kind="box", sides=32):
        import bpy

        obj = bpy.data.objects.new(f"instance_{label}_part", mesh(kind, sides))
        self.scene.collection.objects.link(obj)
        self.objects.append(obj)
        obj.location, obj.scale, obj.rotation_euler = pos, scale, rot
        obj.material_slots[0].link = "OBJECT"
        obj.material_slots[0].material = mat

    def rod(self, label, pos, radius, length, mat, axis=X, sides=32):
        self.part(label, pos, (radius, radius, length), mat, axis, "rod", sides)

    def tube(self, label, start, end, radius, mat):
        from mathutils import Vector

        a, b = Vector(start), Vector(end)
        self.rod(
            label, (a + b) / 2, radius, (b - a).length, mat, (b - a).to_track_quat("Z", "Y").to_euler(), 16
        )

    def light(self,p,aim,rgb,power,width,length):
        import bpy
        from mathutils import Vector
        light=bpy.data.lights.new('Panel','AREA')
        light.energy=power
        light.color=rgb
        light.shape='RECTANGLE'
        light.size=width;light.size_y=length
        o=bpy.data.objects.new('Panel',light)
        self.scene.collection.objects.link(o)
        self.objects.append(o)
        o.location=p
        o.rotation_euler=(Vector(aim)-Vector(p)).to_track_quat('-Z','Y').to_euler()
    def cage(self,x,y):
        for sign in SIDES:
            a=x+.59*sign
            self.part(0,(a,y,.046),(.088,1.29,.092),self.frame)
            for d in [0,.58]:
                self.part(0,(a,y+d,1.19),(.077,.077,2.38),self.frame)
            self.part(0,(a,y+.29,2.34),(.081,.65,.08),self.frame)
            self.part(0,(a,y-.12,1.32),(.084,.21,.04),self.iron)
            for z in np.arange(.33,2.21,.116):
                self.rod(0,(a,y-.039,z),.012,.003,self.rubber,Y,12)
        self.part(0,(x,y+.58,2.34),(1.18,.078,.082),self.frame)
    def room(self):
        r=self.r
        wall=r.choice([mat((.35,.36,.37),texture=60),mat((.07,.078,.096),texture=95),mat((.61,.56,.49),texture=70)])
        mirror=mat((.82,.89,.90),1,.026,glass=True)
        self.part(0,(0,0,-.057),(12,12,.06),self.rubber)
        floor=[mat((v,v*1.04,v*1.12),.02,.73,160) for v in [.028,.034,.038,.042]]
        for x in range(-5,5):
            for y in range(-5,4):self.part(0,(x+.5,y+.5,-.014),(.997,.997,.028),r.choice(floor))
        # The reflected front wall used to show an open horizon. Model a
        # window bank with deep reveals, mullions and a low spandrel instead.
        trim=self.paint[1]
        for z in [.34,3.33]:
            self.part(0,(0,-4.59,z),(9.27,.16,.72),wall)
        for i in range(-4,5):
            self.part(0,(i*1.04,-4.59,1.8),(.058,.15,2.43),trim)
        for z in [.71,1.58,2.78,2.98]:
            self.part(0,(0,-4.55,z),(9.31,.1,.055),trim)
        for side in SIDES:
            # High return vents, acoustic wall panels, base trim and lockers.
            self.part(0,(side*4.52,0,.08),(.06,10,.16),trim)
            self.part(0,(side*4.53,0,2.54),(.045,10,.11),self.frame)
            for y in [-2.45,1.42]:
                self.part(0,(side*4.51,y,2.98),(.045,1.32,.4),self.rubber)
                for j in range(7):
                    self.part(0,(side*4.48,y,2.82+j*.052),(.031,1.29,.017),trim,(0,.42*side,0))
            for j in range(5):
                y=-2.97+j*.432
                steel=self.paint[(j+1)%2]
                self.part(0,(side*4.314,y,.952),(.47,.426,1.9),steel)
                for z in [.52,1.43]:
                    self.part(0,(side*4.065,y,z),(.042,.411,.892),trim)
                    for t in range(4):
                        self.part(0,(side*4.04,y,z+.24+.032*t),(.012,.244,.014),self.rubber)
                    self.part(0,(side*4.025,y+.144,z+.012),(.038,.023,.142),self.steel)
            for j in range(4):
                self.part(0,(side*4.51,.27+j*.645,1.22),(.044,.616,1.67),trim)
        self.part(0,(0,3.52,1.8),(11,.1,3.6),wall)
        self.part(0,(0,3.42,.09),(11,.07,.18),self.frame)
        self.part(0,(0,0,3.75),(11,11,.09),self.paint[1])
        for s in SIDES:
            self.part(0,(s*4.6,0,1.8),(.1,11,3.6),wall)
            self.cage(s*r.uniform(1.69,2.65),r.uniform(1.2,2.45))
            for j in range(3):
                self.rod(0,(s*(.97+j*.2),0,3.28),.05,10,self.iron,Y)
            self.rod(0,(0,s*2.52,3.38),.193,10,self.steel)
        for i in range(-3,3):
            self.part(0,(i*1.02,3.448,1.48),(1.015,.026,2.39),mirror)
        self.part(0,(3.58,3.39,1.13),(1.21,.17,2.26),self.frame)
        self.part(0,(3.58,3.28,1.06),(1.04,.07,2.12),self.paint[1])
        self.rod(0,(3.93,3.2,1.04),.023,.11,self.steel,Y)
        color=r.choice([(.025,.32,1.),(1.,.033,.066),(.7,.03,1.),(.03,.91,.74)])
        self.part(0,(0,3.38,2.82),(8,.032,.033),mat(color,glow=7))
        self.light((0,3.1,2.74),(0,0,1),color,r.uniform(95,430),4,.09)
        white=r.choice([(1,.79,.62),(.77,.87,1.),(1.,.98,.92)])
        for x in [-2.7,0,2.7]:
            for y in [-2,1.84]:
                self.part(0,(x,y,3.08),(1.5,.2,.045),mat(white,glow=5))
                self.light((x,y,3.04),(x,y,0),white,r.uniform(40,116),1.5,.26)
        self.light((-3.6,-1.5,2.13),(0,0,1),(.79,.9,1),r.uniform(140,360),2.8,2)
        for i in range(4):
            x=(-1)**i*r.uniform(.85,1.5); y=.44+.5*i
            rad=r.uniform(.115,.175)
            self.part(0,(x,y,rad),(rad,)*3,r.choice([self.rubber,self.paint[3],self.paint[2]]),Z,'ball')
            self.rod(0,(x+.29,y,.22),.077,.44,r.choice(self.paint),Z)
            for band in [.026,.048,.389,.411]:
                self.rod(0,(x+.29,y,band),.079,.009,self.rubber,Z)
        # Fabric duffel with reinforced ends, pull, pockets and webbing.
        cloth=mat((.023,.034,.057),rough=.83,texture=157)
        web=mat((.072,.083,.102),rough=.78,texture=120)
        self.rod(0,(-1.12,-.48,.14),.148,.471,cloth)
        self.part(0,(-1.12,-.48,.036),(.48,.253,.065),self.rubber)
        self.part(0,(-1.12,-.48,.288),(.419,.016,.012),web)
        self.part(0,(-.983,-.48,.298),(.041,.019,.006),self.steel)
        for sign in SIDES:
            self.oval((-1.12+sign*.238,-.48,.141),(.052,.145,.139),cloth)
            x=-1.12+sign*.137
            self.rod(0,(x,-.48,.14),.152,.031,web)
            y=-.48+sign*.104
            self.oval((-1.12,y,.121),(.123,.066,.086),cloth)
            for d in SIDES:
                self.tube(0,(-1.12+d*.137,y,.242),(-1.12+d*.089,y,.351),.009,web)
            self.tube(0,(-1.209,y,.351),(-1.031,y,.351),.012,web)
    def plate(self,x,y,z,radius,thick,band,axis=X):
        tag=self.label(7)
        finish=self.r.choice([self.iron,self.rubber,self.rubber])
        for size,depth,bore,m in [(radius,thick,round(2.62/radius),finish),
                 (radius,thick*1.09,90,finish),(.054,thick*1.14,49,self.steel),
                 (radius*.85,thick*1.035,95,band)]:
            self.part(tag,(x,y,z),(size,size,depth),m,axis,'ring',bore)
    def bar(self, z, loaded=True):
        shaft = self.label(1)
        chrome = self.r.choice([self.steel, self.steel, self.paint[0]])
        self.rod(shaft, (0, 0, z), 0.0145, 1.34, chrome)
        count = self.r.choice([1, 1, 2, 3]) if loaded else 0
        finish = self.r.choices(self.paint[2:6], k=count)
        face = self.r.choice(self.paint)
        for s in SIDES:
            self.rod(shaft, (0.86 * s, 0, z), 0.025, 0.43, self.steel)
            self.rod(shaft, (0.665 * s, 0, z), 0.039, 0.04, chrome)
            for x in [0.26, 0.51]:
                self.rod(shaft, (x * s, 0, z), 0.0148, 0.226, self.grip)
            for i, color in enumerate(finish):
                self.plate(s * (0.724 + i * 0.079), 0, z, 0.225, 0.066, color)
            cap = self.label(0)
            self.rod(cap, (s * 1.076, 0, z), 0.025, 0.005, self.steel)
            self.rod(cap, (s * 1.079, 0, z), 0.021, 0.003, face)
            self.rod(cap, (s * 1.081, 0, z), 0.008, 0.002, self.steel)

    def dumbbell(self, x, y, z):
        label = self.label(2)
        sides = self.r.choice([6, 32])
        radius = self.r.uniform(0.063, 0.109)
        finish = self.r.choice([self.rubber, self.rubber, self.steel, self.paint[1]])
        self.rod(label, (x, y, z), 0.016, 0.21, self.grip)
        for s in SIDES:
            self.rod(label, (x + s * 0.117, y, z), radius, 0.09, finish, X, sides)
            self.rod(label, (x + s * 0.162, y, z), radius * 0.68, 0.005, self.rubber, X, sides)
            self.rod(label, (x + s * 0.166, y, z), radius * 0.22, 0.004, self.steel)

    def bench(self):
        label = self.label(4)
        vinyl = mat((.038,.028,.025),.02,.37,184)
        angle = 0 if self.mode=="bench_press" else self.r.uniform(0,.83)
        self.part(label, (0, -0.29, 0.23), (0.09, 1.17, 0.085), self.frame)
        for y in (-0.81, 0.24):
            self.part(label, (0, y, 0.043), (0.53, 0.09, 0.086), self.frame)
            self.part(label, (0, y, 0.209), (0.082, 0.085, 0.33), self.frame)
            for s in SIDES:
                self.part(label, (s * 0.24, y, 0.045), (0.07, 0.105, 0.09), self.rubber)
        self.part(label, (0, -0.77, 0.417), (0.32, 0.36, 0.09), vinyl)
        self.part(
            label,
            (0, -0.57 + 0.46 * cos(angle), 0.417 + 0.46 * sin(angle)),
            (0.30, 0.92, 0.09),
            vinyl,
            (angle, 0, 0),
        )
        self.tube(
            label, (0, 0.14, 0.25), (0, -0.57 + 0.69 * cos(angle), 0.38 + 0.69 * sin(angle)), 0.035, self.frame
        )

    def oval(self,p,dim,m,rot=Z,tag=0):
        self.part(tag,p,dim,m,rot,'ball')
    def limb(self,a,b,ra,rb,m):
        from mathutils import Vector
        a,b=Vector(a),Vector(b)
        mid=a.lerp(b,.46)
        self.tube(0,a,b,min(ra,rb)*.87,m)
        self.oval(mid,(ra,ra,(b-a).length*.62),m,(b-a).to_track_quat('Z','Y').to_euler())
        self.oval(b,(rb,)*3,m)
    def grip_hand(self,p,side,skin):
        from mathutils import Vector
        p=Vector(p)
        self.oval(p+Vector((0,.028,.006)),(.053,.026,.043),skin)
        for i in range(4):
            prev=None
            for a in [.25,1.3,2.42,3.6,4.33]:
                v=p+Vector(((i-1.5)*.021,.029*cos(a),.029*sin(a)))
                self.oval(v,(.011,.012,.012),skin)
                if prev is not None:self.tube(0,prev,v,.011,skin)
                prev=v
        self.limb(p+Vector((-side*.05,.02,0)),p+Vector((-side*.03,-.022,-.025)),.017,.014,skin)
    def lifter(self,mode):
        from mathutils import Vector
        r=self.r
        skin=mat(r.choice([(.26,.11,.057),(.54,.31,.19),(.13,.052,.027),(.69,.41,.3)]),rough=.5,texture=116)
        shirt=mat(r.choice([(.018,.023,.032),(.11,.14,.18),(.48,.042,.028),(.015,.08,.31),(.02,.21,.09),(.59,.63,.68)]),rough=.76,texture=188)
        shorts=mat((.026,.036,.053),rough=.84,texture=115)
        shoes=r.choice([self.paint[6],self.paint[0]])
        hip=(0,.14,.94); shoulder=(0,.14,1.48)
        low=r.uniform(.02,.35)
        if mode in ['squat','unloaded']:
            hip=(0,.33,.99-low); shoulder=(0,-.075,1.48-low)
            grip=(.43,0,1.45-low)
        elif mode=='deadlift':
            hip=(0,.41,.73+low*.47); shoulder=(0,0,.94+low)
            grip=(.32,0,.255+low)
        elif mode=='bench_press':
            hip=(0,-.59,.555); shoulder=(0,-.025,.59)
            grip=(.42,0,.78+low)
        elif mode=='hang':
            hip=(0,.08,1.09); shoulder=(0,0,1.62)
            grip=(.39,0,2.24)
        elif mode=='swing':
            hip=(0,.31,.83); shoulder=(0,.025,1.35)
            grip=(.055,-.51,1.02+low)
        elif mode=='press': grip=(.335,0,1.74+low)
        elif mode=='curl': grip=(.31,-.21,.94+low)
        else: grip=(.18,-.31,1.17+low*.45)
        hip,shoulder=Vector(hip),Vector(shoulder)
        axis=(shoulder-hip).normalized()
        rotation=axis.to_track_quat('Z','Y').to_euler()
        self.oval(hip,(.191,.118,.137),shorts,rotation)
        for t,w,d,h in [(.34,.16,.115,.224),(.73,.217,.134,.216),(.9,.244,.113,.105)]:
            self.oval(hip.lerp(shoulder,t),(w,d,h),shirt,rotation)
        head=shoulder+axis*.226
        self.tube(0,shoulder,head,.064,skin)
        self.oval(head,(.092,.102,.127),skin,rotation)
        self.oval(head+axis*.076,(.096,.102,.062),self.rubber,rotation)
        face=Vector((0,-axis.z,axis.y))
        self.oval(head+face*.099-axis*.01,(.016,.021,.021),skin,rotation)
        move=[]
        for s in SIDES:
            self.oval(head+face*.093+Vector((s*.034,0,0))+axis*.017,(.011,.009,.007),self.rubber,rotation)
            root=hip+Vector((s*.108,0,0))
            ankle=(s*.205,.105,.101)
            knee=(s*.19,.034,.54)
            if mode in ['deadlift','squat','swing']:
                knee=(s*.212,-.068,.495-low*.18)
            elif mode=='bench_press':
                knee=(s*.31,-.95,.47); ankle=(s*.31,-.96,.095)
            elif mode=='hang':
                knee=(s*.145,-.045,.662); ankle=(s*.105,.264,.326)
            self.limb(root,knee,.102,.065,skin)
            self.limb(root,root.lerp(Vector(knee),.66),.117,.092,shorts)
            self.limb(knee,ankle,.07,.044,skin)
            self.oval((ankle[0],ankle[1]-.065,ankle[2]-.044),(.064,.146,.054),shoes)
            self.oval((ankle[0],ankle[1]-.069,ankle[2]-.081),(.067,.148,.018),self.paint[6])
            for j in range(3):
                yy=ankle[1]-.041-.023*j
                self.tube(0,(ankle[0]-.028,yy,ankle[2]+.004),(ankle[0]+.028,yy-.01,ankle[2]+.004),.003,self.rubber)
            a=shoulder+Vector((s*.206,0,0))
            wrist=Vector((s*grip[0],*grip[1:]))
            # Find the elbow on the two-link arm with an exercise-specific pole.
            direction=(wrist-a).normalized()
            pole=Vector((s*.23,.53,-1))
            if mode=='bench_press':pole=Vector((s,0,-.4))
            if mode=='hang':pole=Vector((s,.42,0))
            bend=(pole-pole.dot(direction)*direction).normalized()
            elbow=(wrist+a)/2+bend*math.sqrt(max(.0001,.345**2-(wrist-a).length_squared/4))
            self.limb(a,elbow,.066,.045,skin)
            self.limb(a,a.lerp(elbow,.35),.081,.067,shirt)
            start=len(self.objects)
            self.limb(elbow,wrist,.053,.032,skin)
            self.grip_hand(wrist,s,skin)
            move.extend(self.objects[start:])
        start=len(self.objects)
        x,y,z=grip
        if mode in ['squat','deadlift','bench_press','unloaded']:
            self.bar(z,mode!='unloaded')
        elif mode in ['press','curl']:
            for s in SIDES:self.dumbbell(x*s,y,z)
        elif mode=='hang':
            tag=self.label(5)
            self.rod(tag,(0,y,z),.018,1.31,self.grip)
            for s in SIDES:
                self.rod(tag,(s*.39,y,z),.02,.23,self.rubber)
                self.tube(0,(s*.59,y,z),(s*.59,.39,z),.029,self.frame)
        elif mode=='swing':
            tag=self.label(3)
            self.oval((0,y,z-.196),(.127,.117,.12),self.iron,tag=tag)
            self.rod(tag,(0,y,z),.017,.218,self.grip)
            for s in SIDES:self.tube(tag,(s*.109,y,z),(s*.073,y,z-.143),.018,self.iron)
            self.rod(tag,(0,y-.11,z-.196),.046,.012,self.paint[2],Y)
        else:
            tag=self.label(6)
            self.rod(tag,(0,y,z),.015,.51,self.steel)
            for s in SIDES:
                self.rod(tag,(s*x,y,z),.022,.141,self.rubber)
                self.tube(tag,(s*.096,y,z),(0,y-.16,z+.05),.011,self.steel)
            self.tube(0,(0,y-.16,z+.05),(0,-1.72,2.8),.004,self.iron)
            self.rod(0,(0,-1.72,2.8),.068,.024,self.iron)
        move.extend(self.objects[start:])
        self.speed=0.
        if mode not in ['hang','cable'] and self.r.random()<.72:
            self.speed=r.uniform(.31,1.26)
            # Parent parts with identical translation for accurate streaks and ID mattes.
            import bpy
            obj=bpy.data.objects.new('Movement',None)
            self.objects.append(obj);self.scene.collection.objects.link(obj)
            for part in move:part.parent=obj
            for f in [0,2]:
                obj.location.z=(f-1)*self.speed/24
                obj.keyframe_insert(data_path='location',frame=f)
            for layer in obj.animation_data.action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        for curve in bag.fcurves:
                            for point in curve.keyframe_points:point.interpolation='LINEAR'
        return Vector((x,y,z))
    def render(self,index,path):
        import bpy
        from mathutils import Vector
        for obj in self.objects:
            lamp=obj.data if obj.type=='LIGHT' else None
            bpy.data.objects.remove(obj,do_unlink=True)
            if lamp: bpy.data.lights.remove(lamp)
        for action in list(bpy.data.actions):
            if action.users==0: bpy.data.actions.remove(action)
        self.objects=[]; self.labels=[]
        self.r=r=random.Random(self.opt['seed']+index)
        self.frame=r.choice(self.paint[:4])
        self.mode=mode=MODES[index%len(MODES)]
        self.room()
        self.speed=0.
        if mode in ['squat','bench_press','hang','empty','unloaded']:self.cage(0,.39)
        if mode in ['bench_press','plate_tree']:self.bench()
        if mode!='empty' and (mode=='plate_tree' or r.random()<.55):
            x=r.choice(SIDES)*r.uniform(.94,1.58)
            self.part(0,(x,1.33,.63),(.08,.08,1.26),self.frame)
            self.part(0,(x,1.33,.044),(.6,.63,.088),self.frame)
            for z in [.296,.87]:
                self.rod(0,(x,1.131,z),.024,.421,self.steel,Y)
                for i in range(r.randint(1,3)):self.plate(x,1.24-i*.086,z,.225,.068,r.choice(self.paint[2:6]),Y)
        focus=Vector((0,0,1.04))
        if mode not in ['empty','plate_tree']:
            grip=self.lifter(mode)
            focus.z=.52*grip.z+.48
        portrait=bool((index//len(MODES)+index)%2)
        size=self.opt['size']
        w,h=(size*9//16,size) if portrait else (size,size*9//16)
        scene=self.scene
        scene.render.resolution_x=w; scene.render.resolution_y=h
        near=(index%5==0 and mode not in ['empty','plate_tree'])
        distance=r.uniform(1.23,1.7) if near else r.uniform(1.83,3.66)
        yaw=r.uniform(-1.31,1.31)
        if mode in ['squat','unloaded','deadlift','bench_press'] and (index//len(MODES)+index)%3==0:
            yaw=r.choice(SIDES)*r.uniform(1.11,1.54)
        if near:
            focus=grip.copy()
            focus.x*=1 if yaw>=0 else -1
        height=r.uniform(.5,1.4) if not near else min(1.4,max(.5,focus.z+r.uniform(-.28,.28)))
        cam=self.camera
        cam.location=(distance*sin(yaw),-distance*cos(yaw),height)
        focus.x+=r.uniform(-.12,.12)
        focus.z+=r.uniform(-.105,.105)
        cam.rotation_euler=(focus-cam.location).to_track_quat('-Z','Y').to_euler()
        cam.data.lens=r.uniform(18,25) if portrait else r.uniform(16,22)
        scene.render.filepath=str(path)
        scene.cycles.seed=(self.opt['seed']+index)%2147483647
        scene.frame_set(1)
        bpy.ops.render.render(write_still=True)
        return dict(index=index,mode=mode,labels=self.labels,distance_m=distance,height_m=height,
                    lens_mm=cam.data.lens,near=near,yaw=yaw,speed_mps=self.speed,devices=self.devices)

def blender_main(work):
    opt=json.loads((work/'config.json').read_text())
    gym=Gym(opt)
    for i in opt['jobs']:
        start=time.monotonic()
        row=gym.render(i,work/f'{i}.exr')
        row['render_seconds']=time.monotonic()-start
        print('RENDERED '+json.dumps(row),flush=True)
if __name__=='__main__' and 'bpy' in sys.modules:
    blender_main(Path(sys.argv[-1]))

def extract(path,row,folder,seed):
    import cv2, OpenEXR
    data=OpenEXR.File(str(path),separate_channels=True)
    parts={key.split('ViewLayer.')[-1]:ch.pixels for part in data.parts for key,ch in part.channels.items()}
    manifest=json.loads(next(v for k,v in data.header().items() if k.endswith('/manifest')))
    rgb=np.stack([parts['Combined.'+s] for s in 'BGR'],2)
    h,w=rgb.shape[:2]; idx=row['index']
    rng=np.random.default_rng(seed+idx)
    y,x=np.indices((h,w),np.float32)
    x-=w/2; y-=h/2
    distortion=float(rng.uniform(-.036,.028))
    factor=1+distortion*(x*x+y*y)/(max(w,h)/2)**2
    mx=x*factor+w/2; my=y*factor+h/2
    def warp(a,mode=cv2.INTER_NEAREST):
        return cv2.remap(a,mx,my,mode,borderMode=cv2.BORDER_REPLICATE)
    # Each pair of channels is one object ID and its coverage. Accumulate
    # coverage over all six slots before thresholding by physical instance.
    table={0:0}
    for key,value in manifest.items():
        if not key.startswith('instance_'): continue
        bits=int(value,16)
        if (bits>>23)&255 in (0,255):bits^=1<<23
        if bits in table: raise ValueError('Cryptomatte ID collision')
        table[bits]=int(key.split('_')[1])
    ids=np.array(sorted(table),np.uint32)
    lookup=np.array([table[i] for i in ids],np.uint16)
    masks={}
    for rank in range(3):
        for key,val in [('r','g'),('b','a')]:
            channel=f'CryptoObject{rank:02}.'
            bits=parts[channel+key].view(np.uint32)
            weight=parts[channel+val]
            active=(weight>0)&(bits!=0)
            slot=np.searchsorted(ids,bits[active])
            if (slot>=len(ids)).any() or not np.all(ids[slot]==bits[active]): raise ValueError('Unknown instance')
            lab=lookup[slot]
            pos=np.flatnonzero(active)
            for tag in np.unique(lab):
                if tag==0:continue
                tag=int(tag)
                if tag not in masks:masks[tag]=np.zeros((h,w),np.float32)
                chosen=pos[lab==tag]
                masks[tag].flat[chosen]+=weight.flat[chosen]
    boxes=[]
    for tag,mask in sorted(masks.items()):
        ys,xs=np.where(warp(mask)>=.25)
        if len(xs)<4:continue
        bbox=[int(xs.min()),int(ys.min()),int(np.ptp(xs))+1,int(np.ptp(ys))+1]
        boxes.append(dict(image_id=idx,category_id=row['labels'][tag-1],bbox=bbox,
                          area=bbox[2]*bbox[3],iscrowd=0,visible_pixels=len(xs),instance_id=tag))
    if (row['mode']=='empty')!= (len(boxes)==0): raise ValueError(f"unexpected scene content {row}")
    linear=warp(np.maximum(rgb,0),cv2.INTER_LINEAR)
    film=linear*(2.51*linear+.03)/(linear*(2.43*linear+.59)+.14)
    output=np.clip(film,0,1)**(1/2.2)
    output+=rng.normal(0,rng.uniform(.002,.011),(h,w,1)).astype(np.float32)
    name=f'{idx:07}.png'
    if not cv2.imwrite(str(folder/name),np.rint(255*np.clip(output,0,1)).astype('uint8')):raise OSError(name)
    return dict(id=idx,file_name=name,width=w,height=h,distortion=distortion,**row),boxes

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--blender',default='/Applications/Blender.app/Contents/MacOS/Blender' if sys.platform=='darwin' else 'blender')
    parser.add_argument('--engine',choices=['CYCLES'],default='CYCLES')
    parser.add_argument('--device',choices=['OPTIX','METAL','CPU'],default='CPU')
    parser.add_argument('--count',type=int,default=24)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--seed',type=int,default=20261216)
    parser.add_argument('--size',type=int,default=960)
    parser.add_argument('--samples',type=int,default=32)
    parser.add_argument('--threads',type=int,default=0)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.size%16 or args.size<256 or min(args.samples,args.count)<1 or min(args.start,args.seed,args.threads)<0:parser.error('Invalid range or image size')
    out=args.output.resolve()
    cfg={k:v for k,v in vars(args).items() if k not in ['output','resume']}
    import hashlib
    cfg['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        if not args.resume or json.loads((out/'run.json').read_text())!=cfg:raise ValueError('Use a fresh output folder or --resume with same parameters')
    (out/'run.json').write_text(json.dumps(cfg,indent=2))
    images=out/'images'; images.mkdir(exist_ok=True)
    records=out/'records'; records.mkdir(exist_ok=True)
    jobs=range(args.start,args.start+args.count)
    todo=[i for i in jobs if not ((records/f'{i}.json').exists() and (images/f'{i:07}.png').exists())]
    started=time.monotonic()
    with tempfile.TemporaryDirectory(dir=out) as work:
        work=Path(work)
        (work/'config.json').write_text(json.dumps(dict(**cfg,jobs=todo)))
        cmd=[args.blender,'-b','--factory-startup','-t',str(args.threads),'--python-exit-code','1','-P',str(Path(__file__).resolve()),'--',str(work)]
        if todo:
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=dict(os.environ,TMPDIR=str(work))) as proc:
                try:
                    for line in proc.stdout:
                        if not line.startswith('RENDERED '):
                            print(line.strip(),flush=True);continue
                        row=json.loads(line[9:]);i=row['index']
                        path=work/f'{i}.exr'
                        image,boxes=extract(path,row,images,args.seed)
                        (work/'checkpoint').write_text(json.dumps([image,boxes]))
                        (work/'checkpoint').replace(records/f'{i}.json')
                        path.unlink()
                        print(i,row['mode'],round(row['render_seconds'],3),len(boxes),flush=True)
                    if proc.wait():raise RuntimeError('Cycles failed')
                finally:
                    if proc.poll() is None:proc.terminate()
    coco=dict(images=[],annotations=[],categories=[dict(id=i,name=n) for i,n in enumerate(CLASSES)],info=cfg)
    for i in jobs:
        image,boxes=json.loads((records/f'{i}.json').read_text())
        coco['images'].append(image)
        for a in boxes:coco['annotations'].append(dict(id=len(coco['annotations'])+1,**a))
    (out/'instances.json').write_text(json.dumps(coco))
    elapsed=time.monotonic()-started
    stats=dict(elapsed_seconds=elapsed,new_frames=len(todo),seconds_per_frame=elapsed/len(todo) if todo else None,
               median_render_seconds=float(np.median([i['render_seconds'] for i in coco['images']])),
               devices=coco['images'][0]['devices'],classes=np.bincount([a['category_id'] for a in coco['annotations']],minlength=8).tolist())
    print(stats)
    if todo:(out/'timing.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__' and 'bpy' not in sys.modules:main()
