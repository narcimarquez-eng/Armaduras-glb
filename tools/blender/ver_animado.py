# ver_animado.py: pinta un .glb descargado en mitad de una animación, como lo vería otro programa
# python ver_animado.py personaje.glb prefijo_salida "run:.3,crouch:.5" [angulos]   (necesita bpy)
import bpy,sys,math,os
from mathutils import Vector
g,out,casos=sys.argv[1:4]; ang=[float(a) for a in (sys.argv[4] if len(sys.argv)>4 else '25').split(',')]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=g)
sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=10; sc.cycles.use_denoising=False; sc.cycles.device='CPU'; sc.render.resolution_x,sc.render.resolution_y=(int(q) for q in os.environ.get('RES','380x620').split('x'))
sc.view_settings.view_transform='Standard'; w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.35,.37,.42,1); w.node_tree.nodes['Background'].inputs[1].default_value=.9
s=bpy.data.objects.new('s',bpy.data.lights.new('s','SUN')); s.data.energy=2.6; s.rotation_euler=(.9,.2,.5); sc.collection.objects.link(s)
c=bpy.data.objects.new('c',bpy.data.cameras.new('c')); sc.collection.objects.link(c); sc.camera=c; c.data.lens=60; Y=float(os.environ.get('Y','.95')); D=float(os.environ.get('D','4.6'))
def pon(nom,f):
    tot=None
    for o in bpy.data.objects:
        ad=o.animation_data
        if not ad: continue
        for t in ad.nla_tracks:
            on=t.name==nom; t.mute=not on
            if on: a=t.strips[0]; tot=(a.frame_start,a.frame_end)
        ad.action=None
    if tot: q=tot[0]+(tot[1]-tot[0])*f; sc.frame_set(int(q),subframe=q%1)
    return tot
i=0
for cs in casos.split(','):
    n,f=cs.split(':'); t=pon(n,float(f)); print(n,t)
    for a in ang:
        r=math.radians(a); p=Vector((math.sin(r)*D,-math.cos(r)*D,Y)); c.location=p; c.rotation_euler=(Vector((0,0,Y))-p).to_track_quat('-Z','Y').to_euler(); sc.render.filepath=f'{out}_{i}.png'; i+=1; bpy.ops.render.render(write_still=True)
