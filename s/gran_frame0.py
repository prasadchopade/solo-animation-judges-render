# THE FRIDAY ROBBER, frame 0, the poster: the grandmother on tiptoe at the bank's counter, the banana held up like a pistol (her
# index finger along it) at the teller's two gloves, both hands up; her grin the brightest thing in the frame; behind her the tall
# dressing mirror shows her back and the handbag with the two mugs in it (the clue). The master's theatre and light, closer.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import gran_head as GH, gran_body as GB, props as P, flats as F, theatre as T
A = bl.args(w=1080, h=1920, spp=72, name='frame0', detail=1.0, fur=1.0, lens=56.0, bag=.95, ban=1.25, bx=.40, by=.55, hx=-.36, hy=-.62, yaw=55.0, look=-24.0,
            mx=-1.15, my=.30, cx=-.08, cy=-6.6, cz=2.30, tx=-.04, tz=1.75, face=1.0, glove=.72)
bl.reset(); R = math.radians
CAM = np.array([A['cx'], A['cy'], A['cz']]); TGT = np.array([A['tx'], 0.0, A['tz']])
m = T.build(T.materials(), tuple(CAM), foot_power=26)
pm = P.materials(m)
# the bank, close behind her; its bell moved along the counter to her end; the teller's gloves up, both in the frame
BL = np.array([A['bx'], A['by'], 0]); bank, binfo = F.bank(pm, m, y=.30, bell_x=-.45, lamp=10.0); bank.location = tuple(BL)
P.teller(pm, 'up', tuple(np.array(binfo['sill']) + BL), tuple(np.array(binfo['bell_top']) + BL), fuzz=3000)
gm = bpy.data.materials.get('p_glove')                                  # the gloves a little greyer than her face: her grin is the brightest thing
if gm is not None and A['glove'] < 1:
    nt = gm.node_tree; pb = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'); src = pb.inputs['Base Color'].links[0].from_socket
    mx_ = nt.nodes.new('ShaderNodeMix'); mx_.data_type = 'RGBA'; mx_.blend_type = 'MULTIPLY'; mx_.inputs[0].default_value = 1.0
    nt.links.new(src, mx_.inputs[6]); mx_.inputs[7].default_value = (A['glove'],) * 3 + (1,); nt.links.new(mx_.outputs[2], pb.inputs['Base Color'])
# her: on tiptoe, the banana up like a pistol, grinning round at us; the bag on her near arm, its front (her chipped mug) to us
hr = list(GH.POSE['robber']); hr[2] += A['look']
root, info = GB.build(GH.expr('robber'), 'rob', mask='bandit', detail=A['detail'], fur=A['fur'], headrot=tuple(hr), bag_sc=A['bag'], bag_yaw=-A['yaw'], ban_sc=A['ban'])
HER = np.array([A['hx'], A['hy'], 0]); root.location = tuple(HER); root.rotation_euler = (0, 0, R(A['yaw']))
bpy.context.view_layer.update()
try:
    bag = np.array(info['bag'].matrix_world.translation) + np.array([0, 0, .30])
    face = np.array(info['head'].matrix_world.translation)
except Exception:                                                     # (outside Blender, for a dry run)
    bag = HER + np.array([-.40, .05, .45]); face = HER + np.array([0, 0, 1.59])
# the dressing mirror, upstage left of her, turned so that we see the bag (and her back) in it
MIR = np.array([A['mx'], A['my'], 0.0])
T.cheval(m, MIR, CAM, bag, w=1.06, z0=.18, z1=3.22, power=0, bulb_gap=.32, bevel=.045, spots=True, glare=.03)
# light: her face the brightest thing; the master's follow spot, the curtain's glow, two rims; a touch of light on the bag for the
# mirror, and a glossy-only strip so the enamel reads white in it
bl.world((.030, .030, .045), .40)
bl.light('SPOT', tuple(face + np.array([-1.5, -3.6, 1.9])), tuple(face), 1100 * A['face'], bl.kelvin(4100), .14, spot=10, blend=.55, name='face_key')
bl.light('SPOT', (-1.6, -9.8, 6.2), tuple(HER + [.05, 0, .95]), 4200, bl.kelvin(4300), .16, spot=17, blend=.35, name='follow')
bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 380, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
bl.light('AREA', (-3.0, -4.6, 2.6), tuple(face), 60, bl.kelvin(4200), 1.2, name='side_fill')
bl.light('AREA', (1.9, 2.0, 4.4), tuple(face), 170, bl.kelvin(4600), 1.0, name='rim_cool')
bl.light('AREA', (-2.4, 2.0, 2.9), tuple(face), 130, (1, .36, .22), .9, name='rim_red')
mf = bl.light('AREA', tuple(MIR + (bag - MIR) * .45 + np.array([0, 0, 1.0])), tuple(bag), 34, bl.kelvin(4600), .9, name='mirror_fill'); mf.visible_glossy = False
ls = bl.light('AREA', tuple(MIR + (bag - MIR) * .55 + np.array([0, 0, -.15])), tuple(bag), 14, bl.kelvin(5200), .9, size_y=.05, name='low_strip'); ls.visible_diffuse = False
for o in bpy.data.objects:                                              # she's three-quarters to us: thin glass, so both eyes read
    if o.name.startswith('g_lensM'): o.hide_render = True
    if o.name.startswith('g_lensT'): o.hide_render = False
bl.camera(tuple(CAM), tuple(TGT), A['lens'], fstop=4.5, focus=tuple(face))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
