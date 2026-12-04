# THE FRIDAY ROBBER, frame 0: the bank's counter, the grandmother on tiptoe with the banana up at the teller's two gloves, and
# the tall dressing mirror behind her showing her back: the bun, the knot and its loose ends, the cardigan, and the handbag on
# her far arm with the two mugs in it (the clue: we can't see them, the mirror can). The master's theatre and light.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import gran_head as GH, gran_body as GB, props as P, flats as F, theatre as T
A = bl.args(w=1080, h=1920, spp=64, name='frame0', detail=1.0, fur=1.0, lens=96.0, bag=.80, mx=-1.42, my=.95, cx=-.42, cz=1.36, yaw=35.0, look=4.0, hx=-.48, hy=-.18)
bl.reset(); R = math.radians
CAM = np.array([A['cx'], -12.0, 1.62]); TGT = np.array([A['cx'], 0.0, A['cz']])
m = T.build(T.materials(), tuple(CAM), foot_power=26)
pm = P.materials(m)
# the bank, at stage right, facing us; the teller's gloves up at its window
BL = np.array([1.02, .25, 0]); bank, binfo = F.bank(pm, m, y=.30, lamp=12.0); bank.location = tuple(BL)
P.teller(pm, 'up', tuple(np.array(binfo['sill']) + BL), tuple(np.array(binfo['bell_top']) + BL), fuzz=3000)
# her, at the end of its counter, turned to the window, on tiptoe, the banana up; her head turned back to us
hr = list(GH.POSE['robber']); hr[2] += A['look']
root, info = GB.build(GH.expr('robber'), 'rob', mask='bandit', detail=A['detail'], fur=A['fur'], headrot=tuple(hr), bag_sc=A['bag'])
HER = np.array([A['hx'], A['hy'], 0]); root.location = tuple(HER); root.rotation_euler = (0, 0, R(A['yaw']))
bpy.context.view_layer.update()
try:
    bag = np.array(info['bag'].matrix_world.translation) + np.array([0, 0, .32])
except Exception:                                                     # (outside Blender, for a dry run)
    bag = HER + np.array([-.40, .05, .45])
# the dressing mirror, upstage left of her, turned so that we see her bag (and her back) in the middle of it
MIR = np.array([A['mx'], A['my'], 0.0])
T.cheval(m, MIR, CAM, bag, w=1.06, z0=.18, z1=3.22, power=0, bulb_gap=.32, bevel=.045, spots=True, glare=.03)
# light: the master's follow spot on her, the curtain's glow, two rims, a fill; a soft light by the mirror on her back and the
# mugs (seen only in the glass), and a low glossy-only strip so the enamel reads white in the mirror
bl.world((.030, .030, .045), .42)
her = HER + np.array([0, 0, 1.15])
bl.light('SPOT', (-1.6, -9.8, 6.2), tuple(her + [.12, 0, .45]), 6300, bl.kelvin(4300), .16, spot=26, blend=.25, name='follow')
bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
bl.light('AREA', (-3.0, -4.6, 2.6), tuple(her), 85, bl.kelvin(4200), 1.2, name='side_fill')
bl.light('AREA', (1.9, 2.0, 4.4), tuple(her), 200, bl.kelvin(4600), 1.0, name='rim_cool')
bl.light('AREA', (-2.4, 2.0, 2.9), tuple(her), 150, (1, .36, .22), .9, name='rim_red')
mf = bl.light('AREA', tuple(MIR + (bag - MIR) * .45 + np.array([0, 0, 1.2])), tuple(bag + [0, 0, .5]), 70, bl.kelvin(4400), 1.0, name='mirror_fill'); mf.visible_glossy = False
ls = bl.light('AREA', tuple(MIR + (bag - MIR) * .55 + np.array([0, 0, -.15])), tuple(bag), 18, bl.kelvin(5200), .9, size_y=.05, name='low_strip'); ls.visible_diffuse = False
bl.light('AREA', (1.2, -2.4, 2.4), (1.0, .2, 2.0), 50, bl.kelvin(4300), .9, name='window_key')
for o in bpy.data.objects:                                              # she's three-quarters to us: thin glass, so both eyes read
    if o.name.startswith('g_lensM'): o.hide_render = True
    if o.name.startswith('g_lensT'): o.hide_render = False
bl.camera(tuple(CAM), tuple(TGT), A['lens'], fstop=6.0, focus=tuple(her))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
