# THE FRIDAY ROBBER, frame 0, the poster: the grandmother big in the front, at the bank's counter, the banana held level at the
# teller like a pistol (her index finger along it), against the counter's dark front; the teller's two gloves up in the window
# just above; her handbag on her arm with the two mugs in it, tilted apart (the clue). The master's theatre and light, closer.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import gran, gran_head as GH, gran_body as GB, props as P, flats as F, theatre as T
A = bl.args(w=1080, h=1920, spp=72, name='frame0', detail=1.0, fur=1.0, lens=40.0, bag=.95, ban=1.15, bx=.60, by=1.018, bz=-.30, hx=-.40, hy=-1.05, yaw=82.0,
            cx=.02, cy=-4.8, cz=2.05, tx=.06, tz=1.40, face=1.0, glove=.72, bell=.40, reach=.44, rise=.18, strap=1.0, rest=.093, hook_at=.60,
            mug_lean=10.0, wools='R', brows='arch', fins=1, mirror=0, foot=14.0, fstop=6.3, seat=0)      # (the readers picked raspberry; glasses as tested)
GH.OPTS.update(brows=A['brows'], fins=bool(A['fins']), seat=bool(A['seat']))
bl.reset(); R = math.radians
CAM = np.array([A['cx'], A['cy'], A['cz']]); TGT = np.array([A['tx'], 0.0, A['tz']])
m = T.build(T.materials(), tuple(CAM), foot_power=A['foot'], boards='calm', apron='plain')      # the film's one floor
pm = P.materials(m)
# the bank, cheated nearer and lower behind her; its bell along the counter; the teller's gloves up
BL = np.array([A['bx'], A['by'], A['bz']]); bank, binfo = F.bank(pm, m, y=.30, bell_x=A['bell'], lamp=10.0); bank.location = tuple(BL)
SILL, BELL = np.array(binfo['sill']) + BL, np.array(binfo['bell_top']) + BL
P.teller(pm, 'up', tuple(SILL), tuple(BELL), fuzz=3000)
gm = bpy.data.materials.get('p_glove')                                  # the gloves a little greyer than her face: her grin is the brightest thing
if gm is not None and A['glove'] < 1:
    nt = gm.node_tree; pb = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    if pb is not None and pb.inputs['Base Color'].links:
        src = pb.inputs['Base Color'].links[0].from_socket
        mx_ = nt.nodes.new('ShaderNodeMix'); mx_.data_type = 'RGBA'; mx_.blend_type = 'MULTIPLY'; mx_.inputs[0].default_value = 1.0
        nt.links.new(src, mx_.inputs[6]); mx_.inputs[7].default_value = (A['glove'],) * 3 + (1,); nt.links.new(mx_.outputs[2], pb.inputs['Base Color'])


def arm(reach, rise, yaw, out=.10, l1=.27, l2=.30):
    """Her banana arm: the fist reach along the screen's x (in her body's frame) and rise above her shoulder; the elbow down and out."""
    sh = np.array([.29, .045, 1.005]); y_ = R(yaw); side = np.array([math.cos(y_), -math.sin(y_), 0.0])
    wr = sh + side * reach + np.array([0, 0, rise]); d = wr - sh; L = np.linalg.norm(d); L = min(L, l1 + l2 - .011)
    a = (l1 ** 2 - l2 ** 2 + L ** 2) / (2 * L); h = math.sqrt(max(l1 ** 2 - a ** 2, 0)); dn = d / np.linalg.norm(d)
    pole = np.array([out, .10, -1.0]); pole = pole - (pole @ dn) * dn; pole /= np.linalg.norm(pole)
    return tuple(sh + dn * a + pole * h), tuple(sh + dn * L), tuple(side)


# her: on tiptoe, the banana level at the teller, grinning round at us; the bag on her near arm, the mugs tilted apart in it
el_, wr_, aim_ = arm(A['reach'], A['rise'], A['yaw'])
hr = list(GH.POSE['robber']); hr[2] += -24.0 - (A['yaw'] - 55.0)          # her body turns to the bank; her face keeps its angle to us
hm = GB.materials()                                                   # her materials (the wool switch needs her knit and fuzz)
root, info = GB.build(GH.expr('robber'), 'rob', mask='bandit', detail=A['detail'], fur=A['fur'], headrot=tuple(hr), m=hm, bag_sc=A['bag'], bag_yaw=-A['yaw'], ban_sc=A['ban'],
                      strap=A['strap'], rest=A['rest'], hook_at=A['hook_at'], mug_lean=A['mug_lean'], gun=dict(el=el_, wr=wr_, aim=aim_, back=(0, 0, 1.0)))
HER = np.array([A['hx'], A['hy'], 0]); root.location = tuple(HER); root.rotation_euler = (0, 0, R(A['yaw']))
bpy.context.view_layer.update()


def centre(prefixes, fallback):
    try:
        pts = [o.matrix_world @ Vector(c) for o in bpy.data.objects if o.name.startswith(prefixes) for c in o.bound_box]
        return np.array(sum(pts, Vector()) / len(pts)) if pts else fallback
    except Exception:
        return fallback


try:
    bag = np.array(info['bag'].matrix_world.translation) + np.array([0, 0, .30])
    face = np.array(info['head'].matrix_world.translation)
except Exception:                                                     # (outside Blender, for a dry run)
    bag = HER + np.array([-.40, .05, .45]); face = HER + np.array([0, 0, 1.59])
banc = centre(('gran_banana',), face + np.array([.5, 0, 0])); bunc = centre(('g_bun',), face + np.array([-.1, .1, .3]))
if A['mirror']:                                                       # (the dressing mirror stays out of frame 0: its sliver read as a pipe)
    MIR = np.array([-1.15, .30, 0.0])
    T.cheval(m, MIR, CAM, np.array([-3.4, 3.0, 0.0]), w=1.06, z0=.18, z1=3.22, power=0, bulb_gap=.32, bevel=.045, spots=True, glare=.03)
# light: her face the brightest thing; the master's follow spot, the curtain's glow, two rims; a rim on the banana and on her bun;
# a touch of light on the bag, and a glossy-only strip so the enamel reads white
bl.world((.030, .030, .045), .40)
bl.light('SPOT', tuple(face + np.array([-1.5, -3.6, 1.9])), tuple(face), 1100 * A['face'], bl.kelvin(4100), .14, spot=10, blend=.55, name='face_key')
bl.light('SPOT', (-1.6, -9.8, 6.2), tuple(HER + [.05, 0, .95]), 4200, bl.kelvin(4300), .16, spot=17, blend=.35, name='follow')
bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 380, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
bl.light('AREA', (-3.0, -4.6, 2.6), tuple(face), 60, bl.kelvin(4200), 1.2, name='side_fill')
bl.light('AREA', (1.9, 2.0, 4.4), tuple(face), 170, bl.kelvin(4600), 1.0, name='rim_cool')
rr = bl.light('AREA', (-2.4, 2.0, 2.9), tuple(face), 130, (1, .36, .22), .9, name='rim_red'); rr.visible_glossy = False
bl.light('SPOT', tuple(banc + np.array([.25, 1.6, 1.5])), tuple(banc), 260, bl.kelvin(5200), .10, spot=9, blend=.5, name='banana_rim')
bl.light('SPOT', tuple(bunc + np.array([-.9, 1.4, 1.3])), tuple(bunc), 220, bl.kelvin(5600), .10, spot=10, blend=.5, name='bun_rim')
mf = bl.light('AREA', tuple(bag + np.array([-.55, -.75, .9])), tuple(bag), 22, bl.kelvin(4600), .9, name='bag_fill'); mf.visible_glossy = False
ls = bl.light('AREA', tuple(bag + np.array([.10, -.70, -.12])), tuple(bag), 12, bl.kelvin(5200), .9, size_y=.05, name='low_strip'); ls.visible_diffuse = False   # glossy-only: white enamel
for o in bpy.data.objects:                                              # she's three-quarters to us: thin glass, so both eyes read
    if o.name == 'fb' or o.name.startswith('fb.'): o.visible_camera = False; o.visible_glossy = False   # the footlights: their light, not their glare
    if o.name.startswith(('swag', 'fringe', 'braid')): o.hide_render = True                     # no gold tassel poking in at the top
    if o.type == 'MESH' and any(ms.material is not None and 'velvet' in ms.material.name for ms in o.material_slots):
        o.visible_glossy = False                                       # the curtain stays out of her lenses
    if o.name.startswith('g_lensM'): o.hide_render = True
    if o.name.startswith('g_lensT'): o.hide_render = False
cam = bl.camera(tuple(CAM), tuple(TGT), A['lens'], fstop=A['fstop'], focus=tuple(face))


def safe(tag, vis=True):
    """Where what matters lands in the frame, against the safe zone (x <= 950, 269 <= y <= 1536 of 1080 x 1920). Counts what the camera
    sees: mesh and strand points with nothing in front of them (a mug's bottom inside the bag doesn't count). The bag's body and her
    shoes are logged too, as context."""
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = 1080, 1920; bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); eye = Vector(cam.matrix_world.translation)
    def px_(pts):
        q = [world_to_camera_view(sc, cam, Vector([float(v) for v in p])) for p in pts]; xs = [c.x * 1080 for c in q]; ys = [(1 - c.y) * 1920 for c in q]
        return min(xs), min(ys), max(xs), max(ys)
    def seen(p, own):
        d = p - eye; L = d.length; d.normalize(); o = eye.copy(); t = 0.0
        for _ in range(10):
            hit, loc, _n, _i, ob, _m = sc.ray_cast(dg, o, d, distance=max(L - t - 2e-3, 1e-4))
            if not hit: return True
            if ob is None or ob.name.startswith(own + ('g_lens', 'cglare')) or ob.hide_render:
                t += (loc - o).length + 1e-3; o = loc + d * 1e-3; continue
            return False
        return True
    def obox(prefixes, skip=('~',), n=500):
        pts = []
        for o in bpy.data.objects:
            if not o.name.startswith(prefixes) or o.name.startswith(skip) or o.hide_render: continue
            if o.type == 'MESH' and vis:
                ev = o.evaluated_get(dg); me = ev.to_mesh(); nv = len(me.vertices)
                if nv:
                    co = np.empty(nv * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)[::max(1, nv // n)]
                    mw = np.array(o.matrix_world); co = co @ mw[:3, :3].T + mw[:3, 3]
                    pts += [p for p in (Vector(c.tolist()) for c in co) if seen(p, prefixes)]
                ev.to_mesh_clear()
            elif o.type == 'CURVES' and vis:                        # fuzz and hair: their own points, not their box
                try:
                    at_ = o.data.attributes['position'].data; co = np.empty(len(at_) * 3, np.float32); at_.foreach_get('vector', co)
                    co = co.reshape(-1, 3); co = co[::max(1, len(co) // n)]; mw = np.array(o.matrix_world); co = co @ mw[:3, :3].T + mw[:3, 3]
                    pts += [p for p in (Vector(c.tolist()) for c in co) if seen(p, prefixes)]
                except Exception:
                    pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
            elif o.type in ('MESH', 'CURVES'): pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
        return px_(pts) if pts else None
    fy = A['by'] + .30
    items = dict(BANK=px_([(A['bx'] + dx, fy, z + A['bz']) for dx in (-.45, .45) for z in (3.45, 3.69)]), gloves=obox(('glove_up', 'sleeve_', 'cuff_')),
                 face=obox(('g_head', 'g_mask', 'g_rim', 'g_bun', 'g_hair')), banana=obox(('gran_banana',)), mugs=obox(('gran_bag_mug',)), bell=obox(('bell',)))
    bad = 0
    for k, b in items.items():
        if b is None: continue
        out = [w for w, c in (('right', b[2] > 950), ('top', b[1] < 269), ('bottom', b[3] > 1536), ('left', b[0] < 0)) if c]; bad += bool(out)
        bl.log(f'SAFE {tag} {k}: x {b[0]:.0f}..{b[2]:.0f} y {b[1]:.0f}..{b[3]:.0f}', 'OUTSIDE ' + ','.join(out) if out else 'inside')
    bl.log(f'SAFE {tag}: {bad} outside' + ('' if vis else ' (boxes, not the visible parts)'))
    for k, b in dict(bag=obox(('gran_bag',), skip=('gran_bag_mug',)), shoes=obox(('g_shoe', 'g_sole', 'g_strap'))).items():
        if b is not None: bl.log(f'SAFE {tag} (context) {k}: x {b[0]:.0f}..{b[2]:.0f} y {b[1]:.0f}..{b[3]:.0f}')


def gloves_b(k=.75):
    """The teller a size smaller, with arms: a white shirt cuff and a dark sleeve, back through the window and down out of sight."""
    for o in list(bpy.data.objects):
        if o.name.startswith('glove_up'): bpy.data.objects.remove(o, do_unlink=True)
    hs = .37 * k; P.teller(pm, 'up', tuple(SILL), tuple(BELL), hs=hs, fuzz=2400)
    sleeve = M.felt('t_sleeve', S.srgb('#1f2538'), scale=4, sheen=.3); cuff = M.plain('t_cuff', S.srgb('#f2eee6'), .55, sheen=.2)
    for left, fp, off, fd, bk, roll in P.TELLER['up']:
        Y = np.asarray(fd, float); Y /= np.linalg.norm(Y); pos = SILL + np.asarray(off, float); c0 = pos - Y * .93 * hs
        bl.tube_mesh('cuff_t', [c0 + Y * .01, c0 - Y * .055], .100 * k / .75, cuff, seg=24)
        path = S.catmull([c0 - Y * .05, c0 - Y * .16, c0 + np.array([0, .20, -.22]), np.array([c0[0] * .9 + SILL[0] * .1, SILL[1] + .32, SILL[2] - .26])], 8)
        bl.tube_mesh('sleeve_t', path, .093 * k / .75, sleeve, seg=24)


gloves_b()
wool = gran.wool_switch(hm)
for v in A['wools']:
    wool('black' if v == 'K' else 'rasp')
    try:
        safe(v)
    except Exception as ex:                                              # the check never stops the picture
        bl.log('SAFE check failed:', repr(ex))
        try:
            safe(v, vis=False)
        except Exception as ex2:
            bl.log('SAFE box check failed:', repr(ex2))
    bl.render(f"out/{A['name']}_{v}", A['w'], A['h'], A['spp'])
