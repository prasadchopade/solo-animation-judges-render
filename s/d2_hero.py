# Direction 2, the hero still: a midnight arena. One giant eye of light behind a vinyl toy; a black glass floor.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, faces
from d2 import toyman as TM, judges as J
from d1 import theatre as T
A = bl.args(w=540, h=960, spp=48, name='d2', detail=.8, e='oath', fstop=3.2, crop='', view='hero')
bl.reset()
CAM = np.array([0.0, -12.0, 2.1]); TGT = np.array([0.0, 0.0, .72]); LENS = 66.0
fwd = (TGT - CAM) / np.linalg.norm(TGT - CAM); right = np.array([1.0, 0, 0]); up = np.cross(right, fwd); FPX = 1080 * LENS / 24


def px(x, y, d):
    return CAM + fwd * d + right * ((x - 540) / FPX * d) + up * ((960 - y) / FPX * d)


# ------------------------------------------------------------------ the eye: a wall of LED dots
def eye_image(n=1500):
    yy, xx = np.mgrid[0:n, 0:n] / n * 2 - 1; r = np.hypot(xx, yy); a = np.arctan2(yy, xx)
    k = 190; cx, cy = (np.floor(xx * k / 2) + .5) / (k / 2), (np.floor(yy * k / 2) + .5) / (k / 2); rr, aa = np.hypot(cx, cy), np.arctan2(cy, cx)
    rng = np.random.default_rng(3); st = sum(np.sin(aa * f + p) * w for f, p, w in zip(rng.integers(9, 60, 14), rng.random(14) * 6.28, rng.random(14) * .5 + .2)) / 3
    iris = np.clip((rr - .585) / .02, 0, 1) * np.clip((.915 - rr) / .03, 0, 1); lum = iris * (.20 + .34 * np.clip(st, -.5, 1) + 1.25 * np.exp(-((rr - .600) / .030) ** 2) + .30 * np.exp(-((rr - .885) / .022) ** 2))
    lum = np.maximum(lum, 1.0 * np.exp(-((rr - .965) / .012) ** 2) * .9); t = np.clip((rr - .585) / .33, 0, 1)[..., None]
    c = (1 - t) * np.array(S.srgb('#ffd24a')) + t * np.array(S.srgb('#ff3d1f')); c = c * (1 - np.clip(t * 1.4 - .6, 0, 1)) + np.array(S.srgb('#c4124f')) * np.clip(t * 1.4 - .6, 0, 1)
    dot = np.clip(1.25 - np.hypot((xx * k / 2) % 1 - .5, (yy * k / 2) % 1 - .5) * 2.6, 0, 1) ** .6
    return (np.clip(lum, 0, 1.4)[..., None] * c * dot[..., None]).astype(np.float32)


def disc(name, R, img, loc, strength):
    th = np.linspace(0, 2 * np.pi, 160, endpoint=False); V = np.vstack([[0, 0, 0], np.stack([R * np.cos(th), 0 * th, R * np.sin(th)], 1)]); Q = np.array([(0, (i + 1) % 160 + 1, i + 1) for i in range(160)]); uv = np.vstack([[.5, .5], np.stack([.5 + .5 * np.cos(th), .5 + .5 * np.sin(th)], 1)])
    m, t = M.new(name); ti = M.nd(t, 'ShaderNodeTexImage', {0: M.attr(t, 'uv2', 'Vector')}); ti.image = M.image_np(name, img); ti.extension = 'CLIP'; M.out(t, M.principled(t, color=(.004, .004, .006), rough=.25, emit=ti.outputs[0], emit_s=strength))
    o = bl.make_mesh(name, V, Q, m, uv=uv, smooth=False); o.location = loc; return o


EC = px(475, 690, 16.6); disc('eye', 2.72, eye_image(1800), tuple(EC), 6.0)
bk = M.plain('wall', (.006, .006, .010), .5); bl.bevel_box('wall', (30, .2, 16), bk, 0, 1, loc=(0, EC[1] + .4, 4))
# ------------------------------------------------------------------ floor, round stage with a running line of light
gf, t = M.new('floor'); n = M.noise(t, M.coord(t), 1.5, 4, .6); M.out(t, M.principled(t, color=(.004, .004, .007), rough=M.maprange(t, n.outputs[0], .3, .7, .05, .13), spec=.6, coat=.6, coat_rough=.03))
FLOOR = bl.bevel_box('floor', (40, 40, .2), gf, 0, 1, loc=(0, 0, -.42))
SX = px(475, 1100, 12.0)[0]; R = 1.62; zt = 0.0
top = M.plain('top', (.010, .010, .016), .12, coat=1.0); bl.lathe('stage', [(.001, zt), (R - .05, zt), (R, zt - .03), (R, -.34), (.001, -.34)][::-1], top, seg=160, loc=(SX, .1, 0))
bl.tube_mesh('edge', [(SX + (R - .015) * np.cos(a), .1 + (R - .015) * np.sin(a), zt + .004) for a in np.linspace(0, 2 * np.pi, 200, endpoint=False)], .016, M.emit('edge', (1, .42, .18), 9), seg=8, closed=True)
bl.tube_mesh('edge2', [(SX + (R + .02) * np.cos(a), .1 + (R + .02) * np.sin(a), -.335) for a in np.linspace(0, 2 * np.pi, 200, endpoint=False)], .012, M.emit('edge2', (1, .30, .14), 5), seg=8, closed=True)
from PIL import Image, ImageDraw, ImageFont
W_, H_ = 2560, 384; im = Image.new('L', (W_, H_), 0); d = ImageDraw.Draw(im); f1 = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 196); f2 = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 176)
d.text((W_ / 2, 100), 'FRANK LEE', fill=255, font=f1, anchor='mm'); d.text((W_ / 2, 284), 'HAS NEVER TOLD A LIE', fill=200, font=f2, anchor='mm')
a_ = np.asarray(im, np.float32) / 255; yy, xx = np.mgrid[0:H_, 0:W_]; k = 9.6; ci = np.clip(((xx // k) * k + k / 2).astype(int), 0, W_ - 1), np.clip(((yy // k) * k + k / 2).astype(int), 0, H_ - 1); dm = a_[ci[1], ci[0]] * np.clip(1.30 - np.hypot((xx / k) % 1 - .5, (yy / k) % 1 - .5) * 2.2, 0, 1) ** .6
led = (dm[..., None] * np.where((yy < H_ / 2)[..., None], np.array(S.srgb('#ffffff')), np.array(S.srgb('#ffc95a')))).astype(np.float32); bd0, bd1 = px(192, 356, 10.6), px(752, 272, 10.6)
P_ = np.array([(bd0[0], bd0[2]), (bd1[0], bd0[2]), (bd1[0], bd1[2]), (bd0[0], bd1[2])]); by_ = bd0[1]
BOARD = bl.bevel_box('board', (bd1[0] - bd0[0] + .10, .12, bd1[2] - bd0[2] + .08), M.glossblack('bboard'), .02, 3, loc=((bd0[0] + bd1[0]) / 2, by_ + .07, (bd0[2] + bd1[2]) / 2))
mt, t = M.new('ledboard'); ti = M.nd(t, 'ShaderNodeTexImage', {0: M.attr(t, 'uv2', 'Vector')}); ti.image = M.image_np('ledboard', led); M.out(t, M.principled(t, color=(.005, .005, .008), rough=.2, emit=ti.outputs[0], emit_s=4.0))
LEDB = bl.make_mesh('ledboard', np.stack([P_[:, 0], np.full(4, by_), P_[:, 1]], 1), np.array([[0, 1, 2, 3]]), mt, uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)]), smooth=False)
for sx in (.12, .88):
    x_ = bd0[0] + (bd1[0] - bd0[0]) * sx; bl.tube_mesh('cable', [(x_, by_ + .07, bd1[2]), (x_, by_ + .07, bd1[2] + 1.5), (x_, by_ + .07, bd1[2] + 3)], .012, M.metal('cbl', (.6, .6, .65), .3), seg=8)
# ------------------------------------------------------------------ the toy
MX = SX - .10; MIR = np.array([SX + 1.52, 1.30, 1.70]); man, info = TM.build(A['e'], detail=A['detail'], mirror_at=(MIR - np.array([MX, 0, 0])) / .86); man.location = (MX, 0, 0); man.scale = (.86,) * 3
bpy.context.view_layer.update(); hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .40, 0))))
# a polished black panel standing at the edge of the stage: the mirror
m_ = MIR.copy(); Cz, Hz, Mz = CAM.copy(), hand + np.array([-.05, 0, 0]), m_.copy(); Cz[2] = Hz[2] = Mz[2] = 0; nn = (Cz - Mz) / np.linalg.norm(Cz - Mz) + (Hz - Mz) / np.linalg.norm(Hz - Mz); nn /= np.linalg.norm(nn); ang = math.degrees(math.atan2(nn[0], -nn[1]))
mir, t = M.new('mirror'); M.out(t, M.principled(t, color=(.82, .83, .90), metal=1.0, rough=.008)); tg = np.array([-nn[1], nn[0], 0]); hw, z0, z1 = .46, 0.02, 3.05; c = np.array([m_[0], m_[1], 0])
bl.make_mesh('mirror', np.array([c - tg * hw + [0, 0, z0], c + tg * hw + [0, 0, z0], c + tg * hw + [0, 0, z1], c - tg * hw + [0, 0, z1]]) + nn * .03, np.array([[0, 1, 2, 3]]), mir, smooth=False)
bl.bevel_box('mirframe', (hw * 2 + .07, .05, z1 - z0 + .07), M.glossblack('mf'), .012, 3, loc=(c[0] - nn[0] * .01, c[1] - nn[1] * .01, (z0 + z1) / 2), rot=(0, 0, ang))
cor = [c - tg * (hw + .02) + [0, 0, z0 - .02], c + tg * (hw + .02) + [0, 0, z0 - .02], c + tg * (hw + .02) + [0, 0, z1 + .02], c - tg * (hw + .02) + [0, 0, z1 + .02]]
for a, b in zip(cor, cor[1:] + cor[:1]): bl.tube_mesh('medge', [a + nn * .03, (a + b) / 2 + nn * .03, b + nn * .03], .010, M.emit('medge', (.55, .75, 1), 5), seg=8)
# a microphone on a thin chrome stand
ch = M.metal('chr', (.88, .89, .90), .06, .04); ms = np.array([SX - .62, -1.02, 0]); bl.tube_mesh('stand', [tuple(ms), tuple(ms + [0, 0, .8]), tuple(ms + [.02, -.02, 1.52])], .016, ch, seg=14); bl.lathe('foot', [(.001, .0), (.20, 0), (.205, .02), (.04, .04), (.001, .045)][::-1], ch, seg=56, loc=tuple(ms))
bl.lathe('mic', [(.001, 0), (.030, 0), (.036, .18), (.060, .20), (.075, .25), (.066, .32), (.001, .345)][::-1], M.metal('micm', (.5, .5, .55), .3), seg=48, loc=tuple(ms + [.02, -.02, 1.50]), R=S.euler(14, 8, 0))
# ------------------------------------------------------------------ the desk and the four, turned round
jm = J.mats(); bx = px(475, 1480, 8.0); arc = []
dk = M.glossblack('desk', (.004, .004, .006), .07); a0 = np.linspace(-.62, .62, 60); Rd = 4.6; cy = bx[1] + Rd - .2; V = []
for z in (bx[2], bx[2] - .10):
    for rr in (Rd, Rd + .62): V.append(np.stack([SX * .5 + rr * np.sin(a0), cy - rr * np.cos(a0), np.full(60, z)], 1))
V = np.concatenate(V); i = np.arange(59); Q = np.concatenate([np.stack([i, i + 1, i + 61, i + 60], 1), np.stack([i + 60, i + 61, i + 181, i + 180], 1), np.stack([i, i + 120, i + 121, i + 1], 1)]); bl.make_mesh('desk', V, Q, dk, smooth=False)
bl.tube_mesh('deskedge', np.stack([SX * .5 + (Rd + .62) * np.sin(a0), cy - (Rd + .62) * np.cos(a0), np.full(60, bx[2] - .05)], 1), .016, M.emit('de', (.35, .60, 1), 7), seg=8)


VW = A['view']; Y0 = 180 if VW in ('stage', 'panel') else 0


def put(root, p, sc, yaw): root.location = [float(v) for v in p]; root.scale = (sc,) * 3; root.rotation_euler = (0, 0, math.radians(yaw + Y0))


def hd(h, *r): h.rotation_euler = [math.radians(v) for v in r]


r, h = J.clause(jm, 'polite', .12, strength=2.6); put(r, px(108, 1258, 6.25), .55, 30); hd(h, 3, -5, -30 + 14)
r, h = J.chatty(jm, 'hype', .12, strength=2.6, tail=1); put(r, px(298, 1244, 6.60), .51, 10); hd(h, 4, 5, -10 + 6)
r, (hg, hm) = J.gemmini(jm, 'wow', 'doubt', .12, strength=2.6); put(r, px(652, 1262, 6.60), .56, -6); hd(hg, 4, 8, 2); hd(hm, -2, -8, 52)
r, h = J.grock(jm, 'roast', .15, strength=2.9); put(r, px(850, 1240, 6.25), .56, -8); hd(h, 2, -6, -2)
JG = [('CLAUSE', 108, 1508, 6.0, '#ffd9a0', .345), ('CHATTY', 300, 1508, 6.35, '#63ffb9', .330), ('GEM & MINI', 654, 1508, 6.35, '#8fa6ff', .345), ('GROCK', 850, 1508, 6.0, '#ff5140', .345)]
for nm, x, y, d_, col, w in JG:
    p = px(x, y, d_); pl = bl.bevel_box('seat', (w, .05, .125), M.glossblack('seat'), .02, 4, loc=tuple(p)); f = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 200); sz_ = .105; k_ = min(1.0, w * .86 / (f.getlength(nm) / 200 * sz_)); tt = bl.text('nm', nm, 'fonts/BarlowCondensed-Bold.ttf', sz_, M.emit('nm' + nm, S.srgb(col), 2.6), .004); tt.location = (p[0], p[1] - .030, p[2]); tt.scale = (k_, 1, 1)
    q = bl.bevel_box('post', (.035, .035, 1.2), M.glossblack('post'), .012, 3, loc=(p[0], p[1] + .02, p[2] - .64)); q = bl.bevel_box('cushion', (w * .92, .34, .05), M.glossblack('cush'), .02, 4, loc=(p[0], p[1] + .22, p[2] - .22))
# ------------------------------------------------------------------ your chair: clear plastic full of light
cp = px(476, 1352, 5.9); gl, t = M.new('acr'); M.out(t, M.principled(t, color=(.92, .97, 1), rough=.04, trans=1.0, ior=1.30, emit=(.75, .88, 1), emit_s=.02)); ed = M.emit('cedge', (.82, .92, 1), 2.2); k = .62
bw, bh = .70 * k, .62 * k; by = cp[1]; bz = cp[2]; sz = bz - .58 * k
back = J.rrect(bw, bh, .10 * k); q = bl.extrude_poly('cback', back, .05 * k, gl, .012 * k, 3); q.location = (cp[0], by, bz); bl.tube_mesh('cbe', [(cp[0] + x, by - .028 * k, bz + z) for x, z in back], .012 * k, ed, seg=8, closed=True)
seat = J.rrect(bw, .62 * k, .12 * k); V = np.array([(cp[0] + x, by + .34 * k + z, sz) for x, z in seat]); bl.tube_mesh('cse', list(V), .012 * k, ed, seg=8, closed=True); o = bl.make_mesh('cseat', V, np.arange(len(V))[None], gl, smooth=False); md = o.modifiers.new('s', 'SOLIDIFY'); md.thickness = .05 * k
for sx in (-1, 1):
    for sy in (.06, .60): bl.tube_mesh('cleg', [(cp[0] + sx * bw * .42, by + sy * k, sz), (cp[0] + sx * bw * .44, by + sy * k, sz - .6), (cp[0] + sx * bw * .46, by + sy * k, sz - 1.4)], .014 * k, ed, seg=8)
    bl.tube_mesh('crail', [(cp[0] + sx * bw * .46, by, bz - bh / 2 + .03), (cp[0] + sx * bw * .46, by + .01, (bz - bh / 2 + sz) / 2), (cp[0] + sx * bw * .46, by + .04, sz)], .014 * k, ed, seg=8)
yt = bl.text('you', 'YOU', 'fonts/BarlowCondensed-Bold.ttf', .47 * k, M.emit('youm', (1, 1, 1), 6), .010); yt.location = (cp[0], by - .045 * k, bz - .012); yt.data.space_character = 1.12
back_dark = bl.extrude_poly('cdark', back * .92, .01, M.plain('cdark', (.02, .03, .05), .3, coat=.6), .002, 2); back_dark.location = (cp[0], by + .005, bz)
# ------------------------------------------------------------------ light
bl.world((.010, .011, .020), .5)
bl.light('SPOT', (SX - 1.7, -5.2, 5.6), (MX, 0, 1.9), 1250, bl.kelvin(5200), .35, spot=34, blend=.8, name='key')
bl.light('AREA', (SX + 1.5, 2.4, 3.8), (MX, 0, 2.0), 240, (1, .40, .20), 1.2, name='rim_r'); bl.light('AREA', (SX - 2.0, 2.2, 2.6), (MX, 0, 1.8), 260, (1, .25, .30), 1.0, name='rim_l'); bl.light('AREA', (SX, 2.6, .9), (MX, 0, .6), 120, (1, .6, .3), 1.6, name='rim_low'); bl.light('SPOT', (SX + .6, 3.4, 3.6), tuple(hand), 300, bl.kelvin(6200), .12, spot=20, blend=.7, name='handlight')
for nm_, lo_, pw_, co_, sz_ in (('judges', (-1.0, -9.0, 4.4), 460, bl.kelvin(6500), 1.4), ('judges_f', (1.6, -10.6, 2.0), 90, (.70, .80, 1), 1.4), ('jrim_l', (-2.6, -3.2, 2.2), 300, (1, .42, .18), .7), ('jrim_r', (2.8, -3.2, 2.2), 300, (1, .34, .22), .7), ('jtop', (0, -5.2, 3.4), 120, (.55, .70, 1), 2.4)):
    l_ = bl.light('AREA', lo_, (0, -5.6, .5), pw_, co_, sz_, name=nm_); pass
sp_ = bl.light('AREA', (0, -2.2, 1.3), (0, -5.6, .5), 60, (1, .50, .28), 3.2, size_y=.8, name='spill'); sp_.visible_glossy = False
for (x, y, d_, col, pw) in ((108, 1258, 5.95, '#ffd9a0', 1.4), (298, 1244, 6.3, '#63ffb9', 1.4), (850, 1240, 5.95, '#ff5140', 1.8), (690, 1180, 6.3, '#5db4ff', 1.2)):
    g = bl.light('POINT', tuple(px(x, y, d_)), None, pw, S.srgb(col), .12); g.visible_glossy = False
bm = T.beam_mat('beam', (.22, .32, 1.0), .050, 2.4); bw_ = T.beam_mat('beamw', (1, .55, .30), .050, 2.4)
for x, tx_, r1 in ((-2.6, -.6, .55), (-1.2, .5, .5), (1.5, -.3, .5), (2.9, .9, .55)): T.beam((x, 2.8, 7.2), (tx_ + x * .15, 2.2, -.3), .05, r1, bm)
T.beam((SX - 1.7, -1.6, 6.6), (MX, 0, -.2), .07, .95, bw_)
bl.unlink_light([o for o in bpy.data.objects if o.type == 'LIGHT' and o.data.type == 'AREA'], [FLOOR, BOARD, LEDB])
cam = bl.camera(tuple(CAM), tuple(TGT), LENS, fstop=A['fstop'], focus=10.0)
for nm, q in (('top', (MX, 0, 3.3)), ('feet', (MX, 0, 0)), ('hand', tuple(hand)), ('mir', tuple(MIR))): bl.log('AT', nm, [round(v) for v in bl.project(cam, q, 1080, 1920)])
if VW != 'hero':
    if VW in ('stage', 'panel'):
        for o in bpy.data.objects:
            if o.name.startswith(('wall', 'eye', 'mir', 'medge', 'mf')): o.visible_camera = False
        bl.light('AREA', (0, -2.0, 2.2), (0, -5.6, .4), 150, (1, .62, .40), 2.0, name='st'); bl.light('AREA', (1.4, 2.4, 2.8), (MX, 0, 1.6), 110, bl.kelvin(6000), .8, name='bk')
        rng = np.random.default_rng(8)
        for i in range(60):
            q = (rng.uniform(-7, 7), rng.uniform(-24, -15), rng.uniform(-.2, 4.5)); o = bl.sculpt('ph', S.sphere((0, 0, 0), .045), (-.07,) * 3, (.07,) * 3, .014, M.emit('ph%d' % i, (.75, .85, 1), rng.uniform(5, 16))); o.location = q
        cam.location = (.62, 4.2, 2.45); tg = Vector((.48, -5.4, .55)); cam.data.lens = 38; cam.data.dof.focus_distance = 5.0; cam.data.dof.aperture_fstop = 2.2
    if VW == 'panel':
        cam.location = (-.10, -1.9, 1.50); tg = Vector((-.10, -5.8, .50)); cam.data.lens = 41; y2 = bl.text('you2', 'YOU', 'fonts/BarlowCondensed-Bold.ttf', .47 * k, M.emit('youm2', (1, 1, 1), 6), .010, rot=(90, 0, 180)); y2.location = (cp[0], by + .045 * k, bz - .012); y2.data.space_character = 1.12; cam.data.dof.focus_distance = 4.0; cam.data.dof.aperture_fstop = 2.8
    if VW == 'row':
        cam.location = (-2.35, -9.4, 1.25); tg = Vector((.95, -2.6, 1.0)); cam.data.lens = 46; cam.data.dof.focus_distance = 5.0; cam.data.dof.aperture_fstop = 2.6
    cam.rotation_euler = (tg - cam.location).to_track_quat('-Z', 'Y').to_euler()
if A['view'] == 'hero': bl.safe_check(cam, prefixes=('clause_face', 'chatty_face', 'grock_face', 'gem_face', 'mini_face', 'clause2_face', 'chatty2_face', 'grock2_face', 'gem2_face', 'mini2_face', 'clause_tv', 'chatty_tv', 'grock_tv', 'gem_tv', 'mini_tv', 'ledboard', 'you', 's_skull', 't_head', 'head', 'hand_r', 's_hair', 't_hair', 'wave'))
bd = tuple(float(v) for v in A['crop'].split(',')) if A['crop'] else None
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], border=bd, look=dict(glow=.12, vignette=.28, power=1.18, sat=1.2))
