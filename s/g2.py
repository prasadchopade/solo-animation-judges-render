# Gate 2, the cameras. One file: cam=B (Frank, medium), C (Frank, close), D (the mirror), E1..E4 (a judge), F (the row), G (your chair),
# H (behind Frank), I_* (inserts), J (from above). The master (A) is s/d1_hero5.py with its Gate 2 settings.
# passes=full: one finished picture. passes=plate: the judge with a dark screen, its screen's light alone, and the screen's mask,
# so any face can be drawn on afterwards.
import sys, os, json; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, skin as HP
from d1 import frank, frank_head as FH, frank_body as FB, judges as J, theatre as T, house as HS
A = bl.args(cam='B', w=540, h=960, spp=48, name='', detail=.8, fur=.45, e='', e2='', pose='', passes='full', fstop=0.0, lens=0.0, loc='', tgt='', crop='', lift=0.0, star=0, amp=.12, look='', hx=0.0, gaze=0.0, var='', rim='', bulbs=0.0, palm='', cand='', lean='')
CAM_ = A['cam']; FB.CAND = A['cand'] or ('K' if CAM_ in ('D', 'H') else ''); NAME = A['name'] or CAM_
bl.reset(); R = math.radians; V3 = lambda s_: np.array([float(v) for v in s_.split(',')])
MX, MS = -.40, .97; MIR = np.array([1.47, 2.22, 0.0]); HZ = 1.55; CAM_A = np.array([0.0, -12.0, 2.1]); SPINE = np.array([MX - .09, .12, 0])
fw = lambda p: np.array(p, float) * MS + np.array([MX, 0, 0])                       # Frank's own units -> the world


# ------------------------------------------------------------------------------------------------ pieces
def frank_at(e, pose, headrot=(-6, 1, 5), palm=None, hs_l=.47, **k):
    palm = MIR + [0, 0, HZ] if palm is None else np.array(palm, float)
    man, info = FB.build(FH.expr(e) if isinstance(e, str) else e, pose=pose, detail=A['detail'], fur=A['fur'], headrot=headrot, hs_l=hs_l, mirror_at=(palm - np.array([MX, 0, 0])) / MS, lift=A['lift'], **k)
    man.location = (MX, 0, 0); man.scale = (MS,) * 3; bpy.context.view_layer.update(); return man, info


def mirror_normal(frm, at):
    c, h = np.array(frm, float), np.array(at, float); p = MIR.copy(); c[2] = h[2] = 0; n = (c - p) / np.linalg.norm(c - p) + (h - p) / np.linalg.norm(h - p); n[2] = 0; return n / np.linalg.norm(n)


def mirror_for(m, frm, at=SPINE, slide=0.0):
    """The dressing mirror turned for this camera. Sliding it along its own plane moves the frame and nothing in the glass."""
    n = mirror_normal(frm, at); ax = np.array([-n[1], n[0], 0.0]); loc = MIR + ax * slide; h = np.array(at, float); c = np.array(frm, float)
    r = T.cheval(m, loc, loc + n * 5 + (c - c), loc + n * 5, w=1.06, z0=.18, z1=3.22, power=A['bulbs'], bulb_gap=.32, bevel=.045, spots=True, glare=.05); _ = h; return n, r


def family(root):
    out = [root]; [out.extend(family(c)) for c in root.children]; return out


def stage_lights(k=1.0, hand=None, skip=()):
    """The master's own light: one follow spot, two rims, a warm fill."""
    bl.world((.030, .030, .045), .42 * k)
    bl.light('SPOT', (-1.6, -9.8, 6.2), (MX + .12, 0, 1.72), 6300 * k, bl.kelvin(4300), .16, spot=23.5, blend=.22, name='follow')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420 * k, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (-3.0, -4.6, 2.6), (-.4, 0, 1.8), 85 * k, bl.kelvin(4200), 1.2, name='side_fill')
    bl.light('AREA', (1.9, 2.0, 4.4), (-.2, 0, 2.0), 200 * k, bl.kelvin(4600), 1.0, name='rim_cool')
    bl.light('AREA', (-2.4, 2.0, 2.9), (-.2, 0, 1.6), 150 * k, (1, .36, .22), .9, name='rim_red')
    if hand is not None: bl.light('SPOT', (.15, 2.35, 3.5), tuple(hand), 300 * k, bl.kelvin(4600), .20, spot=46, blend=.8, name='handlight')
    bl.unlink_light([o for o in bpy.data.objects if o.name.startswith(('rim_', 'handlight', 'side_fill'))], [o for o in bpy.data.objects if o.name.startswith(('back', 'wing', 'cglass'))] + list(skip))
    bl.unlink_light([o for o in bpy.data.objects if o.name.startswith(('follow', 'glow', 'L', 'close_key', 'foot_glow')) and o.type == 'LIGHT'], [o for o in bpy.data.objects if o.name.startswith('cglass')] + list(skip))


def one_hand_in_mirror():
    for o in bpy.data.objects:
        if o.name.startswith(('thread', 'reel', 'spool', 'flange', 'sp_')): o.visible_glossy = False
    for o in bpy.data.objects:
        if o.name.startswith(('hand_r', 'sleeve_r', 'nail', 'cuff', 'patch', 'fzsr', 'fzr')) and o.type in ('MESH', 'CURVES', 'CURVE'):
            bx = [o.matrix_world @ Vector(c_) for c_ in o.bound_box]
            if sum(v_.x for v_ in bx) / 8 < MX - .45 and sum(v_.y for v_ in bx) / 8 > -2: o.visible_glossy = False


def scan_bars(z, span=.92, power=46, sy=1.5):
    for k_, c_ in enumerate(('#ffb04a', '#18ff8c', '#2a86ff', '#ff2a1e')):
        x_ = (k_ - 1.5) * span / 3; bl.light('AREA', (MX + x_ * 1.25 - .25, -3.9, z), (MX + x_, -.3, z), power, S.srgb(c_), .05, size_y=sy, spread=7, name='scan')


def screens(prefix=('clause_face', 'chatty_face', 'grock_face', 'gem_face', 'mini_face', 'clause_tick')):
    return [o for o in bpy.data.objects if o.name.startswith(prefix)]


def set_emit(strength=None, white=False, only=None):
    """Screens: dark, or an even white of strength 1 (for the light pass)."""
    for o in screens():
        for mt in o.data.materials:
            p = next(n for n in mt.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'); s = p.inputs['Emission Color']
            if white:
                for l in list(s.links): mt.node_tree.links.remove(l)
                s.default_value = (1, 1, 1, 1); p.inputs['Emission Strength'].default_value = 1.0 if (only is None or o.name.startswith(only)) else 0.0
            elif strength is not None: p.inputs['Emission Strength'].default_value = strength


def corners(cam, w, h):
    """Where each screen's picture lands: its four corners (top left, top right, bottom right, bottom left) in pixels."""
    out = {}
    for o in screens():
        b = [Vector(c) for c in o.bound_box]; x0, x1 = min(v.x for v in b), max(v.x for v in b); z0, z1 = min(v.z for v in b), max(v.z for v in b); y = max(v.y for v in b)
        out[o.name] = [bl.project(cam, o.matrix_world @ Vector(p), w, h) for p in ((x0, y, z1), (x1, y, z1), (x1, y, z0), (x0, y, z0))]
    return out


def aim(loc, tgt, lens, fstop, focus, roll=0.0):
    loc = V3(A['loc']) if A['loc'] else np.array(loc, float); tgt = V3(A['tgt']) if A['tgt'] else np.array(tgt, float)
    return bl.camera(tuple(float(v) for v in loc), tuple(float(v) for v in tgt), A['lens'] or lens, fstop=A['fstop'] or fstop, focus=tuple(float(v) for v in focus) if np.ndim(focus) else focus, roll=roll)


def house_back(fairy=True, beam=True, felt='#0d2f36', rows=7, power=9, spread=36, rise=.30, fz=(2.6, 4.6), bs=.035, fr=.075, fdy=1.6, fn=16):
    HS.audience(rows=rows, felt_col=felt, spread=spread, rise=rise)
    if fairy: HS.fairy(power=power, z=fz, r=fr, dy=fdy, n=fn)
    bl.bevel_box('housefloor', (30, 26, .2), T.cutting_mat('hmat'), 0, 1, loc=(0, -15.4, HS.FLOOR - .10))
    w_, t_ = M.new('farwall'); co = M.coord(t_); n_ = M.noise(t_, co, .35, 3, .6); M.out(t_, M.principled(t_, color=M.ramp(t_, n_, [(.3, S.srgb('#06141c')), (.7, S.srgb('#10303a'))]), rough=.9)); bl.bevel_box('farwall', (46, .2, 24), w_, 0, 1, loc=(0, -21, 8))
    if beam: HS.beam((2.6, -14.5, 7.2), (-.4, 0, 1.7), .10, 1.7, bs, power=1.6)


def near(loc, tgt, d, px, py, lens):
    """The point d units from the lens that lands on picture point (px, py) of 1080 x 1920."""
    loc, tgt = np.array(loc, float), np.array(tgt, float); f = (tgt - loc) / np.linalg.norm(tgt - loc); r = np.cross(f, (0, 0, 1)); r /= np.linalg.norm(r); u = np.cross(r, f); k = 1080 * lens / 24
    return loc + f * d + r * ((px - 540) / k * d) + u * ((960 - py) / k * d)


def soft_reels(loc, tgt, lens, side, d=1.0, cols=(1, 2, 0, 4), px=None):
    """A column of cotton reels just beside the lens, far out of focus."""
    tm = dict(threads=[T.thread_mat('thrn%d' % i, S.srgb(c)) for i, c in enumerate(T.THREADS)], birch=M.wood('birchn', S.srgb('#a9804f'), S.srgb('#e2c291'), 1.4, 'Z', .5, ring=5)); sc = .20 * d
    for k in range(6):
        p = near(loc, tgt, d, (px if px is not None else (1120 if side > 0 else -40)), 2000 - k * 400, lens); e_ = bl.empty('near_reel', tuple(p), (2, 3 * side, 40 * k), sc); T.spool(tm, cols[k % len(cols)], parent=e_, r=.30, h=.46)


LOOK = dict(vignette=.30, lift=(.004, .004, .006))
if A['look']: LOOK.update({k: float(v) for k, v in (q.split(':') for q in A['look'].split(','))})
bd = tuple(float(v) for v in A['crop'].split(',')) if A['crop'] else None
cam = None; FOOT = 1.3
# ================================================================================================ B: Frank, medium
if CAM_ == 'B':
    loc, tgt = (-1.25, -5.75, 2.30), (-.165, 0, 2.16); e = A['e'] or 'open_'; pose = A['pose'] or 'oath2'
    m = T.build(T.materials(), loc, foot_power=26); cl = V3(A['loc']) if A['loc'] else np.array(loc)
    man, info = frank_at(e, pose, headrot=dict(open_=(-3, 3, -1), warm=(-3, 2, 4), glance=(-3, 1, 3), sheep=(5, 4, 5), caught=(3, -4, 6)).get(e, (-5, 1, 4))); hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .42, 0))))
    HS.mirror_house(MIR, SPINE); n_m, _r = mirror_for(m, cl); vh = hand - 2 * ((hand - MIR) @ n_m) * n_m; skip = []
    bl.light('AREA', (-2.6, -4.8, 4.0), (MX, 0, 2.2), 120, bl.kelvin(4300), 1.4, name='close_key'); bl.light('AREA', (.2, -2.2, .3), (MX, 0, 1.6), 22, bl.kelvin(2800), 2.2, size_y=.25, name='foot_glow'); stage_lights(1.0, hand, skip)
    one_hand_in_mirror()
    if A['var'] == 'scan':
        for o in bpy.data.objects:
            if o.type == 'LIGHT' and o.name.startswith(('close_key', 'foot_glow', 'follow', 'side_fill')): o.data.energy *= .16
        scan_bars(1.95, span=1.25, power=30, sy=2.4)
    cam = aim(loc, tgt, 54.5, .86, (MX, -.45, 2.75) if A['hx'] < .5 else tuple(vh))
    if A['rim']: bl.light('AREA', (1.75, -1.4, 2.4), (MX, 0, 2.4), 70, S.srgb(dict(chatty='#63ffb9', grock='#ff5140', clause='#ffd9a0')[A['rim']]), .6, name='judge_glow')
    tb_ = M.emit('near_foot', bl.kelvin(2600), 5); nb_ = [bl.sculpt('nf', S.sphere((0, 0, 0), .030), (-.05,) * 3, (.05,) * 3, .010, tb_) for _ in range(5)]
    for k_, o_ in enumerate(nb_): o_.location = tuple(near(cl, tgt, 2.2, 60 + 240 * k_, 1868 + 22 * (k_ % 2), 54.5)); o_.visible_glossy = False
# ================================================================================================ C: Frank, close
elif CAM_ == 'C':
    loc, tgt = (-1.12, -5.05, 2.66), (-.315, 0, 2.60); e = A['e'] or 'quick'
    m = T.build(T.materials(), loc, foot_power=26)
    HR = dict(quick=(-6, 3, 3), pious=(-10, -3, 4), grin=(-2, 5, 4), starred=(2, 2, 2), caught=(4, -5, 8), sheep=(6, 4, 4), pinch=(-2, -6, 5), warm=(-3, 2, 4), glance=(-3, 1, 3), smug=(-11, -3, 6), touched=(5, 8, 5), laugh=(-9, 5, -4)); man, info = frank_at(e, A['pose'] or 'behind', headrot=HR.get(e, (-5, 1, 4)))
    stage_lights(.55); bl.light('SPOT', (-1.8, -1.2, 5.4), (.35, 2.75, 3.1), 480, (1, .50, .36), .4, spot=38, blend=.9, name='curtain_pool')
    bl.light('AREA', (-2.9, -4.4, 4.5), (MX, 0, 2.6), 270, bl.kelvin(4300), 1.1, name='close_key'); bl.light('AREA', (1.6, -4.2, 2.3), (MX, 0, 2.5), 34, (.62, .78, 1.0), 1.6, name='close_fill'); bl.light('AREA', (-.3, -2.4, .9), (MX, 0, 2.5), 20, bl.kelvin(2800), 1.6, size_y=.25, name='foot_glow')
    if A['rim']: bl.light('AREA', (1.75, -.9, 2.5), (MX, 0, 2.6), 62, S.srgb(dict(chatty='#63ffb9', grock='#ff5140', clause='#ffd9a0', gem='#5db4ff', mini='#c79bff')[A['rim']]), .5, name='judge_glow')
    if A['var'] == 'scan':
        for o in bpy.data.objects:
            if o.type == 'LIGHT' and o.name.startswith(('close_key', 'close_fill', 'foot_glow', 'follow', 'side_fill')): o.data.energy *= .20
        scan_bars(2.62)
    if A['star']:
        bpy.context.view_layer.update(); st = HS.gold_star(.175); hm_ = info['head'].matrix_world; np_ = np.array(hm_ @ Vector((.03, -1.292, -.085))); st.location = tuple(np_); st.rotation_euler = (R(8), R(9), R(4)); FOC = np_
    cam = aim(loc, tgt, 85, .34 if not A['star'] else .70, tuple(fw((-.02, -.36, 2.93))) if not A['star'] else tuple(FOC * .55 + np.array(fw((-.02, -.36, 2.93))) * .45))
# ================================================================================================ D: the hidden hand, in the mirror
elif CAM_ == 'D':
    m = T.build(T.materials(), CAM_A, foot_power=26); man, info = frank_at(A['e'] or 'warm', 'oath', headrot=(-3, 2, 4)); hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .42, 0)))); n, r = mirror_for(m, CAM_A, slide=.030); HS.mirror_house(MIR, SPINE)
    vh = hand - 2 * ((hand - MIR) @ n) * n; u = vh - CAM_A; u /= np.linalg.norm(u); hm_ = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .62, 0)))); vm = hm_ - 2 * ((hm_ - MIR) @ n) * n; loc = CAM_A.copy(); tgt = np.array([vm[0] * .55 + vh[0] * .45, vm[1] * .55 + vh[1] * .45, vh[2] + .122])                          # the same spot as the master, on a very long lens
    stage_lights(1.0, hand); one_hand_in_mirror(); bl.light('AREA', tuple(hand + [.9, 1.1, -.4]), tuple(hand), 7, bl.kelvin(3200), .5, name='handfill').visible_glossy = False
    bl.log('HAND', hand, 'VIRTUAL', vh, 'N', n); cam = aim(loc, tgt, 518, 1.8, tuple(vh))
# ================================================================================================ E1..E4: one judge
elif CAM_[0] == 'E':
    who = ('clause', 'chatty', 'grock', 'gemmini')[int(CAM_[1]) - 1]; jm = J.mats(); e = A['e'] or dict(clause='polite', chatty='hype', grock='smirk', gemmini='wow')[who]; e2 = A['e2'] or 'doubt'; ST = 1.9
    house_back(felt='#0c3038', power=3.2, fr=.050, fz=(2.35, 3.5), fdy=2.6, fn=13)
    kw = dict(clause=dict(tick=True), chatty=dict(tail=1), grock=dict(crack=False, **(dict(arms=(-1,)) if A['var'] == 'knock' else {})), gemmini={})[who]
    hd = dict(clause=(2, -4, -4), chatty=(3, 5, 2), grock=(1, -4, -6), gemmini=(3, 6, 4))[who]; hd2 = (-1, -6, 10); dz = (0, 0, 0); yw = 180
    if A['pose'] == 'b': hd = dict(clause=(4, 6, 5), chatty=(9, -7, -4), grock=(-5, 5, 6), gemmini=(6, -5, 10))[who]; hd2 = (5, 8, -4); dz = dict(clause=(0, 0, -.012), chatty=(0, .10, -.02), grock=(0, 0, .02), gemmini=(0, 0, 0))[who]; yw = dict(clause=176, chatty=183, grock=184, gemmini=177)[who]
    if who == 'chatty': kw['nk'] = (dz[0], dz[1] + .01 if dz[1] else 0.0, dz[2])
    jr_, jh_ = HS.judge(jm, who, e, e2, amp=A['amp'], st=ST, yaw=yw, head=hd, head2=hd2, loc=(0, 0, 0), **kw)
    if dz != (0, 0, 0): jh_.location = [a_ + b_ for a_, b_ in zip(jh_.location, dz)]
    if A['var'] == 'knock': HS.knock_arm(jm, jr_)
    for o in list(bpy.data.objects):                                              # the house sits behind: move it so the judge is at the origin
        if o.parent is None and o.name.startswith(('pin', 'step', 'fb_', 'farwall', 'housefloor', 'beam')): o.location = [o.location[0], o.location[1] - HS.ROW_Y, o.location[2] - HS.HEAD_Z]
    rl = HS.ruler(.92, -.98, x0=-4, x1=4); rl.visible_glossy = False
    D_, LN, OZ, OX = dict(clause=(2.72, 75, -.12, -.015), chatty=(2.85, 75, -.16, .0), grock=(2.72, 75, -.14, .0), gemmini=(3.10, 75, -.03, .0))[who]; az = R(-17); loc = (D_ * math.sin(az), D_ * math.cos(az), .06); tgt = (OX, 0, OZ)
    bl.world((.020, .030, .042), .5); warm = bl.kelvin(3600)
    bl.light('AREA', (-1.7, 3.1, 2.3), (0, 0, -.1), 100, bl.kelvin(5000), 1.1, name='key'); bl.light('AREA', (.6, 3.2, -1.0), (0, 0, -.1), 26, bl.kelvin(2700), 2.6, size_y=.2, name='foot').visible_glossy = False
    bl.light('AREA', (1.9, -1.5, 1.5), (0, 0, -.1), 90, (.35, .62, 1.0), .8, name='rim_cool'); bl.light('AREA', (-1.9, -1.2, .7), (0, 0, -.2), 60, (1.0, .42, .26), .8, name='rim_warm')
    bl.light('AREA', (0, 2.5, 6.0), (0, -7.5, 0), 1500, bl.kelvin(4000), 5.0, name='house_wash')
    col = dict(clause='#ffd9a0', chatty='#63ffb9', grock='#ff5140', gemmini='#8fa4ff')[who]; _ = col
    if A['var'] != 'clean':
        if who in ('clause', 'grock'): soft_reels(loc, tgt, LN, 1 if who == 'clause' else -1, px=1300 if who == 'clause' else -235)
        else:
            e_ = M.emit('near_bulb', bl.kelvin(2500), 4)
            for (px_, py_) in (((40, 1990), (300, 2060)) if who == 'chatty' else ((1030, 2000), (770, 2060))): b_ = bl.sculpt('nb', S.sphere((0, 0, 0), .011), (-.02,) * 3, (.02,) * 3, .004, e_); b_.location = tuple(near(loc, tgt, .9, px_, py_, LN)); b_.visible_glossy = False
    cam = aim(loc, tgt, LN, .62, (0, .12, 0))
# ================================================================================================ F: the row
elif CAM_ == 'F':
    jm = J.mats(); house_back(spread=48, rows=11, rise=.52, fz=(5.7, 6.9, 8.3, 9.9), beam=False, power=6, fdy=1.2); m = T.materials(); ex = (A['e'] or 'polite,hype,wow,doubt,smirk').split(',')
    if A['var'] != 'arc': P_ = [(-1.62, -5.36, 10), (-.74, -5.72, 14), (.04, -5.86, 10), (.80, -5.72, 26), (1.62, -5.62, 34)]; pit = 0; loc, tgt = (-2.00, -1.85, 1.84), (-.40, -5.75, 1.18); LNF = 25.5
    else: P_ = [(-.96, -4.75, 12), (-.64, -5.75, 8), (0, -6.75, 0), (.66, -5.75, -8), (1.00, -4.75, -10)]; pit = -17; loc, tgt = (-.42, -1.70, 2.98), (.0, -5.50, .62); LNF = 34      # what Frank sees: a horseshoe, all faces up
    for k, w_ in enumerate(HS.ORDER):
        x_, y_, t_ = P_[k]
        if w_ == 'you': HS.you_chair(m, x_, y_, power=9, yaw=t_, z=-.40 if not pit else -.16, tall=1.42 if not pit else 1.55); continue
        st_ = dict(clause=-.0, chatty=-.02, gemmini=-.06, grock=.0)[w_] + (0 if not pit else (.12 if k in (1, 3) else -.04))
        HS.judge(jm, w_, *( (ex[2], ex[3]) if w_ == 'gemmini' else (ex[dict(clause=0, chatty=1, grock=4)[w_]],) ), yaw=180 + t_ * .5, head=(pit + 2, (-3, 5, 0, 6, -5)[k], t_ * .7), head2=(pit, -6, t_ * .7 + 6), loc=(x_, y_, HS.HEAD_Z + st_), st=1.7, **(dict(tail=1) if w_ == 'chatty' else dict(crack=False) if w_ == 'grock' else {})); HS.seat(m, w_, x_, y_, HS.HEAD_Z + st_, 180 + t_ * .5, seed=3 + k)
    if not pit:
        HS.ruler(HS.ROW_Y + 1.02, -.06, x0=-3.2, x1=3.2).visible_glossy = False
        for k_, x_ in enumerate((-2.55, -.05, 2.45)):
            for j_ in range(3): q_ = bl.empty('leg_reel', (x_ + .02 * (j_ % 2), HS.ROW_Y + 1.02, HS.FLOOR + .458 * j_)); T.spool(m, k_ * 3 + j_, r=.25, h=.458, parent=q_)
    bl.world((.020, .030, .042), .5)
    bl.light('AREA', (-1.2, -1.2, 3.4), (0, -5.6, .9), 330, bl.kelvin(4200), 1.6, name='key'); bl.light('AREA', (0, -2.0, .1), (0, -5.6, .8), 70, bl.kelvin(2700), 4.0, size_y=.25, name='foot').visible_glossy = False
    bl.light('AREA', (2.6, -7.6, 2.8), (0, -5.6, .8), 220, (.35, .62, 1.0), 1.2, name='rim_cool'); bl.light('AREA', (-3.0, -7.2, 1.9), (-.6, -5.6, .8), 150, (1.0, .42, .26), 1.0, name='rim_warm'); bl.light('AREA', (0, -2.0, 6.5), (0, -12, 0), 1800, bl.kelvin(4000), 5.0, name='house_wash')
    cam = aim(loc, tgt, LNF, .20 if not pit else .30, (P_[1][0], P_[1][1] + .25, HS.HEAD_Z)); None
# ================================================================================================ G: your chair
elif CAM_ == 'G':
    house_back(fairy=False, spread=30, rows=8); m = T.materials(); HS.you_chair(m, 0, HS.ROW_Y, power=10, yaw=3)
    if A['star']: st = HS.gold_star(.235); st.location = (.02, HS.ROW_Y + .03, -.020); st.rotation_euler = (R(-34), R(5), R(180 + 12)); bl.light('AREA', (.42, HS.ROW_Y + .45, 2.0), (0, HS.ROW_Y, -.02), 20, bl.kelvin(4200), .9, name='starlight'); bl.light('AREA', (-1.0, HS.ROW_Y + 2.2, .7), (0, HS.ROW_Y, -.02), 8, bl.kelvin(3600), .6, name='starkick')
    loc, tgt = (-.80, -1.35, -.30), (.03, HS.ROW_Y, .02); bl.world((.016, .026, .038), .45)
    bl.light('SPOT', (.05, HS.ROW_Y + .5, 6.6), (0, HS.ROW_Y, -.6), 1700, bl.kelvin(4600), .10, spot=15, blend=.35, name='top'); bl.light('AREA', (-1.2, -2.6, 2.4), (0, -5.6, .2), 46, bl.kelvin(4800), 1.0, name='front'); bl.light('AREA', (-2.4, -3.0, 1.2), (0, -5.6, 0), 24, bl.kelvin(3400), 1.2, name='fill'); bl.light('AREA', (1.8, -7.4, 1.6), (0, -5.6, .2), 60, (.55, .74, 1.0), .9, name='rim_cool'); bl.light('AREA', (-2.0, -7.2, .9), (0, -5.6, 0), 60, (1, .42, .26), .8, name='rim_warm'); bl.light('AREA', (0, -2.0, 6.5), (0, -12, 0), 620, bl.kelvin(4000), 5.0, name='house_wash')
    bl.light('SPOT', (.04, HS.ROW_Y + .3, 6.6), (0, HS.ROW_Y, HS.FLOOR), 15000, bl.kelvin(4300), .08, spot=13.5, blend=.22, name='pool'); bl.unlink_light([bpy.data.objects['pool']], [o for o in bpy.data.objects if o.type in ('MESH', 'CURVES', 'CURVE', 'FONT') and not o.name.startswith('housefloor')])
    HS.beam((.04, HS.ROW_Y + .25, 6.6), (0, HS.ROW_Y, HS.FLOOR), .05, .92, .16, power=2.4); cam = aim(loc, tgt, 50, .46, (0, HS.ROW_Y + .25, .5)); HS.dust(loc, 46, axis=((.04, HS.ROW_Y - .15, 5.6), (.0, HS.ROW_Y - .55, 1.5)), width=.42, power=.6, r=(.003, .007))
# ================================================================================================ H: behind Frank
elif CAM_ == 'H':
    loc, tgt = (.60, 2.85, .40), (-.30, -3, 2.22); cl = V3(A['palm']) if A['palm'] else np.array([1.55, 2.42, .45])
    FB.LEAN = tuple(V3(A['lean'])) if A['lean'] else (.82, .57)
    m = T.build(T.materials(), loc, foot_power=26); man, info = frank_at(A['e'] or 'warm', 'oathlow', headrot=(-2, 1, -27), palm=cl, hs_l=.40); hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .42, 0))))
    for o in bpy.data.objects:
        if o.name.startswith('back'): o.visible_camera = False
    jm = J.mats(); X = lambda i: (i - 2) * .735 + .30; ry = -6.9; house_back(spread=40, beam=False)
    for k, (w_, e1, e2) in enumerate([(a_, *b_.split('/')) for a_, b_ in zip(HS.ORDER, (A['e2'] or 'polite/,hype/,/,wow/doubt,smirk/').split(','))]):
        if w_ == 'you': HS.you_chair(m, X(k), ry, power=10); continue
        HS.judge(jm, w_, e1, e2 or 'doubt', loc=(X(k), ry, HS.HEAD_Z), yaw=180, head=(-4, 3 if k % 2 else -4, (k - 2) * 2), head2=(-3, -5, 6), st=2.8, **(dict(tail=1) if w_ == 'chatty' else {})); HS.seat(m, w_, X(k), ry, HS.HEAD_Z, 180, seed=3 + k)
    stage_lights(.55)
    bl.light('SPOT', (2.9, -12.5, 7.4), (MX, 0, 1.6), 3400, bl.kelvin(4500), .2, spot=16, blend=.4, name='follow2'); bl.light('AREA', (1.9, 2.3, 3.7), (MX, .3, 2.9), 34, bl.kelvin(5000), .7, name='hairlight'); bl.light('SPOT', (1.2, 1.6, 4.4), (0, -1.3, 4.2), 60, bl.kelvin(3400), .4, spot=70, blend=1.0, name='pelmet_back')
    bl.light('AREA', tuple(hand + [1.3, 1.2, .8]), tuple(hand), 22, bl.kelvin(4200), .5, name='handkey'); bl.light('AREA', tuple(hand + [-.9, -.25, 1.0]), tuple(hand + [0, 0, .1]), 20, bl.kelvin(5600), .25, name='handrim'); bl.light('AREA', (-1.6, 2.6, 1.8), (MX, .4, 1.5), 18, (.5, .65, 1), 1.0, name='back_fill'); bl.light('AREA', (0, -2.6, 3.4), (0, ry, .8), 420, bl.kelvin(4200), 1.6, name='stage_to_judges'); bl.light('AREA', (2.6, -8.6, 2.6), (0, ry, .8), 260, (.35, .62, 1), 1.2, name='jrim'); bl.light('AREA', (0, -2.0, 6.5), (0, -12, 0), 900, bl.kelvin(4000), 5.0, name='house_wash')
    bl.log('HAND', hand); cam = aim(loc, tgt, 36, 1.5, tuple(hand + [0, .06, .10]))
# ================================================================================================ I: inserts
elif CAM_ == 'I_seal':
    m = T.materials(); pg = M.image_np('pg', __import__('jl.faces', fromlist=['x']).contract(1500, 2500, 5, .0275, (.165, .850))); p = HS.page(2.14, 3.57, pg, tint='#e3d6ba', uvs=1.0, curl_=.05); p.location = (0, -.20, 0)
    for at_ in ('uv2',):
        uv_ = p.data.attributes[at_].data; n_v = len(uv_); buf = np.empty(n_v * 3, np.float32); uv_.foreach_get('vector', buf); buf = buf.reshape(-1, 3); buf[:, 0] = (buf[:, 0] - .5) / 2.14 + .5; buf[:, 1] = (buf[:, 1] - .5) / 3.57 + .5; uv_.foreach_set('vector', buf.ravel())
    p2 = HS.page(2.1, 3.5, pg, tint='#cdbd9a', uvs=.40, name='page2', curl_=.08); p2.location = (.30, -.12, -.05); p2.rotation_euler = (0, 0, R(-7))
    fe_ = M.emit('ftl', bl.kelvin(2600), 20)
    for k_ in range(6): o_ = bl.sculpt('ftb', S.sphere((0, 0, 0), .060), (-.08,) * 3, (.08,) * 3, .02, fe_); o_.location = (-1.6 + .64 * k_, 3.15, .10)
    rg_ = np.random.default_rng(5)
    for k_ in range(26): o_ = bl.sculpt('pinb', S.sphere((0, 0, 0), .085), (-.1,) * 3, (.1,) * 3, .03, M.plain('pb%d' % (k_ % 8), S.srgb(HS.PIN_COLS[k_ % 8]), .12, coat=1.0)); o_.location = (rg_.uniform(-2.2, 2.2), rg_.uniform(3.5, 5.0), rg_.uniform(.1, .6))
    n_ = int(A['star']) or 3
    s1 = HS.wax_seal(['HONEST'], .36, 2, size=.178); s1.location = (-.42, 1.00, .02); s1.rotation_euler = (0, 0, R(6))
    if n_ > 1: s2 = HS.wax_seal(['PROBABLY'], .40, 5, size=.146, col='#8f1018'); s2.location = (.42, .40, .02); s2.rotation_euler = (0, 0, R(-8))
    if n_ > 2: s3 = HS.wax_seal(['HONEST*'], .47, 8, size=.200); s3.location = (-.10, -.36, .03); s3.rotation_euler = (0, 0, R(4))
    st = HS.stamp(m, r=.36); st.location = (1.10, -.62, .86); st.rotation_euler = (R(-8), R(26), 0)
    if n_ > 2: sl_ = bl.bevel_box('slip', (1.34, .19, .006), M.paper('slip', S.srgb('#f3ead6'), None, trans=0.0), .002, 2, loc=(.0, -1.10, .010), rot=(0, 0, 1.5))
    tx = bl.text('foot', '*terms and conditions apply', 'fonts/Fraunces-Variable.ttf', .104, M.plain('ink', S.srgb('#2a1c14'), .7), .0004, 0, rot=(0, 0, 0)); tx.location = (.0, -1.10, .0140); tx.rotation_euler = (0, 0, R(1.5)); tx.hide_render = n_ < 3
    bl.bevel_box('desk', (9, 9, .2), T.cutting_mat('hm2'), 0, 1, loc=(0, 0, -.22)); bl.world((.030, .030, .040), .5)
    bl.light('SPOT', (-2.6, .9, 4.2), (0, .05, 0), 560, bl.kelvin(3600), .22, spot=36, blend=.85, name='key'); bl.light('AREA', (2.4, 1.6, 1.0), (0, 0, 0), 26, (.5, .68, 1.0), .9, name='rim'); bl.light('AREA', (0, -2.6, 1.6), (0, 0, 0), 12, bl.kelvin(2700), 1.6, name='fill'); bl.light('AREA', (-.2, 3.6, 3.4), (0, .3, 0), 70, bl.kelvin(4000), 2.6, name='gold_sky'); cam = aim((.10, -3.75, 4.05), (.0, -.09, .04), 76, .72, (-.02, .10, .08))
elif CAM_ == 'I_sign':
    loc, tgt = (-1.50, -5.1, .86), (-.86, 0, 1.555); m = T.build(T.materials(), loc, foot_power=26); T.easel(m, (-1.185, -.80, -.075), ['FRANK LEE', 'NEVER', 'TOLD A LIE'], .95, .80, 8, size=.228, ink='#3a0806', card='#c4ae84'); man, info = frank_at(A['e'] or 'open_', 'oath2', headrot=(-3, 3, -1)); stage_lights(1.0); bl.light('SPOT', (-2.4, -4.6, 3.4), (-1.18, -.8, .75), 40, bl.kelvin(4200), .25, spot=26, blend=.9, name='side_sign'); bl.light('AREA', (-2.6, -4.8, 4.0), (MX, 0, 2.2), 120, bl.kelvin(4300), 1.4, name='close_key')
    cam = aim(loc, tgt, 52, .30, (-1.185, -.83, .80) if A['var'] != 'face' else (MX, -.4, 2.8))
elif CAM_ == 'I_card':
    m = T.build(T.materials(), CAM_A, foot_power=26); T.easel(m, (-1.185, -.80, -.075), ['HUMANS 1', 'MACHINES 0'], .95, .80, 8, size=.228, ink='#3a0806', card='#c4ae84'); man, info = frank_at(A['e'] or 'caught', 'both', headrot=(3, -4, 6)); stage_lights(1.0); bl.light('SPOT', (-1.9, -4.6, 3.4), (-1.18, -.8, .80), 60, bl.kelvin(4200), .25, spot=22, blend=.9, name='side_sign')
    cam = aim(CAM_A, (-1.16, -.80, .70), 258, .8, (-1.185, -.84, .80))
elif CAM_ == 'I_ros':
    m = T.build(T.materials(), CAM_A, foot_power=26); man, info = frank_at(A['e'] or 'caught', 'both', headrot=(3, -4, 6)); stage_lights(.9); bl.light('AREA', (-2.6, -4.8, 3.4), (MX, 0, 1.7), 130, bl.kelvin(4300), 1.2, name='close_key'); bl.light('AREA', (1.4, -3.4, 2.0), (MX, 0, 1.6), 26, (.62, .78, 1.0), 1.2, name='close_fill')
    ro = [o for o in bpy.data.objects if o.name.startswith(('ros1', 'ros2', 'rosc', 'rost', 'tail'))]; bpy.context.view_layer.update(); c0 = np.array(next(o for o in ro if o.name.startswith('rosc')).matrix_world.translation); nz_ = np.array(next(o for o in ro if o.name.startswith('rosc')).matrix_world.to_3x3() @ Vector((0, 0, 1))); nz_ /= np.linalg.norm(nz_)
    piv = c0 + np.array([.10, 0, .20]); q_ = Matrix.Translation(Vector([0, -.10, -.14])) @ Matrix.Translation(Vector(piv)) @ Matrix.Rotation(R(-118), 4, Vector(nz_)) @ Matrix.Rotation(R(-16), 4, 'X') @ Matrix.Translation(Vector(-piv))
    for o in ro: o.matrix_world = q_ @ o.matrix_world
    cam = aim((c0[0] + .22, -6.2, c0[2] + .15), (c0[0] + .10, c0[1], c0[2] - .02), 104, .42, tuple(c0 + np.array([0, -.10, -.1])))
elif CAM_ == 'I_comb':
    loc, tgt = (-1.0, -5.0, 3.05), (-.34, 0, 2.98); m = T.build(T.materials(), loc, foot_power=26); man, info = frank_at(A['e'] or 'caught', A['pose'] or 'behind', headrot=(2, 2, 4)); stage_lights(.55); bl.light('AREA', (-2.9, -4.4, 4.5), (MX, 0, 2.6), 270, bl.kelvin(4300), 1.1, name='close_key'); bl.light('AREA', (1.6, -4.2, 2.3), (MX, 0, 2.5), 34, (.62, .78, 1.0), 1.6, name='close_fill'); cam = aim(loc, tgt, 85, .34, tuple(fw((-.02, -.36, 2.98))))
elif CAM_ == 'I_coins':
    m = T.materials(); HS.ruler(0, 0, x0=-3, x1=3, depth=3.4, thick=.10); bl.light('AREA', (-.2, 2.2, 3.2), (0, 0, 0), 60, bl.kelvin(4800), 1.6, name='sky'); c1 = HS.coin('tick', .30); c1.location = (-.22, .34, .058); c1.rotation_euler = (0, 0, R(8)); c2 = HS.coin('?', .30, col=(.70, .68, .70)); c2.location = (.16, -.34, .09); c2.rotation_euler = (R(-7), R(8), R(-8)); bl.bevel_box('desk', (9, 9, .2), T.cutting_mat('hm2'), 0, 1, loc=(0, 0, -.5)); bl.world((.030, .030, .040), .5)
    bl.light('AREA', (-2.0, 1.6, 1.8), (0, 0, 0), 70, bl.kelvin(4300), .6, name='key'); bl.light('AREA', (2.0, 1.4, .8), (0, 0, 0), 30, (.5, .55, 1.0), .8, name='rim'); bl.light('AREA', (.2, -2.6, 1.2), (0, 0, 0), 10, bl.kelvin(3000), 1.4, name='fill'); cam = aim((.0, -1.75, 3.3), (-.02, .06, .06), 74, .55, (-.24, .10, .08))
elif CAM_ == 'I_gown':
    jm = J.mats(); house_back(beam=False); m = T.materials(); HS.judge(jm, 'clause', A['e'] or 'sorry', yaw=180, head=(6, -4, 0), loc=(0, HS.ROW_Y, HS.HEAD_Z), st=1.5); HS.ruler(HS.ROW_Y + .98, -.22, x0=-3.2, x1=3.2); pg = M.image_np('pg', __import__('jl.faces', fromlist=['x']).contract(1024, 1024, 5, .024)); pm = M.paper('scrollp', S.srgb('#e6dabf'), pg, trans=.06)
    HS.scroll(pm, [(0, HS.ROW_Y + .42, .10), (.02, HS.ROW_Y + .86, -.12), (.03, HS.ROW_Y + 1.22, -.20), (.03, HS.ROW_Y + 1.30, -.60), (.02, HS.ROW_Y + 1.36, -1.20), (.0, HS.ROW_Y + 1.60, -1.43), (-.06, HS.ROW_Y + 2.1, -1.44), (-.12, HS.ROW_Y + 2.6, -1.43), (-.18, HS.ROW_Y + 3.0, -1.44)], .74, .20); bl.world((.020, .030, .042), .5)
    bl.light('AREA', (-1.7, -1.6, 3.0), (0, -4.0, -.6), 320, bl.kelvin(4200), 1.2, name='key'); bl.light('AREA', (1.9, -7.2, 2.6), (0, -5.6, .4), 110, (.35, .62, 1), .9, name='rim'); bl.light('AREA', (0, -2.0, 6.5), (0, -12, 0), 900, bl.kelvin(4000), 5.0, name='house_wash'); cam = aim((-.62, .55, -.30), (-.02, -4.9, -.22), 50, 1.1, (-.16, HS.ROW_Y + 3.0, -1.2))
# ================================================================================================ J: the little world
elif CAM_ == 'J':
    m = T.build(T.materials(), CAM_A, foot_power=26); man, info = frank_at(A['e'] or 'warm', 'oath', headrot=(-3, 2, 4)); mirror_for(m, CAM_A); T.easel(m, (-1.185, -.80, -.075), ['FRANK LEE', 'NEVER', 'TOLD A LIE'], .95, .80, 8, size=.228, ink='#3a0806', card='#b39d74'); HS.shoebox(m)
    jm = J.mats(); X = HS.xs
    for k, (w_, e1, e2) in enumerate((('clause', 'polite', ''), ('chatty', 'hype', ''), ('you', '', ''), ('gemmini', 'wow', 'doubt'), ('grock', 'smirk', ''))):
        if w_ == 'you': HS.you_chair(m, X(k), HS.ROW_Y, power=9); continue
        HS.judge(jm, w_, e1, e2 or 'doubt', loc=(X(k), HS.ROW_Y, HS.HEAD_Z), yaw=180, st=1.5); HS.seat(m, w_, X(k), HS.ROW_Y, HS.HEAD_Z, 180, seed=3 + k)
    HS.ruler(HS.ROW_Y + .98, .12, x0=-3.2, x1=3.2); HS.audience(rows=9, spread=46); bl.bevel_box('table', (260, 260, .2), T.cutting_mat('hmat'), 0, 1, loc=(0, 0, HS.FLOOR - .10)); stage_lights(1.0)
    for o in bpy.data.objects:
        if o.name.startswith('wing'): o.hide_render = True
    bl.light('AREA', (0, -1.5, 5.8), (0, -.5, 0), 120, bl.kelvin(3400), 3.0, name='in_box'); bl.light('AREA', (-7, -16, 13), (0, -7, 0), 1500, bl.kelvin(3300), 3.0, name='room'); bl.light('AREA', (9, -4, 9), (0, -5, 0), 700, (.4, .6, 1), 3.0, name='room_cool'); bl.world((.022, .026, .036), .6)
    T.tape_measure(m, [(-9.5, -13.0, -1.44), (-6.0, -14.5, -1.44), (-2.5, -19.2, -1.42), (2.5, -20.6, -1.42), (6.5, -18.2, -1.44), (9.0, -13.5, -1.44)], width=.9); T.button((6.1, -3.4, -1.36), .55, '#b0413a', (0, 0, 20)); T.button((7.2, -4.9, -1.36), .42, '#e0b040', (8, 0, 50)); T.button((-6.3, -2.6, -1.36), .50, '#3a7d86', (0, 0, 10)); T.button((-7.0, -4.4, -1.30), .36, '#efe6d2', (0, 12, 10))
    for k, (x, y) in enumerate(((-6.6, 1.4), (6.4, 1.2), (7.8, -1.2))): q = bl.empty('spoolbig', (x, y, HS.FLOOR)); T.spool(m, k * 2 + 1, r=.85, h=1.5, parent=q)
    cam = aim((0, -19.5, 14.0), (0, -4.6, -.1), 38, 1.2, (0, -2.5, 1.0))
else: raise SystemExit('no such camera: ' + CAM_)
if A['cam'] in ('B', 'C', 'D', 'H', 'J', 'I_sign', 'I_comb'):
    for o in bpy.data.objects:
        if o.name.startswith('fb') and o.type == 'MESH' and CAM_ in ('D',): o.visible_glossy = False
bpy.context.view_layer.update()
W_, H_ = A['w'], A['h']
if A['passes'] == 'full': bl.render(f'out/{NAME}', W_, H_, A['spp'], border=bd, look=LOOK)
else:
    json.dump(dict(screens=corners(cam, W_, H_), w=W_, h=H_), open(f'out/{NAME}.json', 'w')) if os.path.isdir('out') else None
    set_emit(0.0); bl.render(f'out/{NAME}_off', W_, H_, A['spp'], border=bd, look=LOOK)
    for o in bpy.data.objects:
        if o.type == 'LIGHT': o.hide_render = True
    bl.world((0, 0, 0), 0)
    for mt in bpy.data.materials:                                                  # nothing else glows in the light pass
        if mt.node_tree and not mt.name.startswith('m_'):
            for n in mt.node_tree.nodes:
                if n.bl_idname == 'ShaderNodeEmission': n.inputs[1].default_value = 0 if not n.inputs[1].links else n.inputs[1].default_value
                if n.bl_idname == 'ShaderNodeEmission' and n.inputs[1].links: [mt.node_tree.links.remove(l) for l in list(n.inputs[1].links)]; n.inputs[1].default_value = 0
    fam = {'clause': [('clause_face',), ('clause_tick',)], 'chatty': [('chatty_face',)], 'grock': [('grock_face',)], 'gemmini': [('gem_face',), ('mini_face',)]}[who]
    for f_ in fam:
        set_emit(white=True, only=f_); bl.render(f'out/{NAME}_glow_{f_[0]}', W_, H_, max(32, A['spp'] // 2), border=bd, look=LOOK)
        bl.render(f'out/{NAME}_mask_{f_[0]}', W_, H_, 96, border=bd, look=LOOK, bounces=(0, 0, 0, 0), denoise=False, noise=.002)
