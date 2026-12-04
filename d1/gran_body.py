# Direction 1, the Friday robber: the grandmother, all of her. Tiny (about two-thirds of Frank), round and quick. A mustard
# cardigan she buttoned one button off, a tissue up her left sleeve, a small floral dress, thick tights, sensible shoes with
# Velcro straps, and the big handbag with the two enamel mugs (his and hers, from d1/props.py) over her left arm.
# Units: the stage's (feet on z = 0, facing -Y); the top of her bun is about 2.2. Her hands are the same clay as Frank's best.
#   build(E, pose, mask='bandit', ...) -> (root, info)     pose: stand | giggle | laugh | moved | curtsy | rob
import numpy as np, bpy, math
from mathutils import Matrix
from jl import bl, sdf as S, mats as M, garment as G, hand as H, wool as W
from jl.skin import skin_paint, clay_disp
from jl.sdf import srgb, v3
from . import gran, gran_head as GH, props as P

R = math.radians
HSC = .46                                                     # her head's scale (head units -> the stage)
NECK = np.array([0, .03, 1.10])                               # where her head tilts from: a short old neck, her chin near her collar
HEAD_AT = (0, -.035, .40)                                     # the head's centre, from the neck
BAG_SC = .95                                                  # the props' bag is twice life size against her: nearly all of it (one size everywhere)


class GranHands(H.Style):
    """Her hands: small, knobbly, quick. Bigger knuckles, thinner fingers than Frank's."""
    length = {'index': (.44, .29, .23), 'middle': (.48, .31, .24), 'ring': (.44, .30, .23), 'little': (.35, .23, .19)}
    radius = {'index': (.120, .108, .098, .086), 'middle': (.124, .112, .100, .088), 'ring': (.118, .106, .096, .084), 'little': (.104, .094, .086, .076)}
    thumb_rad = (.172, .140, .124, .100)
    knuckle = 1.45; plump = .92; flesh = .80; crease = 1.2


def materials():
    m = gran.materials()
    m['hskin'] = M.clay('g_hskin', scale=1.4, sss=.18, rough=.60, sss_s=.035, prints=.20, lumps=.28)     # Frank's best hands' clay
    m['nail'] = M.plain('g_nail', srgb('#e6b2a2'), .45, sss=.3)
    m['cardi'] = gran.knit_mat('g_cardigan', GH.GAUGE)
    m['dress'] = floral('g_dress')
    m['tights'] = M.cloth('g_tights', srgb('#3d2f3a'), srgb('#5a4654'), uvscale=150, kind='plain', flecks=0, sheen=.5, bumps=.25, rough=.75)
    m['shoe'] = M.leather('g_shoe', srgb('#1b2033'), .30, 2.4, worn=srgb('#3a4466'))
    m['strap'] = M.felt('g_strap', srgb('#262c44'), scale=6, sheen=.5)
    m['sole'] = M.plain('g_sole', srgb('#d9d0bf'), .6)
    m['button'] = M.plain('g_button', srgb('#3a2414'), .28, coat=.6)
    m['gold'] = M.metal('g_gold', (.85, .62, .26), .18)
    m['garnet'] = M.plain('g_garnet', srgb('#6e0d1a'), .08, coat=1.0, spec=.8)
    m['tissue'] = M.plain('g_tissue', srgb('#f4f1ea'), .85, sss=.5, sheen=.3)
    return m


def floral(name):
    """A small floral print: little cream and deep-rose five-petal flowers with yellow middles on a light dusty rose."""
    mm, t = M.new(name); co = M.coord(t)
    sc = M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (40, 40, 40)}, operation='MULTIPLY')
    vo = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': sc, 'Scale': 1.0, 'Randomness': .85}, voronoi_dimensions='3D', feature='F1')
    d = vo.outputs['Distance']; cell = M.nd(t, 'ShaderNodeSeparateColor', {0: vo.outputs['Color']})
    loc = M.nd(t, 'ShaderNodeVectorMath', {0: sc, 1: vo.outputs['Position']}, operation='SUBTRACT')
    sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: loc})
    ang = M.mth(t, 'ARCTAN2', sp.outputs[2], M.mth(t, 'ADD', sp.outputs[0], sp.outputs[1]))
    petal = M.mth(t, 'ADD', .23, M.mth(t, 'MULTIPLY', M.mth(t, 'COSINE', M.mth(t, 'MULTIPLY', ang, 5.0)), .07))
    flower = M.mth(t, 'LESS_THAN', d, petal)
    keep = M.mth(t, 'GREATER_THAN', cell.outputs[0], .30)                     # not every cell has a flower
    flower = M.mth(t, 'MULTIPLY', flower, keep)
    mid = M.mth(t, 'MULTIPLY', M.mth(t, 'LESS_THAN', d, .085), keep)
    which = M.mth(t, 'GREATER_THAN', cell.outputs[1], .55)
    petals = M.mixc(t, which, srgb('#a8475f'), srgb('#f8f1e7'))
    base = M.mixc(t, flower, srgb('#d6a2a6'), petals)
    base = M.mixc(t, mid, base, srgb('#e7b83c'))
    nz = M.noise(t, co, 260, 3, .6)
    b = M.bump(t, nz, .18, .002)
    M.out(t, M.principled(t, color=base, rough=.78, spec=.2, sheen=.4, sheen_rough=.4, normal=b)); return mm


# ------------------------------------------------------------------------------------------------ the figure under the clothes
def core():
    f = S.ellip((0, .00, .90), (.325, .245, .235))                              # chest
    f = S.union(f, S.ellip((0, .035, .70), (.345, .275, .20)), k=.16)            # tummy and hips
    f = S.union(f, S.ellip((0, .10, .985), (.265, .165, .150)), k=.12)           # a little stoop
    for s in (-1, 1):
        f = S.union(f, S.sphere((s * .265, .035, 1.005), .105), k=.10)          # round shoulders
    return f


# poses: per arm (elbow, wrist, hand pose, fingers' direction, the way the palm faces); legs; the body's lift and lean; the bag
POSES = dict(
    stand=dict(r=((-.385, .07, .745), (-.37, .01, .535), 'rest', (0, -.12, -1), (1, .15, 0)),
               l=((.430, .08, .775), (.470, -.16, .920), 'hold', (.05, -1, .25), (-.6, 0, -.8)), bag='l', lift=0.0, lean=0.0, legs='stand'),
    giggle=dict(r=((-.31, -.26, .76), (-.10, -.54, .89), 'heart', (.35, -.40, .80), (.05, 1, .10)),        # fingertips across her lips, her nose free
                l=((.40, .02, .78), (.16, -.28, .80), 'rest', (-1, -.15, .05), (0, 1, .1)), bag='l', lift=.02, lean=-2.0, legs='stand'),
    laugh=dict(r=((-.445, -.02, .97), (-.41, -.15, 1.23), 'open', (-.14, -.12, 1), (0, -1, .12)),
               l=((.445, -.02, .97), (.41, -.15, 1.23), 'open', (.14, -.12, 1), (0, -1, .12)), bag=None, lift=0.0, lean=-4.0, legs='stand'),
    moved=dict(r=((-.37, -.17, 1.00), (-.20, -.38, 1.33), 'pinch', (.12, .10, 1), (.2, 1, .1)),
               l=((.37, .06, .78), (.12, -.27, .86), 'rest', (-1, -.15, .05), (0, 1, .1)), bag=None, lift=0.0, lean=-3.0, legs='stand', tissue='r'),
    curtsy=dict(r=((-.48, -.04, .70), (-.68, -.12, .52), 'pinch', (-.30, -.3, -1), (1, .2, 0)),
                l=((.48, -.04, .70), (.68, -.12, .52), 'pinch', (.30, -.3, -1), (-1, .2, 0)), bag=None, lift=-.12, lean=12.0, legs='curtsy',
                pull=[((-.22, -.05, .56), (-.68, -.14, .47)), ((.22, -.05, .56), (.68, -.14, .47))]),   # her skirt held out at both sides: a fan from hip and hem
    sit=dict(r=((-.33, -.06, .80), (-.17, -.27, .66), 'rest', (.3, -1, -.15), (0, 0, -1)), l=((.33, -.06, .80), (.17, -.27, .66), 'rest', (-.3, -1, -.15), (0, 0, -1)),
             bag=None, lift=0.0, lean=-3.0, legs='sit'),                        # sitting in her dent, hands in her lap (her bag stands beside her: bag_at)
    rob=dict(r=((-.430, .08, .775), (-.470, -.16, .920), 'rest', (-.05, -1, .25), (.6, 0, -.8)),
             l=((.470, -.06, 1.18), (.620, -.130, 1.430), 'gun', None, None), bag='r', lift=.085, lean=5.0, legs='tiptoe', aim=(.86, -.16, .48), back=(-.45, -.35, .82)),
)


def build(E, pose='stand', mask='bandit', detail=1.0, fur=1.0, headrot=None, m=None, aim=(0.1, -1.0, .30), bag_sc=None, bag_yaw=0.0, ban_sc=1.0,
          strap=1.0, rest=-.065, hook_at=.70, mug_lean=0.0, gun=None, arms=None, neck_off=(0.0, 0.0, 0.0), bag_swing=0.0, reuse=None, bag_at=None):
    """The whole woman. Returns the root empty and the places other things need (the banana's grip, the bag)."""
    m = m or materials(); info = {}; d = 1 / detail; po = POSES[pose]
    if gun:                                                                     # the scene poses her banana arm: elbow, wrist, aim, back of the hand
        po = dict(po); po['l'] = (gun['el'], gun['wr'], 'gun', None, None); po['aim'] = gun['aim']; po['back'] = gun.get('back', (0, 0, 1.0))
    if arms:                                                                    # the scene poses an arm: (elbow, wrist, hand pose or blend, fingers, palm)
        po = dict(po); po.update(arms)

    def keep(o, p=None):
        o.parent = p if p is not None else root; return o
    off = np.array([0, .03, .62])                                               # the upper body is built round this point
    if reuse is None:                                                           # (reuse: a previous build of her; only the parts whose inputs changed are rebuilt)
        root = bl.empty('gran'); up = bl.empty('gran_up', parent=root); parts = {}
        neck = bl.empty('gran_neck', parent=up); neck.matrix_parent_inverse = Matrix.Translation([-float(a) for a in off])
    else:
        root, up, neck, parts = reuse['root'], reuse['up'], reuse['neck'], reuse['parts']
    up.location = (0, .03, .62 + po['lift']); up.rotation_euler = (R(-po['lean']), 0, 0)      # everything above her hips: lifts on tiptoe, leans
    neck.location = [float(a) + float(b_) for a, b_ in zip(NECK, neck_off)]
    neck.rotation_euler = [R(a) for a in (headrot if headrot is not None else GH.POSE.get('neutral'))]
    bef = {}

    def fresh(name, key):
        """True if this part must be built (its old objects removed); False if the previous one still fits (its results restored)."""
        old = parts.get(name)
        if old is not None and old[0] == key:
            info.update(old[2]); return False
        if old is not None:
            for nm_ in old[1]:
                ob_ = bpy.data.objects.get(nm_)
                if ob_ is not None: bpy.data.objects.remove(ob_, do_unlink=True)
        bef[name] = set(bpy.data.objects.keys()); return True

    def done(name, key, **res):
        parts[name] = (key, [o.name for o in bpy.data.objects if o.name not in bef[name]], res); info.update(res)

    def kup(o):
        o.parent = up; o.matrix_parent_inverse = Matrix.Translation([-float(a) for a in off]); return o
    b = core(); mustard = np.array(srgb('#c9962a'))                          # (the cardigan's colour: its sleeves need it too)
    kd = repr((po.get('pull'), po['legs'], d))
    if fresh('dress', kd):
        # ---------------------------------------------------------------- the dress: a bodice under the cardigan, the skirt below it
        skirt = S.union(S.grow(b, .016), S.scale3(S.cone((0, .045, .64), (0, .060, .300), .330, .445), (1, .82, 1)), k=.08)
        pulls = po.get('pull') or []
        for pl in ([pulls] if pulls and not isinstance(pulls, list) else pulls):    # a fold of the skirt pulled out to each hand that holds it
            a_, b_ = (np.array(v, float) for v in pl); mid_ = (a_ + b_) / 2 + np.array([0, -.02, -.06])
            hem_ = np.array([a_[0] * 1.15, a_[1], .33])                           # and from the hem: the fold fans out to her fingers
            fan = S.union(S.tube([tuple(a_), tuple(mid_), tuple(b_)], [.19, .13, .045]), S.tube([tuple(hem_), tuple((hem_ + b_) / 2), tuple(b_)], [.17, .11, .045]), k=.08)
            skirt = S.union(skirt, fan, k=.10)
        skirt = S.inter(skirt, S.halfspace((0, 0, -1), -.310 + .006), k=.01)
        if po['legs'] == 'sit':                                                # sitting: the skirt over her lap, falling a little at her knees
            skirt = S.union(S.grow(b, .016), S.scale3(S.cone((0, .045, .64), (0, .05, .50), .330, .370), (1, .82, 1)), k=.08)
            skirt = S.union(skirt, S.union(S.box((0, -.15, .57), (.30, .20, .065), .06), S.box((0, -.33, .47), (.29, .045, .13), .045), k=.05), k=.06)
            skirt = S.inter(skirt, S.halfspace((0, 0, -1), -.33), k=.01)

        def sfold(P, N):
            a = np.arctan2(P[:, 0], -(P[:, 1] - .04)); lo_ = np.clip((.62 - P[:, 2]) / .25, 0, 1)
            return (.012 * lo_ * np.sin(a * 9 + 1.3 * np.sin(a * 2.3)) + .005 * S.fbm(P * 6, 2, 31)).astype(np.float32)
        kup(bl.sculpt('g_skirt', skirt, (-.55, -.45, .28), (.55, .5, 1.2), .010 * d, m['dress'], disp=sfold))
        # ---------------------------------------------------------------- the cardigan: knitted, buttoned one button off
        card0 = S.grow(b, .042)

        def hem(P):                                                                 # one side hangs lower: the buttons are one hole out
            return np.float32(.565) - np.where(P[:, 0] < 0, np.float32(.055), np.float32(0)) * np.clip(-P[:, 1] / .1, 0, 1) - P[:, 2]
        vee = lambda P: S.smax(np.abs(P[:, 0]) - (np.float32(.035) + (P[:, 2] - np.float32(.84)) * np.float32(.42)) + np.where(P[:, 0] < 0, np.float32(-.02), np.float32(.012)),
                               np.float32(.0) + P[:, 1] - np.float32(.02), .02)          # the V of the neck, not quite even
        neckhole = S.cone((0, .04, .98), (0, .04, 1.4), .125, .15)
        card = lambda P: S.smax(S.smax(S.smax(card0(P), hem(P), .015), -vee(P), .02), -neckhole(P), .02)
        cuv = lambda P, N: np.stack([np.arctan2(P[:, 0], -(P[:, 1] - .04)) * .30 * 2.4, P[:, 2] * 2.4], 1)

        def cpaint(P, N):
            h, row, col = GH.knit_cells(cuv(P, N)); rng_ = np.random.default_rng(5); jit = rng_.normal(size=4096) * .04
            c = np.tile(mustard, (len(P), 1)) * (1 + jit[(row * 131 + col * 31) % 4096][:, None]) * (.84 + .18 * h[:, None])
            return np.clip(c * (1 + .06 * S.fbm(P * 4, 2, 7)[:, None]), 0, 1)

        def cdisp(P, N):
            h, row, col = GH.knit_cells(cuv(P, N)); rib = np.clip(1 - (P[:, 2] - .53) / .06, 0, 1)
            a = np.arctan2(P[:, 0], -(P[:, 1] - .04))
            return (.0055 * (h - .4) * (1 - rib) + .006 * np.sin(a * 70) ** 2 * rib + .006 * S.fbm(P * 3, 2, 9)).astype(np.float32)
        C = bl.sculpt('g_cardigan', card, (-.55, -.45, .45), (.55, .45, 1.18), .0085 * d, m['cardi'], disp=cdisp, paint=cpaint, uv=cuv, keep=True); kup(C[0])
        # the placket and the buttons: five down her front, the top hole empty, the bottom button with no hole to go in
        for j, z in enumerate((.84, .76, .68, .60, .515)):
            p0 = GH.snap(card0, [(.010 + .004 * j, -.35, z)], off=.004)[0]
            nn = S.grad(card0, p0[None].astype(np.float32), .01)[0]
            if j == 0:                                                              # the empty buttonhole at the top
                kup(bl.tube_mesh('g_hole', [p0 + nn * .006 + v3(-.016, 0, 0), p0 + nn * .006 + v3(.016, 0, 0)], .0045, m['button'], seg=8))
                continue
            bt = bl.lathe('g_button', [(.001, .010), (.018, .010), (.022, .006), (.023, -.002), (.001, -.004)][::-1], m['button'], seg=24)
            bt.rotation_euler = Matrix(S.frame(nn).tolist()).to_euler(); bt.location = [float(x) for x in (p0 + nn * .008 + v3(0, 0, .012 * (j == 4) * -1))]; kup(bt)
        done('dress', kd)
    # ---------------------------------------------------------------- arms, sleeves, hands
    sh = {'r': np.array([-.290, .045, 1.005]), 'l': np.array([.290, .045, 1.005])}
    for k, sx in (('r', -1), ('l', 1)):
        ka = repr((po[k], po.get('aim') if po[k][2] in ('gun', 'grip') else None, po.get('back') if po[k][2] == 'gun' else None, ban_sc, d))
        if not fresh('arm_' + k, ka): continue
        res0 = dict(info)
        el, wr, hp, fy, fc = po[k]; el = np.array(el, float); wr = np.array(wr, float); s0 = sh[k]
        pts = [s0, s0 + (el - s0) * .5, el, el + (wr - el) * .5, wr]
        L = G.Limb(pts, [.090, .084, .078, .070, .064], smooth=5, k=.02)
        T = wr - pts[-2]; T = T / np.linalg.norm(T); e = wr + T * .004
        bore = S.cone(tuple(e - T * .02), tuple(e + T * .2), .046, .05); near = S.sphere(tuple(e), .25)

        def fcut(Pp, L=L, T=T.astype(np.float32), e=e.astype(np.float32), bore=bore, near=near):
            plane = np.where(near(Pp) < 0, (Pp - e) @ T, np.float32(-1.0))
            return S.smax(S.smax(L.f(Pp), plane.astype(np.float32), .012), -bore(Pp), .008)
        sof = G.soft_folds(L, .006, seed=4 + sx)

        def sdisp(Pp, N, L=L, sof=sof):
            uvv = L.uv(Pp) * 2.4; h, row, col = GH.knit_cells(uvv); s, a, r = L.param(Pp); cuff = np.clip(1 - (L.L[-1] - s) / .07, 0, 1)
            return (.005 * (h - .4) * (1 - cuff) + .005 * np.sin(a * 16) ** 2 * cuff + sof(Pp, N)).astype(np.float32)

        def spaint(Pp, N, L=L):
            h, row, col = GH.knit_cells(L.uv(Pp) * 2.4)
            return np.clip(np.tile(mustard, (len(Pp), 1)) * (.84 + .18 * h[:, None]) * (1 + .06 * S.fbm(Pp * 4, 2, 8)[:, None]), 0, 1)
        lo_ = (L.P - L.R[:, None]).min(0) - .06; hi_ = (L.P + L.R[:, None]).max(0) + .06
        A_ = bl.sculpt('g_sleeve_' + k, fcut, tuple(lo_), tuple(hi_), .0085 * d, m['cardi'], disp=sdisp, paint=spaint, uv=lambda Pp, N, L=L: L.uv(Pp) * 2.4, keep=True)
        kup(A_[0]); info['sleeve_' + k] = A_
        info['wrist_' + k] = wr; info['fore_' + k] = T
        if hp == 'grip':                                                       # the banana hand: points it like a pistol
            Dv = np.asarray(po.get('aim', aim), float); Dv /= np.linalg.norm(Dv)
            X = -Dv if sx < 0 else Dv                                          # (a left hand is a mirror image: its index side is +X)
            Y = np.array([0, 0, -1.0]) - (np.array([0, 0, -1.0]) @ X) * X; Y /= np.linalg.norm(Y); Z = np.cross(X, Y)
            Rm = np.stack([X, Y, Z], 1)
        elif hp == 'gun':                                                      # the index finger along the banana, the others round its stalk
            Y = np.asarray(po.get('aim', aim), float); Y /= np.linalg.norm(Y); Zb = np.asarray(po.get('back', (0, 0, 1.0)), float)
            Z = Zb - (Zb @ Y) * Y; Z /= np.linalg.norm(Z); X = np.cross(Y, Z); Rm = np.stack([X, Y, Z], 1)
        else:
            Y = np.asarray(fy, float); Y /= np.linalg.norm(Y); f_ = np.asarray(fc, float); f_ = f_ - (f_ @ Y) * Y; f_ /= np.linalg.norm(f_)
            X = np.cross(Y, -f_); Rm = np.stack([X, Y, -f_], 1)
        Mx = put_hand({'gun': 'point', 'hold': 'grip'}.get(hp, hp) if isinstance(hp, str) else hp, Rm, wr, sx > 0, m, kup, d, ring=('garnet', 'middle') if k == 'r' else ('gold', 'ring'))
        info['hand_' + k] = Mx
        if hp == 'gun':
            ban = P.banana(P.materials(), 'gran_banana'); hsc = .185
            Rb = Matrix(((0, -1, 0), (1, 0, 0), (0, 0, 1))).to_4x4()                # its length along her finger, its curve to the back of her hand
            ban.matrix_world = Mx @ Matrix.Translation((-.06, .30 + .365 * ban_sc / hsc, -.30)) @ Rb @ Matrix.Scale(ban_sc / hsc, 4); kup(ban); info['banana'] = ban
        if hp == 'grip':                                                       # the banana, gripped near its stalk, pointing out past her index finger
            ban = P.banana(P.materials(), 'gran_banana')
            Rb = Matrix(((-1, 0, 0), (0, 0, -1), (0, -1, 0))).to_4x4()
            ban.matrix_world = Mx @ Matrix.Translation((-.60, .40, -.34)) @ Rb @ Matrix.Scale(1 / .185, 4); kup(ban); info['banana'] = ban
        done('arm_' + k, ka, **{kk: v for kk, v in info.items() if kk not in res0 or res0[kk] is not v})
    # the tissue: up her left sleeve, or in her right hand dabbing her eye
    kt = repr((po.get('tissue'), po['r'] if po.get('tissue') == 'r' else po['l'], d))
    if fresh('tissue', kt):
        tis = tissue(m)
        if po.get('tissue') == 'r':
            Mx = info['hand_r']; tis.matrix_world = Mx @ Matrix.Translation((-.36, 1.05, -.10)) @ Matrix.Scale(2.2, 4); tis.parent = up
            tis.matrix_parent_inverse = Matrix.Translation([-float(a) for a in off])
        else:
            wr, T = info['wrist_l'], info['fore_l']; nn = np.cross(T, (0, 0, 1.0)); nn /= np.linalg.norm(nn)
            tis.location = [float(x) for x in (wr - T * .015 + nn * .050 + v3(0, 0, .02))]; tis.rotation_euler = Matrix(S.frame(T).tolist()).to_euler(); tis.scale = (.42,) * 3; kup(tis)
        done('tissue', kt)
    # ---------------------------------------------------------------- the head
    hst = parts.get('head_state')                                              # her head rebuilds only the parts that changed (gran.head)
    hr, hd = gran.head(E, detail=detail, fur=fur, m=m, mask=mask, reuse=hst); hr.parent = neck; hr.location = HEAD_AT; hr.scale = (HSC,) * 3
    parts['head_state'] = hd.state; info['head'] = hr; info['hd'] = hd
    if fresh('neck_pearls', repr(d)):
        kup(bl.sculpt('g_neck', S.cone((0, .035, 1.00), (0, .035, 1.17), .115, .100), (-.2, -.2, .95), (.2, .25, 1.3), .010 * d, m['skin'], disp=clay_disp, paint=lambda P, N: np.tile(np.array(srgb('#e4a787')), (len(P), 1))))
        # ---------------------------------------------------------------- her pearls: a short string at the neckline
        rest_on = S.union(S.grow(b, .016 + .019), S.cone((0, .035, 1.00), (0, .035, 1.17), .115 + .019, .100 + .019), k=.04)
        th = np.radians(np.linspace(-118, 118, 23)); ring = np.stack([.150 * np.sin(th), .035 - .150 * np.cos(th), 1.035 - .060 * np.cos(th / 2) ** 6], 1)
        for q in GH.snap(rest_on, ring.astype(np.float32), off=0.0):
            kup(bl.sculpt('g_neckpearl', S.sphere(tuple(q), .019), q - .03, q + .03, .0026, m['pearl']))
        done('neck_pearls', repr(d))
    # ---------------------------------------------------------------- legs, tights, shoes
    kl = repr((po['legs'], po['lift'], po.get('feet_z'), d))
    if fresh('legs', kl):
        legs(po, m, keep, d, info); done('legs', kl)
    # ---------------------------------------------------------------- the handbag, over her left forearm, the mugs in it
    if po.get('bag') or bag_at is not None:
        bsc = bag_sc or BAG_SC; kb = repr((bsc, strap, mug_lean, d))
        if fresh('bag', kb):                                                   # the bag's shape (and its mugs' seats) is a part; where it is, is set every time
            pm = P.materials(); bag = P.handbag(pm, 'gran_bag')
            if strap != 1.0: short_strap(bag, pm, strap)
            if mug_lean:                                                       # her arm between the mugs: each leans a little further out
                for o in list(bag.children):
                    for nm_, a_ in (('gran_bag_mug_a', (-.163, .362, 180, -6 - mug_lean, 9)), ('gran_bag_mug_b', (.160, .372, 0, 6 + mug_lean, 9))):   # (props' new V: lean 16, fwd 9)
                        if o.name == nm_ or o.name.startswith(nm_ + '.'): o.matrix_world = Matrix(np.asarray(P.mug_in_bag(*a_)).tolist())
            done('bag', kb, bag=bag)
        bag = info['bag']
        if bag_at is not None:                                                 # standing on something beside her (a step), in her root's frame: (x, y, z, turn)
            x_, y_, z_, yw_ = bag_at; bag.parent = root; bag.matrix_parent_inverse = Matrix.Identity(4)
            bag.matrix_basis = Matrix.Translation((float(x_), float(y_), float(z_))) @ Matrix.Rotation(R(yw_), 4, 'Z') @ Matrix.Scale(bsc, 4)
        else:
            bs = 1 if po['bag'] == 'l' else -1
            # the handle over her forearm, hook_at along it (rest = how far it rides up from the arm's middle: .093 puts it on top of the sleeve;
            # the defaults, .70 and -.065, are the first hang, so stills that don't ask for another are unchanged)
            el, wr = np.array(po[po['bag']][0]), np.array(po[po['bag']][1]); hook = el + (wr - el) * hook_at + v3(0, 0, .015 + rest)
            top = (.41 + .42 * strap + .019) * bsc
            # it hangs from the forearm, front to the front, and rests against her skirt, so its bottom swings out a little
            Mb = (Matrix.Translation([float(a) for a in hook]) @ Matrix.Rotation(R(bag_swing), 4, 'X') @ Matrix.Rotation(R(-18 * bs), 4, 'Y')
                  @ Matrix.Rotation(R(-14 * bs + bag_yaw), 4, 'Z') @ Matrix.Translation((0, 0, -top)) @ Matrix.Scale(bsc, 4))
            bag.parent = up; bag.matrix_parent_inverse = Matrix.Translation([-float(a) for a in off]); bag.matrix_basis = Mb
        info['bag'] = bag
    root['pose'] = pose; info['up'] = up; info['root'] = root; info['neck'] = neck; info['parts'] = parts
    return root, info


def short_strap(bag, pm, k, at=.340, zh=.40):
    """Her handbag's handle made shorter: its arch above the hinges brought down to k of its height, the brass loops with it.
    (The same handle as props.handbag draws; down to about k = .8 it still clears the mugs' rims.)"""
    for o in list(bag.children):
        if o.name.startswith(('gran_bag_handle', 'gran_bag_loop')): bpy.data.objects.remove(o, do_unlink=True)
    hp = [(-at - .004, 0, zh + .010), (-at * .86, 0, zh + .20), (-at * .52, 0, zh + .37), (0, 0, zh + .43), (at * .52, 0, zh + .37), (at * .86, 0, zh + .20), (at + .004, 0, zh + .010)]
    hp = [(x, y, zh + .010 + (z - zh - .010) * k) for x, y, z in hp]; C = S.catmull(hp, 12)
    q = bl.tube_mesh('gran_bag_handle', C, .019, pm['leather'], seg=16); q.parent = bag
    for s in (-1, 1):
        a = np.array(C[3 if s < 0 else -4]); ring = [tuple(a + .027 * np.array([math.cos(u), math.sin(u), 0])) for u in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
        q = bl.tube_mesh('gran_bag_loop', ring, .0055, pm['brass'], seg=8, closed=True); q.parent = bag


def put_hand(pose, Rm, wrist, left, m, keep, d=1.0, hs=.185, ring=None):
    st = GranHands(nails=True, lines=True, creases=True); hd = H.Hand(pose, st)
    Mx = Matrix(np.asarray(Rm, float).tolist()).to_4x4()
    if left:
        Mx = Mx @ Matrix.Diagonal((-1, 1, 1, 1))
    Mx = Matrix.Translation([float(a) for a in wrist]) @ Mx @ Matrix.Scale(hs, 4) @ Matrix.Translation((0, .56, 0))
    hk = ('gran_hand', repr(sorted(pose.items())) if isinstance(pose, dict) else pose, round(.016 * d, 6))     # a hand shape that comes back isn't sculpted again
    o = bl.sculpt_cached(hk, 'g_hand', hd.f, (-1.35, -1.25, -1.05), (1.15, 1.85, .75), .016 * d, m['hskin'], disp=clay_disp, paint=skin_paint(hd)); o.matrix_world = Mx; keep(o)
    for nf, zc in zip(hd.nails, hd.nail_c):
        q = bl.sculpt('g_nail', nf, np.array(zc) - .16, np.array(zc) + .16, .010, m['nail']); q.matrix_world = Mx; keep(q)
    if ring:                                                                   # a ring on the finger's first joint
        mat, fg = ring; j = np.asarray(hd.j[fg], float); a, b = j[0], j[1]; c = a + (b - a) * .45; ax = (b - a) / np.linalg.norm(b - a)
        r0 = GranHands.radius[fg][0] * 1.02; e1 = np.cross(ax, (0, 0, 1.0)); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        pts = [c + r0 * (np.cos(t) * e1 + np.sin(t) * e2) for t in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
        q = bl.tube_mesh('g_ring', pts, .030, m['gold'], seg=8, closed=True); q.matrix_world = Mx; keep(q)
        if mat == 'garnet':
            q = bl.sculpt('g_garnet', S.ellip(tuple(c + e2 * (r0 + .02)), (.05, .05, .035)), c - .3, c + .3, .006, m['garnet']); q.matrix_world = Mx; keep(q)
    return Mx


def tissue(m):
    """A crumpled paper tissue."""
    rng = np.random.default_rng(23); f = None
    for i in range(7):
        c = rng.normal(size=3) * .07; c[2] = abs(c[2]) * .6; R_ = S.euler(*rng.uniform(-60, 60, 3))
        p = S.move(S.box((0, 0, 0), (.11, .010, .085), .008), tuple(c), R_)
        f = p if f is None else S.union(f, p, k=.03)
    f = S.disp(f, lambda P: .012 * S.fbm(P * 18, 2, 3))
    return bl.sculpt('g_tissue', f, (-.3, -.3, -.3), (.3, .3, .3), .008, m['tissue'])


def legs(po, m, keep, d, info):
    lift = po['lift']; kind = po['legs']
    for sx in (-1, 1):
        if kind == 'tiptoe':
            hip = (sx * .115, .05, .62 + lift); kn = (sx * .12, -.01, .36 + lift * .7); base = np.array([sx * .118, .02, 0]); heel_up = 40
        elif kind == 'curtsy':
            back = sx < 0
            hip = (sx * .115, .05, .53); kn = (sx * .13, (.15 if back else -.11), .28); base = np.array([sx * .10, (.31 if back else .00), 0]); heel_up = 42 if back else 0
        elif kind == 'sit':                                                     # on a step: thighs forward, shins down, feet on the step below
            hip = (sx * .115, .05, .60); kn = (sx * .13, -.29, .58); base = np.array([sx * .125, -.36, po.get('feet_z', .34)]); heel_up = 0
        else:
            hip = (sx * .115, .05, .62); kn = (sx * .125, .03, .34); base = np.array([sx * .118, .06, 0]); heel_up = 0
        # the shoe: built flat, turned out a little, the heel lifted about the ball of the foot
        f0 = S.union(S.ellip((0, -.105, .050), (.068, .140, .052)), S.ellip((0, .010, .062), (.064, .095, .066)), S.ellip((0, -.175, .048), (.066, .075, .048)), k=.045)
        f0 = S.inter(f0, S.halfspace((0, 0, -1), -.016), k=.006)
        f0 = S.sub(f0, S.cone((0, .015, .095), (0, .02, .25), .046, .05), k=.01)            # the ankle goes in here
        sole = S.inter(S.grow(f0, .007), S.box((0, -.07, .010), (.12, .25, .012), .005))
        straps = S.inter(S.shell(S.grow(f0, .008), .010), S.union(S.box((0, -.085, .09), (.09, .018, .06)), S.box((0, -.035, .10), (.09, .018, .06))), k=.004)
        Mx = Matrix.Translation([float(a) for a in base])
        if heel_up:
            Mx = Matrix.Translation([float(a) for a in base + np.array([0, -.15, 0])]) @ Matrix.Rotation(R(heel_up), 4, 'X') @ Matrix.Translation((0, .15, 0))
        Mx = Mx @ Matrix(np.asarray(S.euler(0, 0, sx * 12), float).tolist()).to_4x4()
        for nm, f, mat in (('g_shoe', f0, m['shoe']), ('g_sole', sole, m['sole']), ('g_strap', straps, m['strap'])):
            o = bl.sculpt(nm, f, (-.2, -.3, -.02), (.2, .2, .2), .0055 * d, mat); o.matrix_world = Mx; keep(o)
        rz, rx = np.radians(sx * 12), np.radians(heel_up)                     # the same move in numpy: where the shoe's ankle opening ends up
        q = np.array([.015 * -np.sin(rz), .015 * np.cos(rz), .105])
        q = np.array([q[0], -.15 + (q[1] + .15) * np.cos(rx) - q[2] * np.sin(rx), (q[1] + .15) * np.sin(rx) + q[2] * np.cos(rx)]) if heel_up else q
        ank = base + q
        L = G.Limb([hip, kn, tuple(ank)], [.085, .068, .050], smooth=6, k=.02)
        keep(bl.sculpt('g_leg', lambda Pp, L=L: L.f(Pp), (-.5, -.4, .0), (.5, .5, .75), .0095 * d, m['tights'], uv=L.uv))
        info['ankle_' + ('r' if sx < 0 else 'l')] = ank
