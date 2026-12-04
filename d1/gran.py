# Direction 1, the Friday robber, assembled: her head under the mask she knitted (mask='hood': a balaclava, her silver bun out
# through the hole she left in the top; mask='bandit': a domino mask tied at the back, her silver hair combed back into the bun),
# her big round magnifying glasses on top. The body comes later, in the same clay as Frank.
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M, wool as W
from jl.sdf import srgb, v3
from . import frank, gran_head as GH

HAIR_D, HAIR_L, HAIR_T = srgb('#868a90'), srgb('#e3e5e8'), srgb('#f7f8f9')       # silver-white, a few greyer threads in it
SCALE = .50                         # her head in the film (Frank's is .56); the face sheet uses Frank's, for the same framing


# ------------------------------------------------------------------------------------------------ materials
def knit_mat(name='g_knit', g=GH.GAUGE):
    """Hand-knitted wool: colour from the paint, V stitches from the knit coordinates ('uv2'), a twist in the yarn, sheen."""
    m, t = M.new(name)
    col = M.attr(t, 'Col')
    sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: M.attr(t, 'uv2', 'Vector')})
    u = M.mth(t, 'DIVIDE', sp.outputs[0], g); v = M.mth(t, 'DIVIDE', sp.outputs[1], g * .72)
    ac = M.mth(t, 'ABSOLUTE', M.mth(t, 'SUBTRACT', M.mth(t, 'FRACT', u), .5))
    r = M.mth(t, 'SUBTRACT', M.mth(t, 'FRACT', M.mth(t, 'ADD', v, M.mth(t, 'MULTIPLY', ac, 1.15))), .5)
    a = M.mth(t, 'DIVIDE', M.mth(t, 'ABSOLUTE', M.mth(t, 'SUBTRACT', ac, .25)), .25)
    l1 = M.mth(t, 'MAXIMUM', M.mth(t, 'SUBTRACT', 1.0, M.mth(t, 'MULTIPLY', a, a)), 0.0)
    l2 = M.mth(t, 'MAXIMUM', M.mth(t, 'SUBTRACT', 1.0, M.mth(t, 'POWER', M.mth(t, 'DIVIDE', M.mth(t, 'ABSOLUTE', r), .52), 2.2)), 0.0)
    leg = M.mth(t, 'POWER', M.mth(t, 'MULTIPLY', l1, l2), .7)
    ply = M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', M.mth(t, 'ADD', r, M.mth(t, 'MULTIPLY', ac, 1.6)), 18.0))           # the twist of the plies
    h = M.mth(t, 'ADD', leg, M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', ply, leg), .14))
    co = M.attr(t, 'uv2', 'Vector')                                    # (in the knit's own coordinates: it travels with a moving sleeve)
    fz = M.noise(t, co, 58, 4, .7)
    b = M.bump(t, h, .62, .010)
    b = M.bump(t, fz, .30, .003, b)
    shade = M.maprange(t, leg, 0, 1, .74, 1.04)
    base = M.mixc(t, 1.0, col, M.nd(t, 'ShaderNodeCombineColor', {0: shade, 1: shade, 2: shade}).outputs[0], 'MULTIPLY')
    p = M.principled(t, color=base, rough=.90, spec=.18, sheen=.65, sheen_rough=.35, sheen_tint=(1, .96, .96), normal=b, sss=.06, sss_r=(1, .35, .3), sss_s=.01)
    M.out(t, p); return m


def tortoise(name='g_tort'):
    """Tortoiseshell acetate: dark brown, amber clouds, polished."""
    m, t = M.new(name); co = M.coord(t)
    n1 = M.noise(t, co, 6.5, 4, .62, 1.6); n2 = M.noise(t, co, 24, 3, .6)
    f = M.mth(t, 'ADD', n1.outputs[0], M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', n2.outputs[0], .5), .45))
    base = M.ramp(t, f, [(.36, srgb('#1c0b05')), (.47, srgb('#3e1a0a')), (.56, srgb('#7c3d12')), (.63, srgb('#b9711f')), (.71, srgb('#5a280c'))])
    M.out(t, M.principled(t, color=base, rough=.20, spec=.55, coat=1.0, coat_rough=.04, sss=.20, sss_r=(1, .45, .2), sss_s=.01)); return m


def thin_lens_mat(name='g_lens_thin'):
    """Plain thin glass for the three-quarter shots, where a magnifier would hide her near eye: no bending, a faint glance."""
    m, t = M.new(name)
    tr = M.nd(t, 'ShaderNodeBsdfTransparent', {0: (.975, .98, .97, 1)})
    gl = M.principled(t, color=(1, 1, 1), metal=1.0, rough=.16)                # soft: a light makes a small bloom, the room doesn't show
    fr = M.nd(t, 'ShaderNodeFresnel', {0: 1.25})
    M.out(t, M.nd(t, 'ShaderNodeMixShader', {0: M.mth(t, 'MULTIPLY', fr, .12), 1: tr, 2: gl})); return m


def lens_mat(name='g_lens', ior=1.6):
    """Magnifying glass: the camera sees through it bent (her eyes a little bigger), shadow rays pass straight through so her eyes
    stay lit, and it reflects at a glance, less than real glass would: her eyes matter more."""
    m, t = M.new(name)
    tr = M.nd(t, 'ShaderNodeBsdfTransparent', {0: (1, 1, 1, 1)})
    try:
        rf = M.nd(t, 'ShaderNodeBsdfRefraction', {0: (.985, .99, .985, 1), 1: 0.0, 2: ior})
    except Exception:
        rf = M.nd(t, 'ShaderNodeBsdfGlass', {0: (.985, .99, .985, 1), 1: 0.0, 2: ior})
    gl = M.principled(t, color=(1, 1, 1), metal=1.0, rough=.16)
    fr = M.nd(t, 'ShaderNodeFresnel', {0: 1.25})
    look = M.nd(t, 'ShaderNodeMixShader', {0: M.mth(t, 'MULTIPLY', fr, .14), 1: rf, 2: gl})
    mx = M.nd(t, 'ShaderNodeMixShader', {0: M.nd(t, 'ShaderNodeLightPath').outputs['Is Shadow Ray'], 1: look, 2: tr})
    M.out(t, mx); return m


def materials():
    m = {}
    m['skin'] = M.clay('g_skin', scale=1.0, sss=.20, rough=.58, sss_s=.035, prints=.14, lumps=.26)
    m['eye'] = frank.eye_mat('g_eye', iris='#8396a8', pupil=.947, iris_c=.858)
    m['knit'] = knit_mat()
    m['fz'] = M.fibre('g_fz', .95, .7)
    m['hair'] = M.fibre('g_hair', .42, .55)
    m['tort'] = tortoise()
    m['lens'] = lens_mat(); m['lens_thin'] = thin_lens_mat()
    pm_, pt_ = M.new('g_pearl'); M.out(pt_, M.principled(pt_, color=srgb('#efe8e0'), rough=.16, spec=.6, coat=1.0, coat_rough=.05, sheen=.6, sheen_rough=.3,
                                                       sheen_tint=(1, .85, .9), sss=.3, sss_r=(1, .9, .8), sss_s=.01))
    m['pearl'] = pm_
    m['rivet'] = M.metal('g_rivet', (.80, .78, .74), .22)
    m['pin'] = M.metal('g_pin', (.10, .10, .11), .32)
    m['lash'] = M.plain('g_lash', srgb('#3b2721'), .6)
    m['wet'] = M.glass('g_wet', (1, 1, 1), .02, 1.33)
    tm_, tt_ = M.new('g_tear'); M.out(tt_, M.principled(tt_, color=(.90, .96, 1.0), rough=.03, spec=.9, coat=1.0, trans=.45, ior=1.33, emit=(.75, .88, 1), emit_s=.85))
    m['tear'] = tm_
    m['teeth'] = M.plain('g_teeth', srgb('#efe8d6'), .25, coat=.5, sss=.2)
    m['tongue'] = M.clay('g_tongue', color=srgb('#b4454c'), use_col=False, scale=1.2, rough=.32, sss=.3)
    return m


# ------------------------------------------------------------------------------------------------ the head
def head(E, h=.0125, detail=1.0, fur=1.0, parent=None, m=None, mask='hood', reuse=None):
    """Head units; returns its root empty and the Head. Scale and place the root. mask: 'hood', 'bandit' or 'none' (her own face, no mask, no ties).
    reuse: hd.state from an earlier picture: only the parts whose inputs changed are rebuilt (the face with every new expression; the
    mask and glasses only when her brows, cheeks or smile change; the hair and ties with the mask; the bun never)."""
    m = m or materials(); d = 1 / detail
    ekey = (repr(sorted(E.items())), mask, repr(sorted(GH.OPTS.items())), round(h * d, 6), fur)
    if reuse is not None and reuse['ekey'] == ekey:                    # nothing changed: the same head
        return reuse['root'], reuse['hd']
    hd = GH.Head(E, mask=mask, lazy=reuse is not None)                 # (a partial rebuild works out the mask and glasses only if it rebuilds them)
    if reuse is None: root = parent or bl.empty('gran_head'); sub = {}
    else: root, sub = reuse['root'], reuse['sub']

    def keep(o): o.parent = root; return o

    def part(name, key, fn):
        old = sub.get(name)
        if old is not None and old[0] == key: return
        if old is not None:
            for nm_ in old[1]:
                ob_ = bpy.data.objects.get(nm_)
                if ob_ is not None: bpy.data.objects.remove(ob_, do_unlink=True)
        before = set(bpy.data.objects.keys()); fn(); sub[name] = (key, [o.name for o in bpy.data.objects if o.name not in before])

    def face():
        fk = ('gran_face',) + ekey[:4]                                 # a face that comes back (a mouth shape) isn't sculpted again
        if fk not in bl._SCULPTED: hd.finish()                         # (its paint reads the mask's edge)
        keep(bl.sculpt_cached(fk, 'g_head', hd.f, (-.95, -1.12, -1.14), (.95, .86, 1.02), h * d, m['skin'], disp=frank.clay_disp(amp=.8), paint=hd.paint))
        for k, c in GH.EYE.items():
            th = np.linspace(.001, np.pi - .001, 48); o = bl.lathe('g_eye', [(GH.EYE_R * np.sin(a), GH.EYE_R * np.cos(a)) for a in th[::-1]], m['eye'], seg=64)
            o.location = [float(x) for x in c]; g = E['gaze']; o.rotation_euler = (-g[1], 0, g[0] + (.012 if k == 'r' else -.012)); keep(o)   # (hardly converging: no crossed look)
        lids(hd, E, m, keep)
        if mask in ('hood', 'none'): brows(hd, E, fur, keep)                    # under the bandit mask they don't show: the mask's edge does their work
        mouth(hd, E, m, keep)
    part('face', ekey, face)
    mkey = (mask, repr(sorted(GH.OPTS.items())), d, fur) + tuple(round(float(E.get(k_, 0)), 3) for k_ in ('brow_r', 'brow_l', 'tilt_r', 'tilt_l', 'cheek', 'smile', 'puff'))
    if mask == 'hood': mkey = ekey                                     # (the balaclava follows the whole face)
    part('mask', mkey, lambda: None if mask == 'none' else knit_mask(hd.finish(), E, m, keep, d, fur))
    part('glasses', mkey, lambda: glasses(hd.finish(), m, keep))

    def hair_():
        hd.finish()
        if mask != 'hood':
            hair(hd, m, keep, fur)
            if mask == 'bandit':                                      # (mask='none': no ties, no brow line)
                ties(hd, m, keep, fur)
                if GH.OPTS.get('brows') in ('line', 'both'): brow_line(hd, fur, keep)
            for p in hd.pearls():                                     # small pearl earrings
                keep(bl.sculpt('g_pearl', S.sphere(tuple(p), .046), p - .07, p + .07, .004, m['pearl']))
    part('hair', mkey, hair_)
    part('bun', (mask, fur), lambda: bun(hd.finish(), m, keep, fur))
    hd.state = dict(ekey=ekey, root=root, sub=sub, hd=hd)
    return root, hd


def lids(hd, E, m, keep):
    """Shut eyes get one dark curved line (a happy crescent); open ones a fine line of lashes on the upper lid."""
    if E.get('squeeze'):
        for k, c in GH.EYE.items():
            R_ = GH.EYE_R + .060
            pts = [(c[0] + x, c[1] - math.sqrt(max(R_ ** 2 - x ** 2, 1e-4)), c[2] - .010 + .052 * (1 - (x / .155) ** 2)) for x in np.linspace(-.150, .150, 15)]
            keep(bl.tube_mesh('g_lashline', pts, np.interp(np.linspace(0, 1, 15), [0, .3, .7, 1], [.004, .012, .012, .004]), m['lash'], seg=10))
        return
    for k, c in GH.EYE.items():
        s = -1 if k == 'r' else 1
        n, lo = hd.lid_planes[k]
        for which, nn, r_, rad, mat in (('up', n, GH.EYE_R + .021, .0062, m['lash']), ('wet', lo, GH.EYE_R + .010, .0045, m['wet'])):
            if which == 'wet' and not E.get('glint'):
                continue
            e1 = np.array([1.0, 0, 0]) - nn * nn[0]; e1 /= np.linalg.norm(e1)
            e2 = np.cross(nn, e1); e2 = e2 if e2[1] < 0 else -e2
            ph = np.radians(np.linspace(14, 166, 26))
            pts = c[None] + r_ * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
            tap = np.sin(np.linspace(0, np.pi, 26)) ** .6
            if which == 'up':                                          # heavier at the outer corner
                tap = tap * (1 + .5 * np.clip((pts[:, 0] - c[0]) * s / .12, 0, 1))
            keep(bl.tube_mesh('g_' + which, pts, rad * (.25 + .75 * tap), mat, seg=8))
            if which == 'up':                                          # and a few lashes, longer at the outer corner
                for j, u in enumerate(np.linspace(.42, .92, 6)):
                    i = int((1 - u) * 25) if s > 0 else int(u * 25); q0 = pts[i]; o_ = q0 - c; o_ /= np.linalg.norm(o_)   # (the outer corner is ph near 0 on her left eye)
                    ln = .040 + .030 * (j / 5)
                    lash = [q0, q0 + o_ * ln * .55 + v3(s * .010, -.012, .010), q0 + o_ * ln + v3(s * .025, -.010, .028)]
                    lp = S.catmull(lash, 4); keep(bl.tube_mesh('g_lash', lp, np.interp(np.linspace(0, 1, len(lp)), [0, .5, 1], [.0060, .0040, .0012]), mat, seg=6))
        if E.get('glint'):                                             # a tear welling on each lower lid, not falling: she won't let it
            q = c + (GH.EYE_R + .018) * (np.cos(np.radians(80 + 14 * s)) * e1 + np.sin(np.radians(80 + 14 * s)) * e2) + v3(0, -.004, .006)
            keep(bl.sculpt('g_tear', S.ellip(tuple(q), (.052 if k == 'l' else .040, .026, .026)), q - .09, q + .09, .004, m['tear']))


def brows(hd, E, fur, keep):
    fb = M.fibre('g_brow', .7, .45)
    for k in 'rl':
        sd = 3 if k == 'r' else 8
        path = hd.brow_path(k)
        nn = S.grad(hd.f, path.astype(np.float32), .01)
        path = GH.snap(hd.f, path) + nn * .016
        b, lock = W.along(path, GH.Head.BROW_R, int(800 * fur), locks=10, seed=sd + 20, span=(.30, .55), start=(0, .72), tight=.5, wave=.16, freq=4, twist=.8, k=12)
        keep(bl.strands('g_brow', b, .0070 * np.linspace(1, .25, 12), fb, W.shade(len(b), srgb('#3d3631'), srgb('#7a7069'), sd, lock)))      # pencilled in, darker than her hair


def brow_line(hd, fur, keep):
    """A fine line of silver brows just above the mask's top edge, riding with it."""
    fb = M.fibre('g_brow', .7, .45)
    for k in 'rl':
        s = -1 if k == 'r' else 1; tq = hd.brow_top[k]; order = np.argsort(np.abs(tq[:, 0])); tq = tq[order]
        az = np.linspace(.10, .60, 14) * s; el = np.interp(np.abs(az), np.abs(tq[:, 0]), tq[:, 1]) + .055
        path = np.array([hd.onq((a, e), hd.f, .0) for a, e in zip(az, el)])
        nn = S.grad(hd.f, path.astype(np.float32), .01); path = path + nn * .012
        b, lock = W.along(path, tuple(r_ * .8 for r_ in GH.Head.BROW_R), int(700 * fur), locks=10, seed=(3 if k == 'r' else 8) + 20, span=(.30, .55), start=(0, .72), tight=.5,
                          wave=.16, freq=4, twist=.8, k=12)
        keep(bl.strands('g_brow', b, .0060 * np.linspace(1, .25, 12), fb, W.shade(len(b), srgb('#6f7379'), srgb('#c4c7cb'), 3 if k == 'r' else 8, lock)))


def wool_switch(m):
    """Frame 0 shows the mask in two wools from one build: a value node after the colour of the knit and of its fuzz and ties.
    Returns set(kind): 'rasp' (as knitted) or 'black'."""
    nodes = []
    for mat in (m['knit'], m['fz']):
        nt = mat.node_tree; at = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeAttribute' and n.attribute_name == 'Col'), None)
        if at is None: continue
        hsv = nt.nodes.new('ShaderNodeHueSaturation'); hsv.inputs['Saturation'].default_value = .0; hsv.inputs['Value'].default_value = .07
        hsv.inputs['Fac'].default_value = 0.0
        for l in list(getattr(at.outputs['Color'], 'links', [])):
            to = l.to_socket; nt.links.remove(l); nt.links.new(hsv.outputs['Color'], to)
        nt.links.new(at.outputs['Color'], hsv.inputs['Color']); nodes.append(hsv)

    def set_(kind):
        for h in nodes: h.inputs['Fac'].default_value = 1.0 if kind == 'black' else 0.0
    return set_


def mouth(hd, E, m, keep):
    w, mz, lowz, sk, my, upz = hd.mouth
    oc = E['open']
    if oc > .12 and E.get('tongue', 0) or oc > .3:
        keep(bl.sculpt('g_tongue', S.ellip((sk, my + .16, lowz + .06), (w * .50, .12, .045 + .02 * oc)), (-.6, -1, -1.3), (.6, 0, 0), .016, m['tongue']))
    if oc > .03 and (E.get('teeth', 0) or oc > .3):                  # two front teeth that touch, centred, half behind her top lip
        if oc > .6:                                                   # a big laugh: her neat short top row (dentures), six small even teeth side by side,
            top = None                                                # tucked up under her top lip; rounded corners make the seams
            for gx in (-.090, -.054, -.018, .018, .054, .090):
                t_ = S.box((sk + gx, my + .060 + .012 * abs(gx) / .09, upz - .006), (.0172, .040, .028), .010)
                top = t_ if top is None else S.union(top, t_, k=.002)
        else:
            hw = .058; rec = .008
            top = S.inter(S.box((sk, my + .10 + rec, upz - .030 + .7 * rec), (hw, .085, .040 - .5 * rec), .020), S.ellip((sk, my + .19 + rec, upz - .02), (hw * 1.12, .20, .30)))
            top = S.sub(top, S.box((sk, my + .045 + rec, upz - .065), (.0011, .09, .03)), k=.002)     # where they meet: a hairline, no gap
        keep(bl.sculpt('g_teeth', top, (-.4, -1.05, -.75), (.4, -.55, -.1), .0045, m['teeth']))       # fine enough for the seams


def knit_mask(hd, E, m, keep, d=1.0, fur=1.0):
    """The balaclava: knitted, fuzzy, a bit wonky."""
    hood = hd.kind == 'hood'
    lo, hi = ((-1.0, -1.12, -1.21), (1.0, 1.0, 1.10)) if hood else ((-1.0, -1.12, -.30), (1.0, .35, 1.0))
    ob, V, Q, N, cols = bl.sculpt('g_mask', hd.mask, lo, hi, .0088 * d, m['knit'], disp=hd.knit_disp, paint=hd.mask_paint, uv=lambda P, N: hd.knit_uv(P), keep=True)
    keep(ob)
    out = np.clip((N * S.grad(hd.under if hood else hd.band_form, V.astype(np.float32), .01)).sum(1) * 2, 0, 1)
    if hood:
        keep(bl.fuzz('g_maskfz', V, Q, int(20000 * fur), .030, .0010, m['fz'], cols, seed=17, lift=.45, curl=1.1, k=6, weight=out + .001, col_jitter=.08))
    else:                                                             # fibres fixed on her stitches: they move with the mask, not swarm
        Pf, Nf, Cf = hd.mask_fuzz_roots(int(7000 * fur))
        keep(bl.fuzz_at('g_maskfz', Pf, Nf, .030, .0010, m['fz'], Cf, seed=17, lift=.45, curl=1.1, k=6, col_jitter=.08))
    if not hood:
        return
    # the end of the yarn she never wove in, hanging at the back of her neck
    start = GH.snap(hd.mask_solid, [(.20, .50, -.52)], off=.012)[0]
    path = np.array([start, start + v3(.03, .06, -.07), start + v3(.06, .085, -.18), start + v3(.05, .085, -.30), start + v3(.09, .070, -.40), start + v3(.12, .08, -.46)], float)
    p, lock = W.along(S.catmull(path, 6), (.017, .018, .018, .017, .016, .010), 110, locks=2, seed=33, span=(.92, 1.0), start=(0, .04), tight=.12, wave=.0,
                      twist=16.0, k=30)
    keep(bl.strands('g_yarnend', p, .0048 * np.concatenate([np.ones(25), np.linspace(1, .5, 5)]), m['fz'], W.shade(len(p), srgb('#a8204f'), srgb('#d4497c'), 34, lock, .3)))


def glasses(hd, m, keep):
    for r in hd.rims:
        keep(bl.tube_mesh('g_rim', r, hd.RR, m['tort'], seg=14, closed=True, squash=.80))
    keep(bl.tube_mesh('g_bridge', hd.bridge, .021, m['tort'], seg=12))
    for k, c in hd.lens_frames.items():                               # two sets: the magnifiers, and thin glass for three-quarter shots
        c, Rk = c
        a = keep(lens(c, Rk, hd.RL - .006, m['lens'])); a.name = 'g_lensM'
        b = keep(lens(c, Rk, hd.RL - .006, m['lens_thin'], power=.02)); b.name = 'g_lensT'; b.hide_render = True
    for j, tp in enumerate(hd.temples):
        keep(bl.tube_mesh('g_temple', tp, np.concatenate([[.030, .027], np.full(len(tp) - 2, .022)]), m['tort'], seg=12, squash=.62))
        s = -1 if j == 0 else 1
        c, Rk = hd.lens_frames['r' if j == 0 else 'l']
        for a in (np.radians(18), np.radians(30)):                     # the two little silver rivets at the corners
            p = c + Rk @ v3(s * (hd.RL + .004) * np.cos(a), -hd.RR * .85, (hd.RL + .004) * np.sin(a))
            o = bl.lathe('g_rivet', [(.010 * np.sin(t_), .006 * np.cos(t_)) for t_ in np.linspace(.001, np.pi / 2, 6)[::-1]] + [(0, 0)], m['rivet'], seg=12)
            o.location = [float(x) for x in p]; o.rotation_euler = (math.radians(90), 0, 0); keep(o)


def lens(c, Rk, rad, mat, power=1.0, ior=1.6, edge=.008, n=9, seg=56):
    """A magnifier: flat at the back, domed at the front (her eyes come out about 1.13 times bigger: warm, not bug-eyed)."""
    R1 = (ior - 1) / power; e0 = math.sqrt(max(R1 * R1 - rad * rad, 1e-6))
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False); rr = [rad * max(i / n, .02) for i in range(n + 1)]; V = []
    for r in rr:
        V.append(np.stack([r * np.cos(th), np.full(seg, -edge / 2 - (math.sqrt(R1 * R1 - r * r) - e0)), r * np.sin(th)], 1))
    for r in rr:
        V.append(np.stack([r * np.cos(th), np.full(seg, edge / 2), r * np.sin(th)], 1))
    V = np.concatenate(V) @ np.asarray(Rk, float).T + np.asarray(c, float)
    q = []; nb = (n + 1) * seg
    for i in range(n):
        a = i * seg + np.arange(seg); b = i * seg + (np.arange(seg) + 1) % seg
        q.append(np.stack([a, a + seg, b + seg, b], 1))                   # the front faces forward
        q.append(np.stack([nb + a, nb + b, nb + b + seg, nb + a + seg], 1))  # the back faces her eye
    a = n * seg + np.arange(seg); b = n * seg + (np.arange(seg) + 1) % seg
    q.append(np.stack([a, nb + a, nb + b, b], 1))                         # the edge faces out
    return bl.make_mesh('g_lens', V, np.concatenate(q), mat)


def hair(hd, m, keep, fur=1.0):
    """Her silver hair, combed back neatly from her hairline into the bun."""
    P = hd.hair_cap(int(11000 * fur), 16, seed=11)
    lock = np.random.default_rng(12).integers(0, 48, len(P))
    keep(bl.strands('g_hair', P, .0060 * np.concatenate([np.linspace(.45, 1, 3), np.ones(13)]), m['hair'], W.shade(len(P), HAIR_D, HAIR_L, 13, lock, .62)))


def ties(hd, m, keep, fur=1.0):
    """The mask's knitted ties round the back of her head, the knot, and the two ends she never wove in."""
    col = (srgb('#a8204f'), srgb('#d4497c')) if GH.OPTS.get('wool', 'rasp') != 'black' else (srgb('#141316'), srgb('#36333a'))
    for j, path in enumerate(hd.ties):
        p, lock = W.along(S.catmull(path, 3), (GH.CORD_R, GH.CORD_R * 1.05, GH.CORD_R), int(300 * fur), locks=3, seed=40 + j, span=(.95, 1.0), start=(0, .03),
                          tight=.12, wave=.0, twist=26.0, k=60)
        keep(bl.strands('g_tie', p, .0050, m['fz'], W.shade(len(p), *col, 41 + j, lock, .3)))
    # the knot: two loops of the same cord, pulled tight
    kc = hd.knot; out = kc - GH.v3(0, .06, .12); out /= np.linalg.norm(out)
    e1 = np.cross(out, (0, 0, 1)); e1 /= np.linalg.norm(e1); e2 = np.cross(out, e1)
    for j, (a, b) in enumerate(((e1, e2), (e1 * .7 + out * .7, e2))):
        a = a / np.linalg.norm(a); ang = np.linspace(0, 2 * np.pi * 1.15, 30)
        loop = kc + out * .034 + .056 * (np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b)
        p, lock = W.along(loop, (.024, .027, .024), int(220 * fur), locks=3, seed=50 + j, span=(.95, 1.0), start=(0, .03), tight=.12, wave=.0, twist=18.0, k=30)
        keep(bl.strands('g_knot', p, .0050, m['fz'], W.shade(len(p), *col, 51 + j, lock, .3)))
    # the two loose ends, hanging, fraying at the tips
    for j, path in enumerate(hd.tie_ends):
        p, lock = W.along(S.catmull(path, 6), (.024, .024, .022, .020, .014), int(220 * fur), locks=3, seed=60 + j, span=(.82, 1.0), start=(0, .05),
                          tight=.15, wave=.03, twist=16.0, k=30)
        keep(bl.strands('g_end', p, .0048 * np.concatenate([np.ones(24), np.linspace(1, .4, 6)]), m['fz'], W.shade(len(p), *col, 61 + j, lock, .3)))


def bun(hd, m, keep, fur=1.0):
    """A neat silver bun: her hair wound round and round into a dome, pinned, out through the hole in the knit."""
    top, d = hd.bun()
    R = S.frame(d).astype(float)

    def L(p):
        return np.asarray(p, float) @ R.T + top
    rng = np.random.default_rng(101)
    # the dome: hair wrapped round it in long arcs, each a little higher at the end than the start, layered
    n = int(15000 * fur); k = 28
    rx, rz, zc = .300, .312, .165                                      # a round ball, tucked into her hair: no hat brim
    ph0 = rng.uniform(-.95, 1.30, n); dph = rng.uniform(.05, .22, n) * np.sign(rng.normal(size=n) + .6)
    th0 = rng.uniform(0, 2 * np.pi, n); dth = rng.uniform(1.6, 3.6, n)
    lay = rng.uniform(0, .024, n) ** 1.3
    u_ = np.linspace(0, 1, k)[None]
    ph = np.clip(ph0[:, None] + dph[:, None] * u_, -1.0, 1.42); th = th0[:, None] + dth[:, None] * u_
    wob = .006 * np.sin(th * 3 + ph0[:, None] * 5)
    rr = rx * np.cos(ph) + lay[:, None] + wob; zz = zc + rz * np.sin(ph) + lay[:, None] * .6
    p = L(np.stack([rr * np.cos(th), rr * np.sin(th), zz], -1).reshape(-1, 3)).reshape(n, k, 3)
    lock = rng.integers(0, 40, n)
    c = W.shade(n, HAIR_D, HAIR_L, 102, lock, .35)
    keep(bl.strands('g_bun', p, .0062 * np.concatenate([np.linspace(.5, 1, 4), np.ones(k - 8), np.linspace(1, .35, 4)]), m['hair'], c))
    # one twist of rope round its waist, so it reads as wound, not moulded
    t = np.linspace(0, 1, 60); a = t * 2 * np.pi * 1.08 + .4
    path = L(np.stack([(.290 + .014 * np.sin(t * 9)) * np.cos(a), (.290 + .014 * np.sin(t * 9)) * np.sin(a), .060 + .065 * t], 1))
    p2, lock2 = W.along(path, (.052, .060, .060, .052), int(2600 * fur), locks=14, seed=106, span=(.30, .55), start=(0, .7), tight=.3, wave=.05, freq=5, twist=2.6, k=24)
    keep(bl.strands('g_twist', p2, .0056 * np.linspace(1, .4, 24), m['hair'], W.shade(len(p2), HAIR_D, HAIR_L, 107, lock2, .3)))
    # the hair gathered up from her scalp, showing in the ring of the hole (with the bandit mask her combed hair does this)
    if True:                                                          # (both masks: her hair drawn up from her scalp into it)
        n = int(1400 * fur)
        a = rng.uniform(0, 2 * np.pi, n); sw = .25 + rng.normal(size=n) * .05
        r0 = (.262 if hd.kind == 'hood' else .30) + rng.normal(size=n) * .012
        roots = GH.snap(hd.f, L(np.stack([r0 * np.cos(a), r0 * np.sin(a), np.full(n, -.03)], 1)))
        mid = L(np.stack([.245 * np.cos(a + sw * .5), .245 * np.sin(a + sw * .5), np.full(n, .045)], 1))
        end = L(np.stack([.215 * np.cos(a + sw), .215 * np.sin(a + sw), np.full(n, .095)], 1))
        uu = np.linspace(0, 1, 9)[None, :, None]
        gp = (1 - uu) ** 2 * roots[:, None] + 2 * (1 - uu) * uu * mid[:, None] + uu ** 2 * end[:, None]
        keep(bl.strands('g_gather', gp, .0052 * np.linspace(1, .5, 9), m['hair'], W.shade(n, HAIR_D, HAIR_L, 104, None, .9)))
    # a few that won't stay put
    n2 = int(16 * max(fur, .5)); a = rng.uniform(0, 2 * np.pi, n2); pp = rng.uniform(-.2, 1.1, n2)
    base = L(np.stack([(rx + .012) * np.cos(pp) * np.cos(a), (rx + .012) * np.cos(pp) * np.sin(a), zc + rz * np.sin(pp)], 1))
    up_ = base - L((0, 0, zc - .06)); up_ /= np.linalg.norm(up_, axis=1, keepdims=True)
    side = rng.normal(size=(n2, 3)) * .6; ln = rng.uniform(.035, .075, n2)[:, None, None]; u_ = np.linspace(0, 1, 8)[None, :, None]
    fly = base[:, None] + (up_[:, None] * (.6 - .3 * u_) + side[:, None] * u_) * ln * u_ * 1.4
    keep(bl.strands('g_fly', fly, .0034 * np.linspace(1, .3, 8), m['hair'], W.shade(n2, HAIR_D, HAIR_T, 105)))
    # a few longer wisps escaping, curling loose
    if hd.kind != 'hood':
        n3 = int(14 * max(fur, .5)); a3 = rng.uniform(0, 2 * np.pi, n3); p3 = rng.uniform(-.3, .5, n3)
        b3 = L(np.stack([(rx + .005) * np.cos(p3) * np.cos(a3), (rx + .005) * np.cos(p3) * np.sin(a3), zc + rz * np.sin(p3)], 1))
        u3 = np.linspace(0, 1, 14)[None, :, None]; o3 = b3 - L((0, 0, zc)); o3 /= np.linalg.norm(o3, axis=1, keepdims=True)
        t3 = np.cross(o3, d); t3 /= np.maximum(np.linalg.norm(t3, axis=1, keepdims=True), 1e-6); ln3 = rng.uniform(.14, .26, n3)[:, None, None]
        curl = (np.cos(u3 * 5.5)[..., 0][..., None] * o3[:, None] + np.sin(u3 * 5.5)[..., 0][..., None] * t3[:, None]) * .035
        wisp = b3[:, None] + o3[:, None] * ln3 * u3 * .55 + t3[:, None] * ln3 * u3 * .6 - d[None, None] * ln3 * u3 ** 2 * .5 + curl * u3
        keep(bl.strands('g_wisp', wisp, .0040 * np.linspace(1, .35, 14), m['hair'], W.shade(n3, HAIR_D, HAIR_T, 106)))
    # two bobby pins
    for j, (ang, hh, tw) in enumerate(((.9, .25, .35), (3.6, .30, -.25))):
        o = L((.305 * np.cos(ang), .305 * np.sin(ang), hh)); i_ = L((.12 * np.cos(ang + tw), .12 * np.sin(ang + tw), hh + .06))
        dv = i_ - o; dv /= np.linalg.norm(dv); sd = np.cross(dv, d); sd /= np.linalg.norm(sd)
        pin = [o + dv * .13 + sd * .012, o + sd * .012 - dv * .004, o - dv * .014, o - sd * .012 - dv * .004, o - sd * .012 + dv * .13]
        keep(bl.tube_mesh('g_pin', S.catmull(pin, 5), .0065, m['pin'], seg=8))
