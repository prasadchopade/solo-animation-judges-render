# THE FRIDAY ROBBER, the props and sets as clean stills in the theatre's light. what = a comma list of:
#   mugs, mugs_thin (the steam thinned), banana, evidence, handbag, bank (the whole flat, portrait, and the gloves 'up' at the
#   window, square), teller_giggle, teller_ring, teller_hover, steps, door, signs (six squares, one per card)
# Each picture is out/<name>_<shot>.png (and .npz if npz=1). sq = the squares' size; fw x fh = the portraits'.
import sys, os, json, time, traceback; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M
from d1 import theatre as T, props as P, flats as F
A = bl.args(what='mugs', sq=1080, fw=1080, fh=1920, spp=64, name='p', npz=0, fuzz=4000, steam=1.0, thin=.30, foot=26.0, key=1.0, dof=3.0)
R = math.radians
GRADE = dict(vignette=.26, lift=(.010, .011, .015), threshold=1.35, glow=.085, slope=1.06, power=1.10, sat=1.10, grain=.0085)
LOG = {}


def calm_boards():
    """The stage boards for these stills: a fine grain running along each board, each board its own tone, no big dark rings
    (theatre.py's own boards, under shallow focus, smeared into streaks that read as leaf shadows)."""
    m, t = M.new('p_boards_calm'); co = M.coord(t); rnd = M.nd(t, 'ShaderNodeObjectInfo').outputs['Random']
    g = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (34.0, 1.2, 34.0)}, operation='MULTIPLY'), 3.0, 5, .65)
    base = M.mixc(t, M.maprange(t, g.outputs[0], .3, .7).outputs[0], S.srgb('#734a2c'), S.srgb('#9c6b41')); base = M.mixc(t, 1.0, base, M.mixc(t, rnd, (.86, .84, .82), (1.08, 1.06, 1.04)), 'MULTIPLY')
    M.out(t, M.principled(t, color=base, rough=M.maprange(t, g.outputs[0], .3, .7, .48, .62), spec=.3, coat=.06, normal=M.bump(t, g, .15, .004))); return m


def stage(nails=True, table=False):
    bl.reset(); tm = T.build(T.materials(), foot_power=A['foot'])
    cb = calm_boards(); ap = M.plain('p_apron_plain', S.srgb('#1b1613'), .85, spec=.2, bump_s=.12, scale=3)
    for o in bpy.data.objects:                                                  # in these scenes only: calm boards, a plain dark apron
        if o.name.startswith('board') and o.type == 'MESH': o.data.materials.clear(); o.data.materials.append(cb)
        if o.name.startswith('apron') and o.type == 'MESH': o.data.materials.clear(); o.data.materials.append(ap)
    if table: T.sewing_table(tm)                                            # what the theatre stands on, seen below the stage
    for o in bpy.data.objects:
        if o.name.startswith('nail') and not nails: o['off'] = 1                # in close-ups the floor's nail heads read as specks
    return tm, P.materials(tm)


def prop_light(c=(0, 0, .2), k=1.0, d=1.0, rim=1.0, foot=1.0, strip=1.0, fill=1.0, kelvin=4300, soft=.30):
    """The theatre's light on a small thing at c: a warm spot from the front left, the footlights' glow from below, a red-orange
    rim and a cool rim from behind to cut it from the curtain, a little fill."""
    c = np.array(c, float); k = k * A['key']; bl.world((.030, .030, .045), .42)
    bl.light('SPOT', tuple(c + np.array((-2.5, -2.6, 2.4)) * d), tuple(c), 1250 * k * d * d, bl.kelvin(kelvin), soft * d, spot=34, blend=.55, name='key')
    bl.light('AREA', tuple(c + np.array((2.3, -2.7, .9)) * d), tuple(c), 16 * fill * k * d * d, bl.kelvin(5200), 1.4 * d, name='fill')
    bl.light('AREA', tuple(c + np.array((0, -2.2, -.05)) * d), tuple(c + np.array((0, 0, .15)) * d), 30 * foot * k * d * d, bl.kelvin(2700), 1.6 * d, size_y=.15 * d, name='foot_glow')
    bl.light('AREA', tuple(c + np.array((-1.7, 1.9, 1.3)) * d), tuple(c), 120 * rim * k * d * d, (1, .36, .22), .8 * d, name='rim_red')
    bl.light('AREA', tuple(c + np.array((1.6, 1.8, 1.7)) * d), tuple(c), 140 * rim * k * d * d, bl.kelvin(5400), .8 * d, name='rim_cool')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420 * k, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    if strip: s_ = bl.light('AREA', tuple(c + np.array((-1.15, -2.3, .55)) * d), tuple(c + np.array((0, 0, .25)) * d), 700 * strip * k * d * d, bl.kelvin(5000), .22 * d, size_y=1.7 * d, name='strip'); s_.visible_diffuse = False   # seen only in reflections: long highlights on glaze and metal


def set_light(c=(0, .3, 1.8), k=1.0, spread=44, kelvin=4300):
    """The master's light on a whole set: the follow spot opened wide, the footlights' glow, light from the wings, the curtain lit."""
    k = k * A['key']; bl.world((.030, .030, .045), .42)
    bl.light('SPOT', (-1.6, -9.8, 6.2), tuple(c), 6300 * k, bl.kelvin(kelvin), .25, spot=spread, blend=.35, name='follow')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420 * k, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (-3.0, -4.6, 2.6), tuple(c), 110 * k, bl.kelvin(4200), 1.4, name='side_fill')
    bl.light('AREA', (2.9, -4.2, 3.0), tuple(c), 60 * k, bl.kelvin(5200), 1.4, name='fill_r')
    bl.light('AREA', (0, -3.3, .22), (c[0], c[1], c[2] * .7), 110 * k, bl.kelvin(2700), 3.2, size_y=.22, name='foot_glow')
    bl.light('AREA', (-2.7, -.7, 3.2), tuple(c), 90 * k, (1, .42, .28), 1.0, name='wing_l')
    bl.light('AREA', (2.7, -.7, 3.0), tuple(c), 80 * k, bl.kelvin(5600), 1.0, name='wing_r')


def cam(loc, tgt, lens, fstop, focus):
    return bl.camera(tuple(float(v) for v in loc), tuple(float(v) for v in tgt), lens, fstop=fstop * A['dof'], focus=tuple(float(v) for v in focus) if np.ndim(focus) else focus)


def family(o):
    out = [o]; [out.extend(family(c)) for c in o.children]; return out


# ------------------------------------------------------------------------------------------------ the scenes: each returns [(shot, camera, w, h)]
def mugs(k):
    tm, pm = stage(False)
    a = P.mug(pm, 'mug_his', tea=True, steam_k=k, seed=1, lean=(-.02, .03), **P.HIS); a.location = (-.205, .03, 0); a.rotation_euler = (0, 0, R(160))
    b = P.mug(pm, 'mug_hers', tea=True, steam_k=k, seed=2, lean=(.02, .03), **P.HERS); b.location = (.20, -.05, 0); b.rotation_euler = (0, 0, R(20))
    prop_light((0, 0, .22), foot=.55, kelvin=5200, soft=1.1, strip=0)          # a whiter, bigger, softer key: white enamel, a soft highlight
    c = cam((0, -3.30, 1.12), (0, .0, .27), 70, 1.6, (.12, -.16, .22))
    return [('mugs' if k >= .99 else 'mugs_thin', c, A['sq'], A['sq'])]


def banana():
    tm, pm = stage(False); b = P.banana(pm); b.location = (0, 0, .055); b.rotation_euler = (0, R(8), R(-18))   # tipped so its stalk clears the floor
    prop_light((0, 0, .08), d=.8); c = cam((.10, -1.70, .44), (0, 0, .075), 66, 2.0, (0, -.03, .08))
    return [('banana', c, A['sq'], A['sq'])]


def evidence():
    tm, pm = stage(False); e = P.evidence(pm); e.rotation_euler = (0, 0, R(4))
    prop_light((-.03, 0, .40), d=1.0); c = cam((-.03, -2.70, .62), (-.03, .05, .40), 82, 2.8, (-.08, -.05, .30))
    return [('evidence', c, A['fw'], A['fh'])]


def handbag():
    tm, pm = stage(False); b = P.handbag(pm); b.rotation_euler = (0, 0, R(-8))
    prop_light((0, 0, .42)); c = cam((0, -3.45, 1.35), (0, 0, .44), 66, 1.8, (.10, -.20, .55))
    return [('handbag', c, A['sq'], A['sq'])]


def bank(pose, crop=True, full=True):
    tm, pm = stage(table=True); root, info = F.bank(pm, tm, y=.30); P.teller(pm, pose, info['sill'], info['bell_top'], fuzz=A['fuzz'], sleeves=True)
    set_light((0, .3, 2.1)); shots = []
    if pose == 'up' and full: shots.append(('bank', cam((0, -12.0, 2.8), (0, .30, 1.90), 74, 4.0, (0, .1, 2.0)), A['fw'], A['fh']))
    bl.light('AREA', (-1.2, -2.6, 3.4), (0, .2, 2.3), 60 * A['key'], bl.kelvin(4300), .9, name='window_key')
    if crop: shots.append(('teller_' + pose, cam((0, -5.2, 2.32), (0, .30, 2.24), 80, 2.6, (0, .16, 2.2)), A['sq'], A['sq']))
    return shots


def step_light(c=(0, .1, .5)):
    set_light(c, k=.70, spread=34, kelvin=3700)
    bl.light('SPOT', (-3.2, -1.0 + c[1], 1.9), (c[0], c[1] + .25, .70), 900 * A['key'], bl.kelvin(3300), .15, spot=40, blend=.5, name='step_rake')   # warm, raking from the wing: the hollows fill with shadow


def steps():
    tm, pm = stage(); F.steps(pm); step_light()
    c = cam((-1.55, -5.25, 2.30), (.05, .10, .50), 46, 3.2, (-.35, -.05, .62))
    return [('steps', c, A['sq'], A['sq'])]


def bank_steps():
    tm, pm = stage(table=True); root, info = F.bank(pm, tm, y=.30); st = F.steps(pm); st.location = (0, (.30 - 1.32 - .015) + .55, 0)   # the same steps, slid up to the bank's front
    set_light((0, .2, 1.5), kelvin=3900); bl.light('SPOT', (-3.2, -1.6, 1.9), (0, -.4, .70), 700 * A['key'], bl.kelvin(3300), .15, spot=40, blend=.5, name='step_rake')
    return [('bank_steps', cam((0, -12.0, 2.8), (0, .30, 1.90), 74, 4.0, (0, -.4, 1.0)), A['fw'], A['fh'])]


def door():
    tm, pm = stage(table=True); F.front_door(pm, tm, y=.40)
    set_light((0, .4, 1.7)); c = cam((0, -12.0, 2.8), (0, .40, 1.80), 74, 4.0, (0, .1, 1.6))
    return [('door', c, A['fw'], A['fh'])]


def signs():
    tm, pm = stage(False); roots = {}
    for k in F.SIGNS: roots[k] = F.sign(tm, k, (0, 0, 0))
    prop_light((0, 0, .86), k=.80, d=1.2, strip=0, fill=2.0); c = cam((0, -3.30, 1.00), (0, 0, .86), 60, 2.8, (0, -.02, .86)); out = []
    for k in F.SIGNS: out.append(('sign_' + k, c, A['sq'], A['sq'], [o for kk, r in roots.items() if kk != k for o in family(r)]))
    return out


SCENES = dict(mugs=lambda: mugs(A['steam']), mugs_thin=lambda: mugs(A['thin']), banana=banana, evidence=evidence, handbag=handbag, bank=lambda: bank('up'), bank_only=lambda: bank('up', False), teller_up=lambda: bank('up', True, False),
              teller_giggle=lambda: bank('giggle'), teller_ring=lambda: bank('ring'), teller_hover=lambda: bank('hover'), steps=steps, bank_steps=bank_steps, door=door, signs=signs)
for what in A['what'].split(','):
    try:
        t0 = time.time(); shots = SCENES[what](); bl.log('BUILT', what, round(time.time() - t0, 1))
        for sh in shots:
            shot, c, w, h = sh[:4]; hide = sh[4] if len(sh) > 4 else []
            hs = set(o.name for o in hide)
            for o in bpy.data.objects:
                if o.type not in ('LIGHT', 'CAMERA'): o.hide_render = bool(o.get('off', 0)) or o.name in hs
            bpy.context.scene.camera = c; t1 = time.time()
            bl.render(f"out/{A['name']}_{shot}", w, h, A['spp'], look=GRADE, save_npz=bool(A['npz']))
            LOG[shot] = dict(build=round(t1 - t0, 1), render=round(time.time() - t1, 1))
    except Exception:
        traceback.print_exc(); LOG[what] = 'FAILED: ' + traceback.format_exc()[-600:]
    json.dump(LOG, open(f"out/{A['name']}_log.json", 'w'), indent=1)
