# Materials, built from nodes. Textures work in object space (no unwrapping), so a sculpt can be changed freely.
import bpy, os, hashlib, urllib.request
import numpy as np
from .sdf import srgb


def nd(t, typ, inp=None, **attrs):
    n = t.nodes.new(typ)
    for k, v in attrs.items():
        setattr(n, k, v)
    for k, v in (inp or {}).items():
        s = n.inputs[k]
        if isinstance(v, bpy.types.NodeSocket):
            t.links.new(v, s)
        elif isinstance(v, bpy.types.Node):
            t.links.new(v.outputs[0], s)
        else:
            if isinstance(v, (tuple, list)) and len(v) == 3 and s.type == 'RGBA':
                v = (*v, 1)
            s.default_value = v
    return n


def new(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; m.node_tree.nodes.clear()
    return m, m.node_tree


def out(t, shader, disp=None):
    o = t.nodes.new('ShaderNodeOutputMaterial'); t.links.new(shader.outputs[0], o.inputs['Surface'])
    if disp is not None:
        t.links.new(disp.outputs[0], o.inputs['Displacement'])
    return o


def mth(t, op, a, b=0.0, c=0.0, clamp=False):
    return nd(t, 'ShaderNodeMath', {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp)


def mixc(t, fac, a, b, mode='MIX'):
    n = t.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = mode
    for k, v in ((0, fac), (6, a), (7, b)):
        s = n.inputs[k]
        if isinstance(v, bpy.types.NodeSocket): t.links.new(v, s)
        elif isinstance(v, bpy.types.Node): t.links.new(v.outputs[2] if v.bl_idname == 'ShaderNodeMix' else v.outputs[0], s)
        else: s.default_value = (*v, 1) if isinstance(v, (tuple, list)) and len(v) == 3 else v
    return n.outputs[2]


def ramp(t, fac, stops, interp='LINEAR'):
    n = nd(t, 'ShaderNodeValToRGB', {0: fac}); cr = n.color_ramp; cr.interpolation = interp
    while len(cr.elements) < len(stops):
        cr.elements.new(0.5)
    for e, (p, c) in zip(cr.elements, stops):
        e.position = p; e.color = (*c, 1) if np.ndim(c) and len(c) == 3 else ((c, c, c, 1) if np.ndim(c) == 0 else c)
    return n.outputs[0]


def maprange(t, v, a, b, c=0.0, d=1.0, smooth=False):
    return nd(t, 'ShaderNodeMapRange', {0: v, 1: a, 2: b, 3: c, 4: d}, interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR')


def coord(t, kind='Object'):
    return nd(t, 'ShaderNodeTexCoord').outputs[kind]


def attr(t, name, which='Color'):
    return nd(t, 'ShaderNodeAttribute', attribute_name=name).outputs[which]


def noise(t, vec, scale, detail=3.0, rough=0.55, dist=0.0, dim='3D'):
    return nd(t, 'ShaderNodeTexNoise', {'Vector': vec, 'Scale': scale, 'Detail': detail, 'Roughness': rough, 'Distortion': dist}, noise_dimensions=dim)


def bump(t, height, strength=0.3, distance=0.02, normal=None):
    d = {'Height': height, 'Strength': strength, 'Distance': distance}
    if normal is not None: d['Normal'] = normal
    return nd(t, 'ShaderNodeBump', d)


def principled(t, **k):
    names = dict(color='Base Color', rough='Roughness', metal='Metallic', ior='IOR', alpha='Alpha', normal='Normal', sss='Subsurface Weight',
                 sss_r='Subsurface Radius', sss_s='Subsurface Scale', spec='Specular IOR Level', coat='Coat Weight', coat_rough='Coat Roughness',
                 coat_normal='Coat Normal', sheen='Sheen Weight', sheen_rough='Sheen Roughness', sheen_tint='Sheen Tint', trans='Transmission Weight', emit='Emission Color',
                 emit_s='Emission Strength', aniso='Anisotropic', drough='Diffuse Roughness', tint='Specular Tint')
    n = t.nodes.new('ShaderNodeBsdfPrincipled')
    for a, v in k.items():
        s = n.inputs[names[a]]
        if isinstance(v, bpy.types.NodeSocket): t.links.new(v, s)
        elif isinstance(v, bpy.types.Node): t.links.new(v.outputs[2] if v.bl_idname == 'ShaderNodeMix' else v.outputs[0], s)
        else: s.default_value = (*v, 1) if isinstance(v, (tuple, list)) and len(v) == 3 and s.type == 'RGBA' else v
    return n


# ------------------------------------------------------------------------------------------------ handmade
def clay(name, color=None, scale=1.0, rough=0.55, sss=0.22, prints=0.35, grain=0.25, lumps=0.2, use_col=True, sss_s=0.05):
    """Modelling clay: painted colour, fingerprints in patches, fine grain, a little light passing through."""
    m, t = new(name)
    co = coord(t); base = attr(t, 'Col') if use_col else None
    if base is None:
        base = nd(t, 'ShaderNodeRGB'); base.outputs[0].default_value = (*color, 1); base = base.outputs[0]
    n1 = noise(t, co, 5 * scale, 4, .6)
    base2 = mixc(t, 1.0, base, ramp(t, n1, [(.3, (.86, .84, .83)), (.7, (1.07, 1.06, 1.05))]), 'MULTIPLY')
    # fingerprints: rings round the centre of some cells
    vs = nd(t, 'ShaderNodeTexVoronoi', {'Vector': co, 'Scale': 2.6 * scale, 'Randomness': 1.0}, voronoi_dimensions='3D', feature='F1')
    warp = noise(t, co, 4 * scale, 2, .5)
    off = nd(t, 'ShaderNodeVectorMath', {0: warp.outputs['Color'], 1: (.5, .5, .5)}, operation='SUBTRACT')
    off = nd(t, 'ShaderNodeVectorMath', {0: off, 3: 0.30 / scale}, operation='SCALE')
    q = nd(t, 'ShaderNodeVectorMath', {0: co, 1: off}, operation='ADD')
    loc = nd(t, 'ShaderNodeVectorMath', {0: q, 1: vs.outputs['Position']}, operation='SUBTRACT')
    st = nd(t, 'ShaderNodeVectorMath', {0: nd(t, 'ShaderNodeVectorMath', {0: vs.outputs['Color'], 1: (.9, .9, .9)}, operation='MULTIPLY'), 1: (.55, .55, .55)}, operation='ADD')
    loc = nd(t, 'ShaderNodeVectorMath', {0: loc, 1: st}, operation='MULTIPLY')
    ln = nd(t, 'ShaderNodeVectorMath', {0: loc}, operation='LENGTH').outputs['Value']
    rings = mth(t, 'SINE', mth(t, 'MULTIPLY', ln, 250 * scale).outputs[0])
    cellr = nd(t, 'ShaderNodeSeparateColor', {0: vs.outputs['Color']}).outputs[0]
    mask = mth(t, 'MULTIPLY', mth(t, 'MULTIPLY', maprange(t, ln, .19 / scale, .07 / scale, smooth=True), maprange(t, noise(t, co, 7 * scale, 3, .6).outputs[0], .42, .62)), maprange(t, cellr, .35, .6))
    fp = mth(t, 'MULTIPLY', rings, mask)
    b1 = bump(t, fp, prints, 0.006 / scale)
    b2 = bump(t, noise(t, co, 60 * scale, 5, .7), grain, 0.004 / scale, b1)
    b3 = bump(t, noise(t, co, 9 * scale, 3, .5), lumps, 0.02 / scale, b2)
    rg = maprange(t, noise(t, co, 12 * scale, 3, .6), .3, .7, rough - .08, rough + .10)
    p = principled(t, color=base2, rough=rg, sss=sss, sss_r=(1.0, .36, .2), sss_s=sss_s / scale, spec=.26, normal=b3)
    out(t, p); return m


def cloth(name, c1, c2, uvscale=40.0, kind='herringbone', fleck=(.7, .4, .12), rough=.92, sheen=.35, bumps=.5, use_uv=True, width=6.0, flecks=.5):
    """Woven wool. Threads come from the 'uv2' attribute (length units), so they follow the garment."""
    m, t = new(name)
    if use_uv:
        uv = attr(t, 'uv2', 'Vector')
    else:
        uv = coord(t)
    co = coord(t)
    wob = noise(t, co, 6, 2, .5); wv = nd(t, 'ShaderNodeVectorMath', {0: wob.outputs['Color'], 3: .006}, operation='SCALE')
    uv = nd(t, 'ShaderNodeVectorMath', {0: uv, 1: wv}, operation='ADD')
    sp = nd(t, 'ShaderNodeSeparateXYZ', {0: uv}); u, v = sp.outputs[0], sp.outputs[1]
    if not use_uv:
        v = sp.outputs[2]
    us = mth(t, 'MULTIPLY', u, uvscale); vs = mth(t, 'MULTIPLY', v, uvscale)
    if kind == 'herringbone':
        col = mth(t, 'FLOOR', mth(t, 'DIVIDE', us, width)); sg = mth(t, 'SUBTRACT', mth(t, 'MULTIPLY', mth(t, 'PINGPONG', col, 1.0), 2.0), 1.0)
        ph = mth(t, 'ADD', mth(t, 'MULTIPLY', us, sg), vs)
        line = mth(t, 'SINE', mth(t, 'MULTIPLY', ph, 3.14159))
    elif kind == 'twill':
        line = mth(t, 'SINE', mth(t, 'MULTIPLY', mth(t, 'ADD', us, vs), 3.14159))
    else:                                           # plain weave
        a = mth(t, 'SINE', mth(t, 'MULTIPLY', us, 3.14159)); b = mth(t, 'SINE', mth(t, 'MULTIPLY', vs, 3.14159))
        line = mth(t, 'MULTIPLY', a, b)
    thread = mth(t, 'SINE', mth(t, 'MULTIPLY', mth(t, 'SUBTRACT', us, vs), 9.1))
    fac = maprange(t, line, -.5, .5)
    nz = noise(t, co, 40, 3, .7)
    fac = mth(t, 'ADD', fac, mth(t, 'MULTIPLY', mth(t, 'SUBTRACT', nz.outputs[0], .5), .9), clamp=True)
    base = mixc(t, fac.outputs[0], c1, c2)
    fl = nd(t, 'ShaderNodeTexVoronoi', {'Vector': co, 'Scale': 26.0}, feature='F1')
    fm = mth(t, 'MULTIPLY', maprange(t, fl.outputs['Distance'], .22, .12), maprange(t, nd(t, 'ShaderNodeSeparateColor', {0: fl.outputs['Color']}).outputs[0], .72, .78))
    fm = mth(t, 'MULTIPLY', fm, flecks)
    base = mixc(t, fm.outputs[0], base, fleck)
    big = noise(t, co, 2.2, 3, .6)
    base = mixc(t, 1.0, base, ramp(t, big, [(.3, (.82, .82, .84)), (.72, (1.08, 1.07, 1.05))]), 'MULTIPLY')
    h = mth(t, 'ADD', mth(t, 'MULTIPLY', line, .7), mth(t, 'MULTIPLY', thread, .35 if kind != 'plain' else .0))
    b = bump(t, h, bumps, .012, None); b = bump(t, nz, .35, .01, b)
    p = principled(t, color=base, rough=rough, spec=.15, sheen=sheen, sheen_rough=.4, sheen_tint=(1, .95, .88), normal=b)
    out(t, p); return m


def felt(name, color=None, rough=.95, scale=1.0, sheen=.5, use_col=False):
    """Pressed wool: no weave, soft mottling, tiny matted fibres."""
    m, t = new(name); co = coord(t)
    base = attr(t, 'Col') if use_col else None
    if base is None:
        b0 = nd(t, 'ShaderNodeRGB'); b0.outputs[0].default_value = (*color, 1); base = b0.outputs[0]
    n1 = noise(t, co, 18 * scale, 5, .7, .6); n2 = noise(t, co, 70 * scale, 4, .75, 1.2)
    base = mixc(t, 1.0, base, ramp(t, n1, [(.28, (.80, .80, .82)), (.72, (1.14, 1.13, 1.12))]), 'MULTIPLY')
    b = bump(t, n2, .55, .014 / scale); b = bump(t, n1, .4, .03 / scale, b)
    p = principled(t, color=base, rough=rough, spec=.1, sheen=sheen, sheen_rough=.5, sheen_tint=(1, 1, 1), normal=b)
    out(t, p); return m


def fibre(name, rough=.75, sheen=.4, color=None, trans=0.0):
    """For wool strands and fuzz: colour per strand."""
    m, t = new(name)
    c = attr(t, 'Col') if color is None else color
    p = principled(t, color=c, rough=rough, spec=.25, sheen=sheen, sheen_rough=.4)
    out(t, p); return m


def velvet(name, color, edge, scale=1.0):
    m, t = new(name); co = coord(t)
    n1 = noise(t, co, 3.0 * scale, 5, .65, .4); n2 = noise(t, co, 120 * scale, 3, .7)
    lw = nd(t, 'ShaderNodeLayerWeight', {'Blend': .42})
    base = mixc(t, mth(t, 'POWER', lw.outputs['Facing'], 1.6).outputs[0], color, edge)
    base = mixc(t, 1.0, base, ramp(t, n1, [(.3, (.72, .70, .72)), (.7, (1.15, 1.12, 1.12))]), 'MULTIPLY')
    b = bump(t, n2, .35, .006 / scale); b = bump(t, n1, .25, .05 / scale, b)
    p = principled(t, color=base, rough=.88, spec=.12, sheen=1.0, sheen_rough=.32, sheen_tint=tuple(min(1, e * 2.2 + .05) for e in edge), normal=b)
    out(t, p); return m


def wood(name, dark=(.10, .045, .018), light=(.36, .19, .085), scale=1.0, axis='X', rough=.5, coat=0.0, wear=0.0, ring=9.0):
    """Planks and turned wood: rings stretched along one axis."""
    m, t = new(name); co = coord(t)
    st = {'X': (.10, 1, 1), 'Y': (1, .10, 1), 'Z': (1, 1, .10)}[axis]
    mp = nd(t, 'ShaderNodeVectorMath', {0: co, 1: tuple(s * scale for s in st)}, operation='MULTIPLY')
    rnd = nd(t, 'ShaderNodeObjectInfo').outputs['Random']
    ro = nd(t, 'ShaderNodeCombineXYZ', {0: mth(t, 'MULTIPLY', rnd, 37.0), 1: mth(t, 'MULTIPLY', rnd, 53.0), 2: mth(t, 'MULTIPLY', rnd, 19.0)})
    mp = nd(t, 'ShaderNodeVectorMath', {0: mp, 1: ro}, operation='ADD')
    n1 = noise(t, mp, 1.6, 3, .55, .5)
    w = mth(t, 'SINE', mth(t, 'MULTIPLY', n1.outputs[0], ring * 6.28))
    fine = noise(t, nd(t, 'ShaderNodeVectorMath', {0: mp, 1: tuple(8 if s == 1 else .9 for s in st)}, operation='MULTIPLY'), 5.0, 4, .7)
    f = mth(t, 'ADD', mth(t, 'MULTIPLY', maprange(t, w, -1, 1), .6), mth(t, 'MULTIPLY', fine.outputs[0], .55))
    base = ramp(t, f.outputs[0], [(.18, dark), (.55, tuple((a + b) / 2 for a, b in zip(dark, light))), (.92, light)])
    tone = mixc(t, 1.0, base, ramp(t, noise(t, co, 1.1, 2, .5), [(.3, (.8, .78, .76)), (.7, (1.1, 1.08, 1.05))]), 'MULTIPLY')
    var = mixc(t, rnd, (.85, .83, .82), (1.12, 1.1, 1.08)); tone = mixc(t, 1.0, tone, var, 'MULTIPLY')
    b = bump(t, f.outputs[0], .25, .012)
    rg = maprange(t, fine.outputs[0], .3, .7, rough - .1, rough + .12)
    p = principled(t, color=tone, rough=rg, spec=.35, coat=coat, coat_rough=.12, normal=b)
    out(t, p); return m


def metal(name, color=(.80, .55, .25), rough=.25, smudge=.12, scale=1.0, brushed=False, dark=None):
    m, t = new(name); co = coord(t)
    v = nd(t, 'ShaderNodeVectorMath', {0: co, 1: (40, 40, .8) if brushed else (1, 1, 1)}, operation='MULTIPLY')
    n1 = noise(t, v, (3 if brushed else 6) * scale, 5, .65); n2 = noise(t, co, 30 * scale, 4, .7)
    rg = maprange(t, n1.outputs[0], .3, .7, rough - smudge * .5, rough + smudge)
    base = color
    if dark is not None:
        base = mixc(t, maprange(t, n1.outputs[0], .42, .62).outputs[0], color, dark)
    b = bump(t, n2, .08, .004 / scale)
    out(t, principled(t, color=base, metal=1.0, rough=rg, normal=b)); return m


def plain(name, color, rough=.5, spec=.5, coat=0.0, sss=0.0, sheen=0.0, bump_s=0.0, scale=1.0, coat_rough=.06):
    m, t = new(name); k = dict(color=color, rough=rough, spec=spec, coat=coat, coat_rough=coat_rough, sheen=sheen)
    if sss: k.update(sss=sss, sss_r=(1, .5, .35), sss_s=.03)
    if bump_s:
        k['normal'] = bump(t, noise(t, coord(t), 22 * scale, 4, .6), bump_s, .01 / scale)
    out(t, principled(t, **k)); return m


def glossblack(name, color=(.006, .006, .008), rough=.09, coat=1.0):
    m, t = new(name); co = coord(t)
    sm = noise(t, co, 3.5, 4, .6)
    out(t, principled(t, color=color, rough=maprange(t, sm.outputs[0], .35, .75, rough, rough + .10), spec=.5, coat=coat, coat_rough=.03)); return m


def glass(name, color=(1, 1, 1), rough=0.0, ior=1.45):
    m, t = new(name)
    out(t, principled(t, color=color, rough=rough, trans=1.0, ior=ior)); return m


def emit(name, color, strength):
    m, t = new(name)
    out(t, nd(t, 'ShaderNodeEmission', {0: (*color, 1), 1: strength})); return m


def leather(name, color=(.012, .011, .012), rough=.38, scale=1.0, worn=(.09, .07, .06)):
    m, t = new(name); co = coord(t)
    w = noise(t, co, 4 * scale, 3, .5)
    vo = nd(t, 'ShaderNodeTexVoronoi', {'Vector': nd(t, 'ShaderNodeVectorMath', {0: co, 1: nd(t, 'ShaderNodeVectorMath', {0: w.outputs['Color'], 3: .1}, operation='SCALE')}, operation='ADD'), 'Scale': 34 * scale}, feature='DISTANCE_TO_EDGE')
    pore = maprange(t, vo.outputs[0], 0, .12)
    cr = noise(t, co, 2.6 * scale, 5, .7, .8)
    base = mixc(t, maprange(t, cr.outputs[0], .56, .74).outputs[0], color, worn)
    b = bump(t, pore, .35, .006 / scale); b = bump(t, cr, .35, .03 / scale, b)
    rg = maprange(t, cr.outputs[0], .35, .7, rough - .06, rough + .16)
    out(t, principled(t, color=base, rough=rg, spec=.5, normal=b, coat=.15, coat_rough=.25)); return m


def paper(name, color=(.86, .83, .76), img=None, rough=.85, uv_attr='uv2', trans=.25):
    m, t = new(name); co = coord(t)
    base = color
    if img is not None:
        ti = nd(t, 'ShaderNodeTexImage', {0: attr(t, uv_attr, 'Vector')}); ti.image = img; ti.extension = 'REPEAT'
        base = mixc(t, 1.0, color, ti.outputs[0], 'MULTIPLY')
    n1 = noise(t, co, 24, 5, .7); base = mixc(t, 1.0, base, ramp(t, noise(t, co, 2.2, 3, .6), [(.3, (.90, .88, .84)), (.7, (1.03, 1.02, 1.0))]), 'MULTIPLY')
    b = bump(t, n1, .18, .006)
    p = principled(t, color=base, rough=rough, spec=.2, normal=b)
    tl = nd(t, 'ShaderNodeBsdfTranslucent', {0: base})
    mx = nd(t, 'ShaderNodeMixShader', {0: trans, 1: p, 2: tl})
    out(t, mx); return m


def screen(name, img, strength=4.0, tintback=(.004, .005, .007), rough=.06, uv='uv2'):
    """A lit display behind glass: the picture glows, the glass still reflects the room."""
    m, t = new(name)
    ti = nd(t, 'ShaderNodeTexImage', {0: attr(t, uv, 'Vector')}); ti.image = img; ti.extension = 'CLIP'; ti.interpolation = 'Cubic'
    p = principled(t, color=tintback, rough=rough, spec=.30, coat=.30, coat_rough=.02, emit=ti.outputs[0], emit_s=strength)
    out(t, p); return m


def image_np(name, a):
    """numpy H x W x 3 (0..1, already linear unless srgb) -> a Blender image."""
    h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, float_buffer=True, is_data=True)
    x = np.ones((h, w, 4), np.float32); x[..., :3] = a[::-1]
    im.pixels.foreach_set(x.ravel()); im.update(); im.pack()
    return im


# ------------------------------------------------------------------------------------------------ CC0 surfaces (Poly Haven)
def ph_file(url):
    d = os.path.expanduser('~/cc0'); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, url.split('/')[-1])
    if not os.path.exists(f):
        rq = urllib.request.Request(url, headers={'User-Agent': 'blender-batch/1.0'})
        with urllib.request.urlopen(rq, timeout=120) as r, open(f + '.part', 'wb') as o:
            o.write(r.read())
        os.replace(f + '.part', f)
    return f


def ph_tex(asset, res='2k', maps=('diff', 'rough', 'nor_gl')):
    base = f'https://dl.polyhaven.org/file/ph-assets/Textures/jpg/{res}/{asset}/'
    return {m: ph_file(f'{base}{asset}_{m}_{res}.jpg') for m in maps}


def ph_mat(name, asset, res='2k', scale=1.0, tint=None, rough_mul=1.0, nrm=1.0, proj='box', rotz=0.0, uv=None, coat=0.0, dark=1.0, maps=('diff', 'rough', 'nor_gl')):
    files = ph_tex(asset, res, maps); m, t = new(name)
    co = attr(t, uv, 'Vector') if uv else coord(t)
    mp = nd(t, 'ShaderNodeMapping', {'Vector': co, 'Scale': (scale,) * 3, 'Rotation': (0, 0, rotz)})

    def tex(key, data):
        im = bpy.data.images.load(files[key], check_existing=True)
        if data: im.colorspace_settings.name = 'Non-Color'
        n = nd(t, 'ShaderNodeTexImage', {0: mp}); n.image = im
        if not uv:
            n.projection = 'BOX'; n.projection_blend = .25
        return n.outputs[0]
    c = tex('diff', False)
    if tint is not None: c = mixc(t, 1.0, c, tint, 'MULTIPLY')
    if dark != 1.0: c = mixc(t, 1.0, c, (dark,) * 3, 'MULTIPLY')
    k = dict(color=c, spec=.4, coat=coat)
    if 'rough' in files: k['rough'] = mth(t, 'MULTIPLY', tex('rough', True), rough_mul, clamp=True)
    if 'nor_gl' in files:
        if uv:
            k['normal'] = nd(t, 'ShaderNodeNormalMap', {'Strength': nrm, 'Color': tex('nor_gl', True)})
        else:
            k['normal'] = bump(t, nd(t, 'ShaderNodeRGBToBW', {0: c}), .35 * nrm, .02)
    out(t, principled(t, **k)); return m


def emit_vinyl(name, color, strength):
    """Moulded white that never goes grey: it gives back a little light of its own."""
    m, t = new(name); out(t, principled(t, color=color, rough=.3, spec=.4, coat=.4, coat_rough=.16, emit=color, emit_s=strength)); return m
