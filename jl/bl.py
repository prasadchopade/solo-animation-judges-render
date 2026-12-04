# Blender helpers: meshes from numpy, hair and wool, lights, camera, render.
import bpy, sys, os, math, time
import numpy as np
from mathutils import Vector, Matrix
from . import sdf as S
from . import post

T0 = time.time()


def log(*a):
    print('JL', f'{time.time() - T0:7.1f}s', *a, flush=True)


def args(**defaults):
    """Arguments after '--' as key=value."""
    out = dict(defaults)
    if '--' in sys.argv:
        for a in sys.argv[sys.argv.index('--') + 1:]:
            k, v = a.split('=', 1)
            d = defaults.get(k)
            out[k] = type(d)(v) if isinstance(d, (int, float)) and not isinstance(d, bool) else v
    return out


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (0, 0, 0, 1)
    return sc


# ------------------------------------------------------------------------------------------------ meshes
def make_mesh(name, V, Q, mats=(), cols=None, uv=None, smooth=True, attrs=None, midx=None):
    """V (N,3), Q (M,3 or 4). cols: (N,3) linear colour per vertex -> attribute 'Col'. uv: (N,2) -> 'uv2' point attribute."""
    V = np.asarray(V, np.float32); Q = np.asarray(Q, np.int32)
    me = bpy.data.meshes.new(name)
    m, k = Q.shape
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    me.loops.add(m * k); me.loops.foreach_set('vertex_index', Q.ravel())
    me.polygons.add(m)
    me.polygons.foreach_set('loop_start', np.arange(0, m * k, k, dtype=np.int32))
    if midx is not None:
        me.polygons.foreach_set('material_index', np.asarray(midx, np.int32))
    if smooth:
        me.polygons.foreach_set('use_smooth', np.ones(m, bool))
    me.update(calc_edges=True); me.validate()
    if cols is not None:
        a = me.attributes.new('Col', 'FLOAT_COLOR', 'POINT')
        a.data.foreach_set('color', np.concatenate([cols, np.ones((len(V), 1))], 1).astype(np.float32).ravel())
    if uv is not None:
        a = me.attributes.new('uv2', 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', np.concatenate([uv, np.zeros((len(V), 1))], 1).astype(np.float32).ravel())
    for k2, arr in (attrs or {}).items():
        a = me.attributes.new(k2, 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(arr, np.float32))
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    for mt in (mats if isinstance(mats, (list, tuple)) else [mats]):
        me.materials.append(mt)
    return ob


def sculpt(name, f, lo, hi, h, mat, disp=None, paint=None, uv=None, project=2, attrs=None, keep=False):
    """Mesh an SDF, push the surface along its normals by disp(P, N), colour it with paint(P, N)."""
    t = time.time()
    V, Q = S.mesh(f, lo, hi, h, project=project)
    N = np.concatenate([S.grad(f, V[a:a + 200_000], h * .6) for a in range(0, len(V), 200_000)]) if len(V) else V
    P = V
    if disp is not None:
        V = V + N * np.asarray(disp(P, N), np.float32)[:, None]
    cols = paint(P, N) if paint else None
    uvs = uv(P, N) if uv else None
    at = {k: fn(P, N) for k, fn in (attrs or {}).items()}
    ob = make_mesh(name, V, Q, mat, cols=cols, uv=uvs, attrs=at)
    log(f'sculpt {name}: {len(V)} points, {time.time() - t:.1f}s')
    if keep:
        ob['_n'] = len(V); return ob, V, Q, N, cols
    return ob


_SCULPTED = {}


def sculpt_cached(key, name, f, lo, hi, h, mat, disp=None, paint=None, uv=None, project=2):
    """sculpt, remembered for the rest of the run: the same key gives the same mesh again without meshing it (a hand shape or a face
    that comes back in a later picture). The key must name everything the shape depends on."""
    t = time.time()
    if key in _SCULPTED:
        V, Q, cols, uvs = _SCULPTED[key]; ob = make_mesh(name, V, Q, mat, cols=cols, uv=uvs)
        log(f'sculpt {name}: {len(V)} points, from the cache, {time.time() - t:.1f}s'); return ob
    V, Q = S.mesh(f, lo, hi, h, project=project)
    N = np.concatenate([S.grad(f, V[a:a + 200_000], h * .6) for a in range(0, len(V), 200_000)]) if len(V) else V
    P = V
    if disp is not None:
        V = V + N * np.asarray(disp(P, N), np.float32)[:, None]
    cols = paint(P, N) if paint else None
    uvs = uv(P, N) if uv else None
    _SCULPTED[key] = (V, Q, cols, uvs)
    ob = make_mesh(name, V, Q, mat, cols=cols, uv=uvs)
    log(f'sculpt {name}: {len(V)} points, {time.time() - t:.1f}s'); return ob


def lathe(name, profile, mat, seg=96, loc=(0, 0, 0), R=None, close=True, uvscale=1.0):
    """Revolve (radius, z) points round Z."""
    pr = np.asarray(profile, float); n = len(pr)
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = np.stack([pr[:, None, 0] * np.cos(th), pr[:, None, 0] * np.sin(th), np.repeat(pr[:, None, 1], seg, 1)], -1).reshape(-1, 3)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))])
    uv = np.stack([np.tile(th * pr[:, 0].max(), n), np.repeat(L, seg)], 1) * uvscale
    q = []
    for i in range(n - 1):
        a = i * seg + np.arange(seg); b = i * seg + (np.arange(seg) + 1) % seg
        q.append(np.stack([a, b, b + seg, a + seg], 1))
    ob = make_mesh(name, V, np.concatenate(q), mat, uv=uv)
    ob.location = loc
    if R is not None:
        ob.rotation_euler = Matrix(R.tolist()).to_euler()
    return ob


def tube_mesh(name, pts, radius, mat, seg=16, closed=False, caps=True, squash=1.0):
    """A pipe along a list of points (parallel-transport frame). radius: number or per point."""
    P = np.asarray(pts, float); n = len(P)
    r = np.full(n, radius, float) if np.ndim(radius) == 0 else np.asarray(radius, float)
    T = np.gradient(P, axis=0) if not closed else (np.roll(P, -1, 0) - np.roll(P, 1, 0))
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    u = np.cross(T[0], (0, 0, 1)); u = u if np.linalg.norm(u) > 1e-3 else np.cross(T[0], (1, 0, 0)); u /= np.linalg.norm(u)
    U = [u]
    for i in range(1, n):
        u = U[-1] - (U[-1] @ T[i]) * T[i]; U.append(u / max(np.linalg.norm(u), 1e-9))
    U = np.array(U); W = np.cross(T, U)
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = P[:, None] + r[:, None, None] * (np.cos(th)[None, :, None] * U[:, None] + squash * np.sin(th)[None, :, None] * W[:, None])
    V = V.reshape(-1, 3); q = []
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        a = i * seg + np.arange(seg); b = i * seg + (np.arange(seg) + 1) % seg
        c = j * seg + (np.arange(seg) + 1) % seg; d = j * seg + np.arange(seg)
        q.append(np.stack([a, b, c, d], 1))
    Q = np.concatenate(q)
    if caps and not closed:                       # round ends
        for end in (0, n - 1):
            s = -1 if end == 0 else 1
            base = end * seg + np.arange(seg); k0 = len(V)
            rings = []
            for f in (0.5, 0.85):
                rings.append(P[end] + s * T[end] * r[end] * f + (r[end] * np.sqrt(1 - f * f)) * (np.cos(th)[:, None] * U[end] + squash * np.sin(th)[:, None] * W[end]))
            tip = P[end] + s * T[end] * r[end]
            V = np.vstack([V] + rings + [tip[None]])
            prev = base
            for m in range(2):
                cur = k0 + m * seg + np.arange(seg)
                qq = np.stack([prev, np.roll(prev, -1), np.roll(cur, -1), cur], 1)
                Q = np.vstack([Q, qq if s > 0 else qq[:, ::-1]]); prev = cur
            tp = np.full(seg, k0 + 2 * seg)
            qq = np.stack([prev, np.roll(prev, -1), tp, tp], 1)
            Q = np.vstack([Q, qq if s > 0 else qq[:, ::-1]])
    return make_mesh(name, V, Q, mat)


def bevel_box(name, size, mat, bevel=0.05, seg=5, loc=(0, 0, 0), rot=(0, 0, 0)):
    import bmesh
    me = bpy.data.meshes.new(name); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:] , offset=bevel, segments=seg, profile=0.5, affect='EDGES', clamp_overlap=True)
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob); me.materials.append(mat)
    ob.location = loc; ob.rotation_euler = [math.radians(a) for a in rot]
    auto_smooth(ob, 35)
    return ob


def auto_smooth(ob, deg=30):
    for e in ob.data.edges:
        e.use_edge_sharp = False
    ob.data.set_sharp_from_angle(angle=math.radians(deg))


def extrude_poly(name, poly, depth, mat, bevel=0.0, seg=3, holes=()):
    """A 2D outline (x, z) given thickness along Y, with rounded edges (a curve object)."""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
    cu.extrude = max(depth / 2 - bevel, 0); cu.bevel_depth = bevel; cu.bevel_resolution = seg
    for pl in (poly,) + tuple(holes):
        sp = cu.splines.new('POLY'); sp.points.add(len(pl) - 1)
        sp.points.foreach_set('co', np.concatenate([np.asarray(pl, float), np.zeros((len(pl), 1)), np.ones((len(pl), 1))], 1).ravel())
        sp.use_cyclic_u = True
    ob = bpy.data.objects.new(name, cu); bpy.context.collection.objects.link(ob); cu.materials.append(mat)
    ob.rotation_euler = (math.radians(90), 0, 0)
    return ob


def text(name, body, font, size, mat, depth=0.02, bevel=0.0, loc=(0, 0, 0), rot=(90, 0, 0), align='CENTER'):
    cu = bpy.data.curves.new(name, 'FONT'); cu.body = body; cu.font = bpy.data.fonts.load(os.path.abspath(font), check_existing=True)
    cu.size = size; cu.extrude = depth / 2; cu.bevel_depth = bevel; cu.bevel_resolution = 2; cu.align_x = align; cu.align_y = 'CENTER'
    ob = bpy.data.objects.new(name, cu); bpy.context.collection.objects.link(ob); cu.materials.append(mat)
    ob.location = loc; ob.rotation_euler = [math.radians(a) for a in rot]
    return ob


def place(ob, loc=None, rot=None, scale=None, parent=None):
    if loc is not None: ob.location = loc
    if rot is not None: ob.rotation_euler = [math.radians(a) for a in rot]
    if scale is not None: ob.scale = (scale,) * 3 if np.ndim(scale) == 0 else scale
    if parent is not None: ob.parent = parent
    return ob


def empty(name='e', loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0, parent=None):
    ob = bpy.data.objects.new(name, None); bpy.context.collection.objects.link(ob)
    return place(ob, loc, rot, scale, parent)


# ------------------------------------------------------------------------------------------------ fibres
def strands(name, P, rad, mat, cols=None, parent=None):
    """Hair or wool: P (n, k, 3) points; rad number or (k,) or (n,k)."""
    n, k, _ = P.shape
    cu = bpy.data.hair_curves.new(name); cu.add_curves([k] * n)
    cu.attributes['position'].data.foreach_set('vector', np.asarray(P, np.float32).ravel())
    r = np.broadcast_to(np.asarray(rad, np.float32) if np.ndim(rad) else np.full(k, rad, np.float32), (n, k)) if np.ndim(rad) < 2 else np.asarray(rad, np.float32)
    a = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT')
    a.data.foreach_set('value', np.ascontiguousarray(r, dtype=np.float32).ravel())
    if cols is not None:
        a = cu.attributes.new('Col', 'FLOAT_COLOR', 'CURVE')
        a.data.foreach_set('color', np.concatenate([cols, np.ones((n, 1))], 1).astype(np.float32).ravel())
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu); bpy.context.collection.objects.link(ob)
    if parent: ob.parent = parent
    return ob


def scatter(V, Q, n, seed=0, weight=None):
    """n random points on a quad mesh: positions, normals, barycentric source (tri vertex ids, weights)."""
    rng = np.random.default_rng(seed)
    T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]) if Q.shape[1] == 4 else Q
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cr = np.cross(b - a, c - a); ar = np.linalg.norm(cr, axis=1)
    if weight is not None:
        ar = ar * weight[T].mean(1)
    i = rng.choice(len(T), n, p=ar / ar.sum())
    u, v = rng.random(n), rng.random(n); m = u + v > 1; u[m], v[m] = 1 - u[m], 1 - v[m]
    w = np.stack([1 - u - v, u, v], 1)
    P = (V[T[i]] * w[..., None]).sum(1)
    Nn = cr[i] / np.maximum(np.linalg.norm(cr[i], axis=1, keepdims=True), 1e-12)
    return P, Nn, T[i], w


def fuzz(name, V, Q, n, length, rad, mat, cols=None, seed=0, lift=0.55, curl=0.6, k=5, weight=None, col_jitter=0.06, parent=None):
    """Short stray fibres on a surface: felt, wool, velvet pile."""
    P, N, t, w = scatter(V, Q, n, seed, weight)
    rng = np.random.default_rng(seed + 1)
    r = rng.normal(size=(n, 3)); r -= (r * N).sum(1, keepdims=True) * N; r /= np.linalg.norm(r, axis=1, keepdims=True)
    L = length * (0.35 + 0.9 * rng.random(n) ** 1.6)
    d = N * lift + r * (1 - lift * .5); d /= np.linalg.norm(d, axis=1, keepdims=True)
    b = rng.normal(size=(n, 3)) * curl
    s = np.linspace(0, 1, k)
    pts = P[:, None] + d[:, None] * (s * L[:, None])[..., None] + b[:, None] * ((s ** 2) * L[:, None])[..., None] * 0.5
    c = None
    if cols is not None:
        c = (cols[t] * w[..., None]).sum(1); c = np.clip(c * (1 + rng.normal(size=(n, 1)) * col_jitter * 3) + col_jitter * .15, 0, 1)
    return strands(name, pts, rad * np.linspace(1, .45, k), mat, c, parent)


def fuzz_at(name, P, N, length, rad, mat, cols=None, seed=0, lift=0.55, curl=0.6, k=5, col_jitter=0.06, parent=None):
    """Like fuzz, from roots the caller fixed on the surface (positions, normals, colours): fibre i is the same fibre in every pose,
    so it travels with the cloth instead of landing somewhere new each time the cloth is rebuilt."""
    P = np.asarray(P, float); N = np.asarray(N, float); n = len(P)
    rng = np.random.default_rng(seed + 1)
    r = rng.normal(size=(n, 3)); r -= (r * N).sum(1, keepdims=True) * N; r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-9)
    L = length * (0.35 + 0.9 * rng.random(n) ** 1.6)
    d = N * lift + r * (1 - lift * .5); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    b = rng.normal(size=(n, 3)) * curl
    s = np.linspace(0, 1, k)
    pts = P[:, None] + d[:, None] * (s * L[:, None])[..., None] + b[:, None] * ((s ** 2) * L[:, None])[..., None] * 0.5
    c = None
    if cols is not None:
        c = np.clip(np.asarray(cols, float) * (1 + rng.normal(size=(n, 1)) * col_jitter * 3) + col_jitter * .15, 0, 1)
    return strands(name, pts, rad * np.linspace(1, .45, k), mat, c, parent)


# ------------------------------------------------------------------------------------------------ light and camera
def kelvin(k):
    k = k / 100.0
    r = 255 if k <= 66 else 329.7 * (k - 60) ** -0.1332
    g = 99.47 * math.log(k) - 161.1 if k <= 66 else 288.1 * (k - 60) ** -0.0755
    b = 255 if k >= 66 else (0 if k <= 19 else 138.5 * math.log(k - 10) - 305.0)
    c = np.clip(np.array([r, g, b]) / 255, 0, 1) ** 2.2
    return tuple(c / c.max())


def light(kind, loc, target, power, color=(1, 1, 1), size=1.0, size_y=None, spot=45, blend=0.5, name='L', spread=None, cam_vis=False):
    d = bpy.data.lights.new(name, kind); d.energy = power; d.color = color
    if kind == 'AREA':
        d.size = size
        if size_y: d.shape = 'RECTANGLE'; d.size_y = size_y
        if spread: d.spread = math.radians(spread)
    elif kind == 'SPOT':
        d.spot_size = math.radians(spot); d.spot_blend = blend; d.shadow_soft_size = size
    else:
        d.shadow_soft_size = size
    o = bpy.data.objects.new(name, d); bpy.context.collection.objects.link(o); o.location = loc
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    o.visible_camera = cam_vis
    return o


def camera(loc, target, lens=50, fstop=None, focus=None, roll=0.0, shift=(0, 0), sensor=24):
    c = bpy.data.cameras.new('cam'); c.lens = lens; c.sensor_width = sensor; c.sensor_height = sensor * 16 / 9; c.sensor_fit = 'HORIZONTAL'
    c.shift_x, c.shift_y = shift; c.clip_start = 0.01; c.clip_end = 500
    if fstop:
        c.dof.use_dof = True; c.dof.aperture_fstop = fstop
        c.dof.focus_distance = (Vector(focus) - Vector(loc)).length if focus is not None and np.ndim(focus) else (focus or (Vector(target) - Vector(loc)).length)
        c.dof.aperture_blades = 0
    o = bpy.data.objects.new('cam', c); bpy.context.collection.objects.link(o); o.location = loc
    q = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y')
    o.rotation_euler = (q @ Matrix.Rotation(math.radians(roll), 4, 'Z').to_quaternion()).to_euler()
    bpy.context.scene.camera = o
    return o


def world(color=(0.02, 0.02, 0.025), strength=1.0):
    bg = bpy.context.scene.world.node_tree.nodes['Background']
    bg.inputs[0].default_value = (*color, 1); bg.inputs[1].default_value = strength


def project(cam, p, w, h):
    """Where a 3D point lands in the picture (pixels, y down)."""
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = w, h
    bpy.context.view_layer.update()
    c = world_to_camera_view(sc, cam, Vector(p))
    return c.x * w, (1 - c.y) * h


# ------------------------------------------------------------------------------------------------ render
def render(path, w, h, spp, denoise=True, noise=0.012, seed=7, bounces=(8, 3, 4, 6), transparent=False, save_npz=True, look=None, clamp=8.0, border=None):
    sc = bpy.context.scene; r = sc.render; cy = sc.cycles
    r.engine = 'CYCLES'; cy.device = 'CPU'; r.resolution_x, r.resolution_y = w, h; r.resolution_percentage = 100
    cy.samples = spp; cy.use_adaptive_sampling = True; cy.adaptive_threshold = noise; cy.adaptive_min_samples = max(16, spp // 6)
    cy.use_denoising = denoise; cy.denoiser = 'OPENIMAGEDENOISE'; cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; cy.denoising_prefilter = 'ACCURATE'
    cy.seed = seed; cy.use_animated_seed = False
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces = bounces
    cy.transparent_max_bounces = 12; cy.caustics_reflective = False; cy.caustics_refractive = False; cy.blur_glossy = 0.6
    cy.sample_clamp_indirect = clamp; cy.use_light_tree = True
    try:
        sc.cycles_curves.shape = 'RIBBONS'
    except Exception:
        pass
    r.film_transparent = transparent; r.filter_size = 1.3
    r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '16'; r.image_settings.color_mode = 'RGBA' if transparent else 'RGB'
    sc.view_settings.view_transform = 'Raw' if 'Raw' in [x.identifier for x in sc.view_settings.bl_rna.properties['view_transform'].enum_items] else 'Standard'
    r.use_border = False
    if border:
        r.use_border = True; r.use_crop_to_border = False; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = border
    exr = os.path.abspath(path) + '.exr'; os.makedirs(os.path.dirname(exr), exist_ok=True)
    r.filepath = exr
    t = time.time(); bpy.ops.render.render(write_still=True); dt = time.time() - t
    log(f'RENDER {os.path.basename(path)} {w}x{h} {spp}spp {dt:.1f}s')
    im = bpy.data.images.load(exr); n = im.channels
    a = np.empty(w * h * n, np.float32); im.pixels.foreach_get(a)
    a = a.reshape(h, w, n)[::-1]
    bpy.data.images.remove(im); os.remove(exr)
    rgb = a[..., :3]
    if save_npz:
        np.savez_compressed(path + '.npz', rgb=rgb.astype(np.float16), alpha=a[..., 3].astype(np.float16) if n == 4 else np.zeros(0), seconds=dt)
    save_png(path + '.png', post.finish(rgb, **(look or {})))
    return rgb, dt


def save_png(path, rgb8):
    try:
        from PIL import Image
        Image.fromarray(rgb8).save(path)
    except ImportError:
        h, w = rgb8.shape[:2]; im = bpy.data.images.new('o', w, h)
        x = np.ones((h, w, 4), np.float32); x[..., :3] = rgb8[::-1] / 255.0
        im.pixels.foreach_set(x.ravel()); im.filepath_raw = path; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)


def unlink_light(lights, objs):
    """These objects neither receive nor reflect these lights."""
    c = bpy.data.collections.new('excl')
    for o in objs: c.objects.link(o)
    for co in c.collection_objects: co.light_linking.link_state = 'EXCLUDE'
    for l in lights: l.light_linking.receiver_collection = c


def safe_check(cam, w=1080, h=1920, prefixes=(), top=269, right=950, bottom=1536):
    """Where every word and every face lands in the picture, and whether it's inside the safe zone."""
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = w, h; bpy.context.view_layer.update(); bad = 0; mx = [9999, 9999, 0, 0]
    for o in bpy.data.objects:
        if not (o.type == 'FONT' or o.name.startswith(tuple(prefixes))): continue
        P = [o.matrix_world @ Vector(c) for c in o.bound_box]; q = [world_to_camera_view(sc, cam, p) for p in P]
        xs, ys = [c.x * w for c in q], [(1 - c.y) * h for c in q]; b = (min(xs), min(ys), max(xs), max(ys))
        mx = [min(mx[0], b[0]), min(mx[1], b[1]), max(mx[2], b[2]), max(mx[3], b[3])]
        if b[1] < top or b[2] > right or b[3] > bottom:
            bad += 1; log('SAFE outside', o.name, [round(v) for v in b])
    log('SAFE words and faces span', [round(v) for v in mx], 'outside:', bad)
