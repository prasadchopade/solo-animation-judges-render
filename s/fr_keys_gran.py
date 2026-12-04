# THE FRIDAY ROBBER, P3: her animatic keys (the scenes and cameras live in d1/fr_scenes_gran.py, for P4/P5). One set at a time; inside
# a set she's rebuilt only where a key changes her (gran_body.build(reuse=...)). Logs each key's build seconds and where its key things
# land against the safe zone (x <= 475, 135 <= y <= 768 at 540 x 960), then renders it.
#   sets=bank,steps,stage,door  keys=GC,CI,...  (a key list limits the run to those keys)
import sys, os, time, json; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from mathutils import Vector
from jl import bl
from d1 import gran_head as GH, fr_scenes_gran as FS
A = bl.args(w=540, h=960, spp=28, name='keys', detail=.6, fur=.5, sets='bank,steps,stage,door', keys='')
GH.OPTS.update(brows='arch', fins=True, seat=False)
OUT = f"out/{A['name']}"; os.makedirs(OUT, exist_ok=True)
only = [k for k in str(A['keys']).split(',') if k]; log = []


def safe(key, cam, groups):
    """Each group's box on the picture (mesh and strand bounds, not hidden ones), against the safe zone."""
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; W, H = A['w'], A['h']; sc.render.resolution_x, sc.render.resolution_y = W, H; bpy.context.view_layer.update(); res = {}
    for g, pre in groups.items():
        if not pre: continue
        pts = [o.matrix_world @ Vector(c) for o in bpy.data.objects if o.name.startswith(pre) and o.type in ('MESH', 'CURVES') and not o.hide_render for c in o.bound_box]
        q = [world_to_camera_view(sc, cam, p) for p in pts if (cam.matrix_world.inverted() @ p).z < 0]
        if not q: bl.log(f'SAFE {key} {g}: not in front of the camera'); continue
        x0, x1 = min(c.x for c in q) * W, max(c.x for c in q) * W; y0, y1 = (1 - max(c.y for c in q)) * H, (1 - min(c.y for c in q)) * H
        out = [w for w, c in (('right', x1 > 475), ('top', y0 < 135), ('bottom', y1 > 768), ('left', x0 < 0)) if c]
        res[g] = [round(v) for v in (x0, y0, x1, y1)] + [','.join(out) or 'inside']
        bl.log(f'SAFE {key} {g}: x {x0:.0f}..{x1:.0f} y {y0:.0f}..{y1:.0f}', 'OUTSIDE ' + ','.join(out) if out else 'inside')
    return res


for sname in [s for s in str(A['sets']).split(',') if s]:
    make, keys = FS.SETS[sname]; keys = [k for k in keys if not only or k in only]
    if not keys: continue
    bl.reset(); t = time.time(); st = make(A); bl.log(f'SET {sname}: {time.time() - t:.1f}s')
    for k in keys:
        t = time.time()
        try:
            cam, groups = FS.KEYS[k](st, A); bpy.context.view_layer.update()
        except Exception as ex:
            import traceback; traceback.print_exc(); bl.log(f'KEY {k} FAILED: {ex!r}'); log.append(dict(key=k, failed=repr(ex))); continue
        tb = round(time.time() - t, 1); bl.log(f'KEY {k}: built in {tb}s')
        try:
            sf = safe(k, cam, groups)
        except Exception as ex:
            sf = repr(ex); bl.log('SAFE check failed', sf)
        c = cam.matrix_world.translation; log.append(dict(key=k, build_s=tb, camera=[round(v, 3) for v in c], lens=cam.data.lens, safe=sf))
        t = time.time(); bl.render(f'{OUT}/{k}', A['w'], A['h'], A['spp']); log[-1]['render_s'] = round(time.time() - t, 1)
json.dump(log, open(f'{OUT}/keys_{A["sets"].replace(",", "_")}.json', 'w'), indent=1, default=str)
bl.log('KEYS ' + json.dumps(log, default=str))
