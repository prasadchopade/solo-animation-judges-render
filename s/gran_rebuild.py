# P3, the partial rebuild, measured: build her for frame 0's giggle once, then for the next pictures rebuild only the parts whose
# inputs changed (gran_body.build(reuse=...)), and a hand shape or a face that comes back comes from the sculpt cache. No rendering:
# only the seconds each picture's build takes, against a full build on the same machine.
import sys, os, json, time; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from jl import bl
from d1 import gran_head as GH, gran_body as GB, gran_moves as MV
A = bl.args(detail=1.0, fur=1.0, name='rebuild')
GH.OPTS.update(brows='arch', fins=True, seat=False)
bl.reset()
OUT = 'out/' + A['name']; os.makedirs(OUT, exist_ok=True)
hm = GB.materials(); times = []


def kw(p):
    return MV.frame0_kwargs(p, A['detail'], A['fur'])


def timed(label, fn):
    t = time.time(); r = fn(); bpy.context.view_layer.update(); dt = round(time.time() - t, 1); times.append(dict(picture=label, build_s=dt)); bl.log(f'BUILD {label}: {dt}s'); return r


p0 = MV.giggle(0)
root, info = timed('k0, full build', lambda: GB.build(p0['E'], 'rob', m=hm, **kw(p0)))
for k in (1, 2, 3):
    pk = MV.giggle(k)
    root, info = timed(f'k{k}, partial: her face, her bag arm (a new hand shape), the bag rehung', lambda pk=pk: GB.build(pk['E'], 'rob', m=hm, reuse=info, **kw(pk)))
p3 = MV.giggle(3); E_oh = dict(p3['E'], open=.30, wide=-.40, purse=.50)                # a mouth shape, nothing else
root, info = timed('partial: the face only (a new mouth shape)', lambda: GB.build(E_oh, 'rob', m=hm, reuse=info, **kw(p3)))
pa = dict(p3); arms = dict(p3['arms']); el, wr, hp, fy, fc = arms['r']; arms['r'] = (el, tuple(np.array(wr) + [0, -.03, .03]), hp, fy, fc); pa['arms'] = arms
root, info = timed('partial: the bag arm only (the same hand shape, cached)', lambda: GB.build(E_oh, 'rob', m=hm, reuse=info, **kw(pa)))
root, info = timed('partial: the face back to an earlier one (cached)', lambda: GB.build(p3['E'], 'rob', m=hm, reuse=info, **kw(pa)))
root, info = timed('partial: the mouth shape again (cached)', lambda: GB.build(E_oh, 'rob', m=hm, reuse=info, **kw(pa)))
root, info = timed('partial: nothing changed (a held pose)', lambda: GB.build(E_oh, 'rob', m=hm, reuse=info, **kw(pa)))
bl._SCULPTED.clear()                                                    # a fresh full build of a new picture, on the same machine, for comparison
p5 = MV.giggle(5)
timed('k5, full build (nothing reused, cache cleared)', lambda: GB.build(p5['E'], 'rob', m=hm, **kw(p5)))
json.dump(times, open(f'{OUT}/rebuild_times.json', 'w'), indent=1)
bl.log('REBUILD ' + json.dumps(times))
