# The finish: glow, tone curve, grade, grain. Numpy only; works on scene-linear pictures (float, H x W x 3).
import numpy as np

_A = np.array([[0.842479062253094, 0.0784335999999992, 0.0792237451477643],
               [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
               [0.0423756549057051, 0.0784336, 0.879142973793104]])
_AI = np.linalg.inv(_A)


def agx(rgb, slope=1.0, power=1.0, sat=1.0, offset=0.0):
    """A compact AgX tone curve. Returns display values 0..1."""
    x = np.maximum(rgb, 0) @ _A.T
    x = np.clip(np.log2(np.maximum(x, 1e-10)), -12.47393, 4.026069)
    x = (x + 12.47393) / (4.026069 + 12.47393)
    x2 = x * x; x4 = x2 * x2
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    x = np.maximum(x, 0)
    x = np.maximum(x * slope + offset, 0) ** power
    l = (x * np.array([0.2126, 0.7152, 0.0722])).sum(-1, keepdims=True)
    x = l + sat * (x - l)
    return np.clip(x @ _AI.T, 0, 1)


def _blur1(a, s, axis):
    r = max(1, int(np.ceil(s * 2.6))); k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    a = np.moveaxis(a, axis, 0)
    pad = np.pad(a, [(r, r)] + [(0, 0)] * (a.ndim - 1), mode='edge')
    out = np.zeros_like(a)
    for i, w in enumerate(k):
        out += w * pad[i:i + a.shape[0]]
    return np.moveaxis(out, 0, axis)


def blur(a, s):
    if s < 0.3:
        return a
    f = 1
    b = a
    while s / f > 4 and min(b.shape[:2]) > 16:            # work smaller for big radii
        h, w = b.shape[0] // 2 * 2, b.shape[1] // 2 * 2
        b = (b[:h:2, :w:2] + b[1:h:2, :w:2] + b[:h:2, 1:w:2] + b[1:h:2, 1:w:2]) * 0.25; f *= 2
    b = _blur1(_blur1(b, s / f, 0), s / f, 1)
    if f > 1:
        H, W = a.shape[:2]
        y = np.clip((np.arange(H) + .5) / f - .5, 0, b.shape[0] - 1); x = np.clip((np.arange(W) + .5) / f - .5, 0, b.shape[1] - 1)
        y0 = np.floor(y).astype(int); x0 = np.floor(x).astype(int)
        y1 = np.minimum(y0 + 1, b.shape[0] - 1); x1 = np.minimum(x0 + 1, b.shape[1] - 1)
        fy = (y - y0)[:, None, None]; fx = (x - x0)[None, :, None]
        b = (b[y0][:, x0] * (1 - fx) + b[y0][:, x1] * fx) * (1 - fy) + (b[y1][:, x0] * (1 - fx) + b[y1][:, x1] * fx) * fy
    return b


def bloom(rgb, amount=0.08, threshold=1.0, scale=1.0):
    """Light spilling from the bright parts, at five sizes."""
    W = rgb.shape[1] / 1080 * scale
    hi = np.maximum(rgb - threshold, 0); hi = hi / (1 + hi / 14)          # a very hot pixel doesn't take over
    out = rgb.copy()
    for s, a in ((3, .34), (8, .26), (20, .18), (52, .13), (130, .09)):
        out += blur(hi, s * W) * a * amount * 5
    return out


def finish(rgb, exposure=0.0, slope=1.06, power=1.12, sat=1.12, glow=0.08, threshold=1.0, vignette=0.22, grain=0.010,
           tint=(1, 1, 1), lift=(0, 0, 0), seed=1):
    x = np.asarray(rgb, np.float64) * 2.0 ** exposure * np.array(tint)
    x = bloom(x, glow, threshold)
    H, W = x.shape[:2]
    if vignette:
        yy, xx = np.mgrid[0:H, 0:W]; r2 = ((xx / W - .5) / .62) ** 2 + ((yy / H - .47) / .66) ** 2
        x *= (1 - vignette * np.clip(r2, 0, 1.6) ** 1.4)[..., None]
    y = agx(x, slope, power, sat)
    y = y + np.array(lift) * (1 - y)
    if grain:
        rng = np.random.default_rng(seed); g = rng.normal(size=(H, W)); g = (g + _blur1(_blur1(g, .7, 0), .7, 1) * 1.5)
        y = y + g[..., None] * grain * (0.35 + 0.65 * (1 - np.abs(y.mean(-1, keepdims=True) * 2 - 1)))
    return (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)
