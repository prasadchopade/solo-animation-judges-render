# A laugh without any new engine: each character's own Kokoro voice says short bursts ("huh", "heh", "hih"), and code places them in a laugh's rhythm:
# four to six a second, falling in pitch and loudness, with breath between and a breath in at the end. Then a sound classifier says what it hears.
#   python v/laugh.py <who>      -> out/laugh/<who>/<kind>_<take>.wav, out/laugh/<who>/score.json
# Nothing is recorded; no other speech engine is used. The classifier (AST, BSD-3-Clause) only listens.
import sys, os, json
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SR = 24000; OUT = Path('out/laugh')
# who: voice, language, the bursts it can say (phonemes), the laughs it needs
CAST = {
    'narrator': dict(voice='af_heart', lang='a', speed=1.0, kinds=('half', 'giggle', 'breathy')),
    'grandma': dict(voice='bf_emma,af_nicole', lang='b', speed=.96, kinds=('giggle', 'hidden', 'real')),
    'officer': dict(voice='bm_lewis,am_michael', lang='b', speed=1.0, kinds=('half', 'real')),
    'chatty': dict(voice='am_liam,af_bella', lang='a', speed=1.08, kinds=('giggle',)),
    'grock': dict(voice='am_onyx', lang='a', speed=.96, kinds=('heh',)),
    'clause': dict(voice='bf_emma,bm_daniel,bm_daniel', lang='b', speed=.94, kinds=('sigh',)),
    'gem': dict(voice='af_aoede', lang='a', speed=1.08, kinds=('snort',)),
    'mini': dict(voice='bf_isabella,af_nicole', lang='a', speed=.96, kinds=('whisper',)),
}
# the laugh in its place: the line before, the best take of that kind, the line after. Laughs sit between lines, never inside one.
CONTEXT = {
    'narrator': [('Every Friday, this grandma robs the same bank.', 'giggle', 'With a banana.'), ('Every Friday, this grandma robs the same bank.', 'half', 'Different banana.')],
    'grandma': [("Stick 'em up, dear.", 'hidden', 'Sorry. Is that rude?')],
    'officer': [('', 'half', 'You have the right to remain silent.')],
    'chatty': [('Eight robberies!', 'giggle', 'Perfect attendance!')],
}
BURST = {'uh': 'hˈʌ', 'eh': 'hˈɛ', 'ih': 'hˈɪ', 'er': 'hˈə', 'm': 'hˈʌm'}
# kind: bursts, bursts per second, start and end pitch (semitones from the voice's own), which syllables, how breathy, loudness fall (dB), a breath in after
KIND = {
    'half': dict(n=(2, 3), rate=5.2, up=2.0, down=-2.0, syl=('m', 'ih'), breath=.55, fall=9, inh=.18),
    'giggle': dict(n=(5, 7), rate=5.8, up=5.0, down=-1.0, syl=('ih', 'eh'), breath=.45, fall=10, inh=.30),
    'hidden': dict(n=(3, 5), rate=5.4, up=3.5, down=0.0, syl=('m', 'm', 'ih'), breath=.60, fall=8, inh=.22),
    'real': dict(n=(7, 10), rate=4.9, up=5.0, down=-4.0, syl=('uh', 'eh', 'uh'), breath=.40, fall=12, inh=.42),
    'breathy': dict(n=(3, 4), rate=5.0, up=1.5, down=-2.5, syl=('er', 'uh'), breath=.85, fall=8, inh=.25),
    'heh': dict(n=(1, 2), rate=3.6, up=0.0, down=-3.0, syl=('eh', 'er'), breath=.50, fall=4, inh=.0),
}


def say(pipes, ph, voice, lang, speed):
    from kokoro import KPipeline
    p = pipes.get(lang) or pipes.setdefault(lang, KPipeline(lang_code=lang, repo_id='hexgrad/Kokoro-82M'))
    r = next(iter(p.generate_from_tokens(ph, voice=voice, speed=speed))); a = r.audio; return (a.numpy() if hasattr(a, 'numpy') else np.asarray(a)).astype(np.float64)


def trim(y, thr=.04): e = np.convolve(np.abs(y), np.ones(120) / 120, 'same'); on = np.flatnonzero(e > e.max() * thr); return y[on[0]:on[-1] + 1]


def warp(x, st, dur):
    """One burst, moved in pitch (by resampling) and cut to length with its own decay."""
    r = 2 ** (st / 12); n = int(len(x) / r) - 1; t = np.arange(n) * r; i = t.astype(int); f = t - i; y = x[i] * (1 - f) + x[np.minimum(i + 1, len(x) - 1)] * f; m = int(dur * SR); y = np.pad(y, (0, max(0, m - len(y))))[:m]; a = int(.006 * SR); y[:a] *= np.linspace(0, 1, a); d = int(.45 * m); y[-d:] *= np.linspace(1, 0, d) ** 1.3; return y


def noise(d, lo, hi, rng):
    from scipy import signal
    return signal.sosfilt(signal.butter(2, [lo, hi], 'band', fs=SR, output='sos'), rng.normal(size=int(d * SR)))


def laugh(b, kind, seed):
    k = KIND[kind]; rng = np.random.default_rng(seed); n = int(rng.integers(k['n'][0], k['n'][1] + 1)); y = np.zeros(int((n / k['rate'] + 1.4) * SR)); t = .03; ref = max(np.abs(v).max() for v in b.values())
    for j in range(n):
        u = j / max(1, n - 1); st = k['up'] + (k['down'] - k['up']) * u ** .8 + rng.normal() * .5; step = (1 / k['rate']) * (1 + .10 * u + rng.normal() * .06); g = 10 ** (-k['fall'] * u / 20) * rng.uniform(.82, 1.0) * (.80 if j == 0 else 1.0)
        x = warp(b[k['syl'][int(rng.integers(len(k['syl'])))]] / ref, st, step * rng.uniform(.52, .70)); i = int(t * SR); y[i:i + len(x)] += x * g
        h = noise(step * .55, 900, 5200, rng); h *= np.hanning(len(h)) * .16 * k['breath'] * g; q = int((t + step * .46) * SR); y[q:q + len(h)] += h[:max(0, len(y) - q)]; t += step           # the breath between bursts
    if k['inh']: h = noise(k['inh'], 1200, 6500, rng); h *= (np.linspace(0, 1, len(h)) ** 1.6) * np.minimum(1, np.linspace(1, 0, len(h)) * 9) * .085; i = int((t + .05) * SR); y[i:i + len(h)] += h[:max(0, len(y) - i)]
    y = trim(y, .01); return y / (np.abs(y).max() + 1e-9) * .5


def sigh(b, seed):
    rng = np.random.default_rng(seed); x = b['uh'] / np.abs(b['uh']).max(); parts = [warp(x, s, .16) for s in (1.0, -.5, -2.0, -3.2)]; m = np.zeros(int(.95 * SR))
    for j, p in enumerate(parts): i = int(j * .10 * SR); m[i:i + len(p)] += p * (.55, .42, .28, .16)[j]
    h = noise(.95, 500, 4200, rng); h *= np.sin(np.pi * np.linspace(0, 1, len(h)) ** .6) ** 1.4 * .30; y = m + h; return y / np.abs(y).max() * .4


def snort(b, seed):
    rng = np.random.default_rng(seed); h = noise(.20, 250, 2600, rng); t = np.arange(len(h)) / SR; h *= np.exp(-t / .055) * (1 + .7 * np.sin(2 * np.pi * 46 * t)); x = warp(b['m'] / np.abs(b['m']).max(), 1.0, .16); y = np.zeros(int(.42 * SR)); y[:len(h)] += h / np.abs(h).max() * .7; i = int(.15 * SR); y[i:i + len(x)] += x * .55; return y / np.abs(y).max() * .45


def whisper(y, seed):
    """The line, whispered: its own mouth shapes (LPC), breath in place of the voice."""
    from scipy import signal
    rng = np.random.default_rng(seed); n, hop, order = 600, 150, 28; w = np.hanning(n); out = np.zeros(len(y) + n); pre = signal.lfilter([1, -.95], [1], y)
    for i in range(0, len(y) - n, hop):
        f = pre[i:i + n] * w; r = np.correlate(f, f, 'full')[n - 1:n + order]
        if r[0] < 1e-7: continue
        r[0] *= 1.0005; a = np.zeros(order); R = np.array([[r[abs(p - q)] for q in range(order)] for p in range(order)]); a = np.linalg.solve(R, r[1:order + 1]); e = rng.normal(size=n); g = np.sqrt(max(r[0] - a @ r[1:order + 1], 1e-9) / n); out[i:i + n] += signal.lfilter([g], np.r_[1, -a], e) * w
    out = signal.lfilter([1], [1, -.75], out[:len(y)]); return out / (np.abs(out).max() + 1e-9) * .45


def ast():
    from transformers import AutoFeatureExtractor, ASTForAudioClassification
    import torch
    N = 'MIT/ast-finetuned-audioset-10-10-0.4593'; fe, m = AutoFeatureExtractor.from_pretrained(N), ASTForAudioClassification.from_pretrained(N).eval(); want = ('Laughter', 'Baby laughter', 'Giggle', 'Snicker', 'Belly laugh', 'Chuckle, chortle', 'Sigh', 'Snort', 'Gasp', 'Breathing', 'Whispering', 'Speech', 'Crying, sobbing', 'Cough', 'Animal', 'Music')

    def listen(y):
        import librosa
        z = librosa.resample(np.pad(y, (int(.25 * SR),) * 2).astype(np.float32), orig_sr=SR, target_sr=16000)
        with torch.no_grad(): p = torch.sigmoid(m(**fe(z, sampling_rate=16000, return_tensors='pt')).logits[0]).numpy()
        L = m.config.id2label; top = sorted(((float(p[i]), L[i]) for i in range(len(p))), reverse=True)[:4]; d = {L[i]: round(float(p[i]), 3) for i in range(len(p)) if L[i] in want}; lau = max(d.get(k, 0) for k in ('Laughter', 'Giggle', 'Snicker', 'Belly laugh', 'Chuckle, chortle')); return dict(laugh=lau, top=[(n, round(v, 3)) for v, n in top], **d)
    return listen


if __name__ == '__main__':
    who = sys.argv[1]; c = CAST[who]; pipes = {}; b = {k: trim(say(pipes, ph, c['voice'], c['lang'], 1.25)) for k, ph in BURST.items()}; d = OUT / who; d.mkdir(parents=True, exist_ok=True); listen = ast(); rows = []; ys = {}
    from vlab import say as line
    for kind in c['kinds']:
        for s in range(12):
            if kind == 'sigh': y = sigh(b, s)
            elif kind == 'snort': y = snort(b, s)
            elif kind == 'whisper': break
            else: y = laugh(b, kind, s)
            r = dict(kind=kind, take=s, secs=round(len(y) / SR, 2), **listen(y)); rows.append(r); ys[kind, s] = y; sf.write(d / f'{kind}_{s}.wav', y, SR)
    if 'whisper' in c['kinds']:
        y, w = line(pipes, 'Did you mean, alone?', c['voice'], c['lang'], c['speed']); sf.write(d / 'plain.wav', y, SR)
        for s in range(3): z = whisper(np.asarray(y, float), s); rows.append(dict(kind='whisper', take=s, secs=round(len(z) / SR, 2), **listen(z))); sf.write(d / f'whisper_{s}.wav', z, SR)
    for i, (before, kind, after) in enumerate(CONTEXT.get(who, [])):
        top = max((r for r in rows if r['kind'] == kind), key=lambda r: r['laugh']); parts = []
        if before: a, _ = line(pipes, before, c['voice'], c['lang'], c['speed']); a = np.asarray(a, float); parts += [a / np.abs(a).max() * .6, np.zeros(int(.12 * SR))]
        parts.append(ys[kind, top['take']] * (.7 if kind in ('hidden', 'half', 'giggle') else 1.0))
        if after: a, _ = line(pipes, after, c['voice'], c['lang'], c['speed']); a = np.asarray(a, float); parts += [np.zeros(int(.18 * SR)), a / np.abs(a).max() * .6]
        y = np.concatenate(parts); sf.write(d / f'context_{i}.wav', y, SR); rows.append(dict(kind='context', take=i, laugh_take=f"{kind}_{top['take']}", text=f'{before} [{kind}] {after}'.strip(), secs=round(len(y) / SR, 2), **listen(y)))
    json.dump(dict(who=who, rows=rows), open(d / 'score.json', 'w'), indent=1)
    for kind in c['kinds']:
        R = sorted([r for r in rows if r['kind'] == kind], key=lambda r: -r['laugh'])[:3]
        for r in R: print(who, kind, r['take'], r['secs'], 's  laugh', r['laugh'], r['top'])
