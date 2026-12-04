# The table read, heard again: both Whispers on the whole dressed read (clean, through a phone, in a noisy room), its loudness and peak,
# and the laugh classifier on the laughs (advice only now: the user's ear decides).
#   python v/tablecheck.py <name>      reads v/tr/<name>.wav and v/tr/<name>.json -> out/tablecheck/<name>.json
import sys, os, json
import numpy as np, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SCRIPT = ("Every Friday, this grandma robs the same bank. Different banana. Stick 'em up, dear. You have the right to remain silent. That's the trouble, dear. "
          "Guilty! Not a loan! Did you mean alone? Overruled! Four say guilty. You're the fifth. "
          "Guilty, there's a policeman at her door every Friday. Not guilty, they leave her alone. Then you made it legal. Nobody comes for a lady with a banana. "
          "She won't start hers without him. That'd be rude. She'd packed two mugs. He thought it was just Fridays. Root cause: the rest of the week, she had to remain silent. "
          "Stick 'em up, dear. It's Tuesday, dear. I know. You could've just asked. I'd rather rob a bank.")


def lufs(x, sr):
    """Loudness (ITU-R BS.1770, gated) and true peak (4x oversampled), in LUFS and dBTP."""
    from scipy import signal
    b1, a1 = signal.iirfilter(2, 1500 / (sr / 2), btype='high', ftype='butter'); x = np.atleast_2d(x.T).T if x.ndim == 1 else x
    hs = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], x, axis=0)
    kw = signal.lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], hs, axis=0)
    blk, hop = int(.4 * sr), int(.1 * sr); z = np.array([np.mean(kw[i:i + blk] ** 2, axis=0).sum() for i in range(0, len(kw) - blk, hop)])
    l = -.691 + 10 * np.log10(z + 1e-12); z = z[l > -70]; g = -.691 + 10 * np.log10(z.mean() + 1e-12) - 10; z2 = z[(-.691 + 10 * np.log10(z + 1e-12)) > g]
    tp = 20 * np.log10(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max() + 1e-12); return round(-.691 + 10 * np.log10(z2.mean() + 1e-12), 1), round(tp, 1)


def main(name):
    import librosa
    from scipy import signal
    from vlab import ears, listen, werr, pink
    from laugh import ast
    x, sr = sf.read(os.path.join(HERE, 'tr', name + '.wav'), dtype='float32'); meta = json.load(open(os.path.join(HERE, 'tr', name + '.json'), encoding='utf-8'))
    script = meta.get('script', SCRIPT); L, TP = lufs(x, sr); m = x.mean(1) if x.ndim == 2 else x; x16 = librosa.resample(m, orig_sr=sr, target_sr=16000).astype(np.float32)
    e1, e2 = ears(); rows = []
    for cond in ('clean', 'phone', 'room'):
        if cond == 'phone': z = signal.sosfilt(signal.butter(4, [300, 7000], 'band', fs=16000, output='sos'), x16); z = (np.tanh(z / (np.abs(z).max() + 1e-9) * 2) * .5).astype(np.float32)
        elif cond == 'room': pn = pink(len(x16)); a = np.sqrt(np.mean(x16[np.abs(x16) > np.abs(x16).max() * .05] ** 2)); z = (x16 + pn * a * 10 ** (-12 / 20) / np.sqrt(np.mean(pn ** 2))).astype(np.float32)
        else: z = x16
        for nm, mdl in (('small', e1), ('large', e2)): h = listen(mdl, z); er, n = werr(script, h); rows.append(dict(cond=cond, ear=nm, err=er, words=n, heard=h)); print(name, cond, nm, er, '/', n, '|', h, flush=True)
    ear = ast(); laughs = []
    for ev in meta['events']:                                   # the classifier on every grandma line, as advice
        if ev['what'] in ('frank', 'chorus'):
            a, b = int((ev['t'] + .3) * sr), int((ev['t'] + .3 + ev['secs']) * sr); r = ear(librosa.resample(m[a:b], orig_sr=sr, target_sr=24000)); laughs.append(dict(t=ev['t'], laugh=r['laugh'], top=r['top']))
    out = dict(name=name, secs=meta['secs'], lufs=float(L), true_peak=float(TP), ears=rows, laughs=[dict(t=float(a['t']), laugh=float(a['laugh']), top=[(n, float(v)) for n, v in a['top']]) for a in laughs]); os.makedirs('out/tablecheck', exist_ok=True)
    json.dump(out, open(f'out/tablecheck/{name}.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps({k: v for k, v in out.items() if k != 'ears'}, ensure_ascii=False)[:1500], flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
