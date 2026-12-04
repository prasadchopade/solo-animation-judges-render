# The voice audition on a cloud machine: say the lines, dress them, listen with three ears. Modes:
#   gen <cast.json>            every candidate reads its three lines (takes: three paces) -> out/raw/<who>/<cand>/<line>.wav + words
#   score                      naturalness, word errors, sounds, creak, pitch, pace per clip (dry) -> out/score.json, out/score.md
#   dress <pick.json>          the chosen candidates, dry and dressed, through a phone and in a noisy room -> out/dressed, out/ears.json
import sys, os, json, re
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = Path('out'); SR = 24000


def say(pipes, text, voice, lang, speed):
    from kokoro import KPipeline
    p = pipes.get(lang) or pipes.setdefault(lang, KPipeline(lang_code=lang, repo_id='hexgrad/Kokoro-82M')); chunks, words, off = [], [], 0.0
    for r in p(text, voice=voice, speed=speed):
        a = r.audio.numpy() if hasattr(r.audio, 'numpy') else np.asarray(r.audio)
        for t in (r.tokens or []):
            if t.start_ts is None: continue
            words.append({'w': t.text, 't0': round(off + t.start_ts, 3), 't1': round(off + t.end_ts, 3), 'ph': getattr(t, 'phonemes', None) or ''})
        chunks.append(a); off += len(a) / SR
    return np.concatenate(chunks).astype(np.float32), words


def gen(spec, only='', ids=None):
    pipes = {}
    for who, d in spec.items():
        if who == 'note' or (only and who != only): continue
        for c in d['cands']:
            if ids and c['id'] not in ids: continue
            for lid, text in d['lines'].items():
                text, mul = (text if isinstance(text, list) else (text, 1.0)); text = c.get('say', {}).get(lid, text); y, w = say(pipes, text, c['voice'], c['lang'], round(c['speed'] * mul, 3)); q = OUT / 'raw' / who / c['id']; q.mkdir(parents=True, exist_ok=True); sf.write(q / f'{lid}.wav', y, SR, subtype='PCM_16'); (q / f'{lid}.json').write_text(json.dumps(dict(text=text, words=w, voice=c['voice'], speed=c['speed'], lang=c['lang'])))
        print(who, 'done', flush=True)


ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(); TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()


def num(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10 - 2] + ('' if n % 10 == 0 else ' ' + ONES[n % 10])
    return ONES[n // 100] + ' hundred' + ('' if n % 100 == 0 else ' ' + num(n % 100))


def norm(s):
    s = s.lower().replace('99.8%', 'ninety nine point eight per cent').replace('%', ' per cent').replace('percent', 'per cent'); s = re.sub(r'(\d+)\.(\d)', lambda m: num(int(m.group(1))) + ' point ' + num(int(m.group(2))), s); s = re.sub(r'\d+', lambda m: ' ' + num(int(m.group())) + ' ', s); s = re.sub(r"[^a-z' ]+", ' ', s).replace("'", '')
    s = s.replace('combover', 'comb over'); return s.split()


def werr(ref, hyp):
    r, h = norm(ref), norm(hyp); d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1): c = min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1])); p, d[j] = d[j], c
    return d[len(h)], len(r)


def damage(y, sr):
    import librosa
    f0, v, _ = librosa.pyin(y, fmin=55, fmax=500, sr=sr, frame_length=2048, hop_length=256); ok = ~np.isnan(f0); med = np.nanmedian(f0) if ok.any() else 0; creak = float(np.mean(f0[ok] < .62 * med) * 100) if ok.any() else 0
    f = f0[ok]; p10, p50, p90 = np.percentile(f, [10, 50, 90]) if len(f) > 4 else (0, 0, 0); st = 12 * np.log2(p90 / p10) if p10 > 0 else 0
    idx = np.flatnonzero(ok); tail = f0[idx[-14:]] if len(idx) > 14 else f; end = 12 * np.log2(tail[-4:].mean() / tail[:4].mean()) if len(tail) > 7 else 0.0
    c = librosa.feature.spectral_centroid(y=y, sr=sr)[0]; r = librosa.feature.rms(y=y)[0]; cen = float(np.average(c[:len(r)], weights=r[:len(c)])); return creak, float(p50), float(st), float(end), cen


def ears():
    from faster_whisper import WhisperModel
    return WhisperModel('small.en', device='cpu', compute_type='int8'), WhisperModel(os.environ.get('EAR2', 'large-v3'), device='cpu', compute_type='int8')


def listen(m, y16):
    s = list(m.transcribe(y16, beam_size=5, language='en', condition_on_previous_text=False)[0]); return ' '.join(x.text.strip() for x in s)


def phones():
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2PhonemeCTCTokenizer
    from phonemizer.backend import EspeakBackend
    from phonemizer.separator import Separator
    N = 'facebook/wav2vec2-lv-60-espeak-cv-ft'; tok = Wav2Vec2PhonemeCTCTokenizer.from_pretrained(N, do_phonemize=False); fe = Wav2Vec2FeatureExtractor.from_pretrained(N); net = Wav2Vec2ForCTC.from_pretrained(N).eval(); esp = {l: EspeakBackend(c, language_switch='remove-flags') for l, c in (('a', 'en-us'), ('b', 'en-gb'))}; sep = Separator(phone=' ', word='', syllable='')
    SAME = [set(s.split()) for s in ('t d ɾ ʔ', 'ə ɐ ɪ ᵻ ʌ ɨ', 'ɚ ɜː ɝ ɜ ə', 'i iː', 'u uː ʊ', 'ɑ ɑː ɒ a', 'ɔ ɔː oː', 'oʊ əʊ o oː', 'eɪ e ɛ', 'l ɫ', 'ɹ r', 'n̩ n', 'l̩ l')]
    SOFT = set('ə ɐ ɪ ᵻ ʌ ɨ ʔ ɾ h ɹ r ː'.split())

    def same(a, b): return a == b or any(a in s and b in s for s in SAME)
    gap = lambda p: .4 if p in SOFT else 1.0

    def check(y16, text, lang):
        words = re.findall(r"[A-Za-z][A-Za-z'’-]*|\d+", text); ph = esp[lang].phonemize([w.replace('-', ' ') for w in words], separator=sep, strip=True, njobs=1); E = [(p, k) for k, ps in enumerate(ph) for p in ps.split()]
        x = fe(y16, sampling_rate=16000, return_tensors='pt').input_values
        with torch.no_grad(): ids = net(x).logits.argmax(-1)[0]
        H = [p for p in tok.decode(ids).split() if p != '|' and not p.startswith('<')]; n, m = len(E), len(H); D = np.zeros((n + 1, m + 1)); B = np.zeros((n + 1, m + 1), int)
        for i in range(1, n + 1): D[i, 0] = D[i - 1, 0] + gap(E[i - 1][0]); B[i, 0] = 1
        for j in range(1, m + 1): D[0, j] = D[0, j - 1] + gap(H[j - 1]); B[0, j] = 2
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                c = (D[i - 1, j - 1] + (0 if same(E[i - 1][0], H[j - 1]) else 1), D[i - 1, j] + gap(E[i - 1][0]), D[i, j - 1] + gap(H[j - 1])); k = int(np.argmin(c)); D[i, j] = c[k]; B[i, j] = k
        cost = [0.0] * len(words); got = [[] for _ in words]; i, j = n, m
        while i > 0 or j > 0:
            k = B[i, j] if i > 0 and j > 0 else (1 if i > 0 else 2)
            if k == 0: w = E[i - 1][1]; cost[w] += 0 if same(E[i - 1][0], H[j - 1]) else 1; got[w].append(H[j - 1]); i -= 1; j -= 1
            elif k == 1: w = E[i - 1][1]; cost[w] += gap(E[i - 1][0]); i -= 1
            else: w = E[i - 1][1] if i > 0 else 0; cost[w] += gap(H[j - 1]); got[w].append(H[j - 1]); j -= 1
        fl = [f"{words[k]} /{ph[k]}/ heard /{' '.join(reversed(got[k]))}/" for k in range(len(words)) if len(ph[k].split()) >= 3 and cost[k] / len(ph[k].split()) >= .5]
        return fl, round(100 * sum(cost) / max(1, n), 1)
    return check


def emb():
    """A speaker model: how alike two voices sound (1 = the same person)."""
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    m = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', run_opts={'device': 'cpu'})

    def f(y16):
        with torch.no_grad(): e = m.encode_batch(torch.from_numpy(y16[None].astype(np.float32))).squeeze().numpy()
        return e / np.linalg.norm(e)
    return f


def score():
    import librosa, torch
    mos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True, skip_validation=True).eval(); e1, e2 = ears(); pc = phones(); em = emb(); rows = []; embs = {}
    for p in sorted((OUT / 'raw').rglob('*.wav')):
        who, cand, lid = p.parts[-3], p.parts[-2], p.stem; meta = json.loads(p.with_suffix('.json').read_text()); y, sr = sf.read(p, dtype='float32'); y16 = librosa.resample(y, orig_sr=sr, target_sr=16000).astype(np.float32); pad = np.concatenate([np.zeros(4800, np.float32), y16, np.zeros(8000, np.float32)])
        with torch.no_grad(): m = float(mos(torch.from_numpy(y16)[None], 16000).item())
        h1, h2 = listen(e1, pad), listen(e2, pad); er1, n = werr(meta['text'], h1); er2, _ = werr(meta['text'], h2); fl, per = pc(y16, meta['text'], meta['lang']); cr, f0, st, end, cen = damage(y, sr)
        rows.append(dict(who=who, cand=cand, line=lid, voice=meta['voice'], speed=meta['speed'], mos=round(m, 2), err=[er1, er2], words=n, heard=[h1, h2], per=per, flags=fl, creak=round(cr, 1), f0=round(f0), range=round(st, 1), end=round(end, 1), centroid=round(cen), dur=round(len(y) / sr, 2), ph=' '.join(w['w'] + '/' + w['ph'] + '/' for w in meta['words'])))
        embs.setdefault(f'{who}/{cand}', []).append(em(np.concatenate([y16, np.zeros(max(0, 16000 - len(y16)), np.float32)]))); r = rows[-1]; print(who, cand, lid, r['voice'], 'MOS', r['mos'], 'err', r['err'], 'per', per, 'creak', r['creak'], 'f0', r['f0'], '|', h2, '|', '; '.join(fl), flush=True)
    E = {k: (np.mean(v, 0) / np.linalg.norm(np.mean(v, 0))).tolist() for k, v in embs.items()}; (OUT / 'score.json').write_text(json.dumps(dict(rows=rows, emb=E), ensure_ascii=False))


def gen_best(spec, who, ids):
    """The chosen voices' three lines at five paces each; the cleanest pace of every line is kept (the narrator keeps its exact pace)."""
    import librosa
    pipes = {}; e1, _ = ears(); pc = phones(); log = []
    for c in spec[who]['cands']:
        if c['id'] not in ids: continue
        for lid, text in spec[who]['lines'].items():
            if lid not in ('plain', 'joke', 'surprise'): continue
            text, mul = (text if isinstance(text, list) else (text, 1.0)); cand = []
            for k, st in enumerate((1.0,) if who == 'narrator' else (1.0, .97, 1.03, .94, 1.06)):
                sp = round(c['speed'] * mul * st, 3); y, w = say(pipes, text, c['voice'], c['lang'], sp); y16 = librosa.resample(y, orig_sr=SR, target_sr=16000).astype(np.float32); h = listen(e1, np.concatenate([np.zeros(4800, np.float32), y16, np.zeros(8000, np.float32)])); er, _n = werr(text, h); fl, per = pc(y16, text, c['lang']); cr = damage(y, SR)[0]; cand.append((er, cr > 3, len(fl), cr, k, y, w, sp, h, per, fl))
            b = sorted(cand, key=lambda q: q[:5])[0]; q = OUT / 'raw' / who / c['id']; q.mkdir(parents=True, exist_ok=True); sf.write(q / f'{lid}.wav', b[5], SR, subtype='PCM_16'); (q / f'{lid}.json').write_text(json.dumps(dict(text=text, words=b[6], voice=c['voice'], speed=b[7], lang=c['lang'], creak=round(b[3], 1), err=b[0], heard=b[8], per=b[9], flags=b[10]), ensure_ascii=False)); log.append(dict(cand=c['id'], line=lid, speed=b[7], creak=round(b[3], 1), err=b[0], per=b[9], flags=b[10], ph=' '.join(x['w'] + '/' + x['ph'] + '/' for x in b[6]))); print(who, c['id'], lid, 'pace', b[7], 'creak', round(b[3], 1), 'err', b[0], '|', b[8], '|', '; '.join(b[10]), flush=True)
    (OUT / f'best_{who}.json').write_text(json.dumps(log, ensure_ascii=False))


def pink(n, seed=13):
    r = np.random.default_rng(seed); X = np.fft.rfft(r.standard_normal(n)); f = np.arange(len(X)); f[0] = 1; return np.fft.irfft(X / np.sqrt(f), n).astype(np.float32)


def dressed(pick):
    """pick: {who: {"cands": [cand ids], "lines": {...}}}: every chosen voice dressed, and what the ears hear of it."""
    import librosa, torch
    import dress as DR
    from scipy import signal
    e1, e2 = ears(); pc = phones(); em = emb(); rows = []; embs = {}
    for who, cands in pick.items():
        for c in cands:
            parts = []
            for p in sorted((OUT / 'raw' / who / c).glob('*.wav')):
                y, sr = sf.read(p, dtype='float32'); y48 = librosa.resample(y, orig_sr=sr, target_sr=48000); d = DR.dress(who, y48.astype(float), seed=len(p.stem)); q = OUT / 'dressed' / who / c; q.mkdir(parents=True, exist_ok=True); sf.write(q / f'{p.stem}.wav', np.clip(d, -1, 1), 48000, subtype='PCM_16'); meta = json.loads(p.with_suffix('.json').read_text()); x16 = librosa.resample(d.mean(1), orig_sr=48000, target_sr=16000).astype(np.float32); parts.append((p.stem, meta, x16))
            embs[f'{who}/{c}'] = [em(np.concatenate([x, np.zeros(max(0, 16000 - len(x)), np.float32)])).tolist() for _, _, x in parts]
            for cond in ('clean', 'phone', 'room'):
                seq = [np.zeros(8000, np.float32)]
                for lid, meta, x in parts:
                    if cond == 'phone': z = signal.sosfilt(signal.butter(4, [300, 7000], 'band', fs=16000, output='sos'), x); z = np.tanh(z / (np.abs(z).max() + 1e-9) * 2) * .5
                    elif cond == 'room': pn = pink(len(x)); a = np.sqrt(np.mean(x[np.abs(x) > np.abs(x).max() * .05] ** 2)); z = x + pn * a * 10 ** (-12 / 20) / np.sqrt(np.mean(pn ** 2))
                    else: z = x
                    seq += [z.astype(np.float32), np.zeros(14000, np.float32)]
                full = np.concatenate(seq); ref = ' '.join(m['text'] for _, m, _ in parts)
                for nm, e in (('small', e1), ('large', e2)): h = listen(e, full); er, n = werr(ref, h); rows.append(dict(who=who, cand=c, cond=cond, ear=nm, err=er, words=n, heard=h)); print(who, c, cond, nm, er, '/', n, '|', h, flush=True)
            for lid, meta, x in parts: fl, per = pc(x, meta['text'], meta['lang']); rows.append(dict(who=who, cand=c, cond='phonemes', line=lid, per=per, flags=fl)); print(who, c, lid, 'sounds off', per, '; '.join(fl), flush=True)
    (OUT / 'ears.json').write_text(json.dumps(dict(rows=rows, emb=embs), ensure_ascii=False))


def pilot(spec, only):
    """Every line of the script in its chosen voice at three paces; the cleanest take wins; then dressed, and heard again."""
    import librosa, torch
    import dress as DR
    from scipy import signal
    pipes = {}; e1, e2 = ears(); pc = phones(); mos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True, skip_validation=True).eval(); rows = []; best = {}
    steps = {'narrator': (1.0, .98, 1.02)}.get(only, (1.0, .96, 1.04)); v = spec['voices'][only]
    for lid, who, text, mul, *alts in spec['lines']:
        if who != only: continue
        cand = []; plain = text; tries = [(a_, st_) for a_ in [text] + (alts[0] if alts else []) for st_ in steps]
        for k, (text, st) in enumerate(tries):
            sp = round(v['speed'] * mul * st, 3); y, w = say(pipes, text, v['voice'], v['lang'], sp); y16 = librosa.resample(y, orig_sr=SR, target_sr=16000).astype(np.float32); pad = np.concatenate([np.zeros(4800, np.float32), y16, np.zeros(8000, np.float32)])
            with torch.no_grad(): m = float(mos(torch.from_numpy(y16)[None], 16000).item())
            h1 = listen(e1, pad); er1, n = werr(text, h1); fl, per = pc(y16, text, v['lang']); cr, f0, rg, end, cen = damage(y, SR); cand.append((er1, cr > 3, len(fl), cr, -m, k, y, w, sp, h1, per, f0))
            rows.append(dict(line=lid, who=who, take=k, speed=sp, text=text, mos=round(m, 2), err=er1, words=n, heard=h1, per=per, flags=fl, creak=round(cr, 1), f0=round(f0), dur=round(len(y) / SR, 2), ph=' '.join(q['w'] + '/' + q['ph'] + '/' for q in w))); print(lid, k, 'MOS', round(m, 2), 'err', er1, 'per', per, 'creak', round(cr, 1), '|', h1, '|', '; '.join(fl), flush=True)
        c = sorted(cand, key=lambda q: q[:6])[0]; q = OUT / 'pilot'; q.mkdir(parents=True, exist_ok=True); sf.write(q / f'{lid}.wav', c[6], SR, subtype='PCM_16'); d = DR.dress(only, librosa.resample(c[6], orig_sr=SR, target_sr=48000).astype(float), seed=len(lid) + len(text)); sf.write(q / f'{lid}.dressed.wav', np.clip(d, -1, 1), 48000, subtype='PCM_16'); best[lid] = dict(take=c[5], speed=c[8], text=plain, said=tries[c[5]][0], who=who, words=c[7], err=c[0], creak=round(c[3], 1)); (q / f'{lid}.json').write_text(json.dumps(best[lid], ensure_ascii=False))
    heard = []
    for cond in ('dry', 'dressed', 'phone', 'room'):                        # both Whispers on the whole character, three ways
        seq = [np.zeros(8000, np.float32)]
        for lid in best:
            if cond == 'dry': x = librosa.resample(sf.read(OUT / 'pilot' / f'{lid}.wav', dtype='float32')[0], orig_sr=SR, target_sr=16000)
            else: x = librosa.resample(sf.read(OUT / 'pilot' / f'{lid}.dressed.wav', dtype='float32', always_2d=True)[0].mean(1), orig_sr=48000, target_sr=16000)
            if cond == 'phone': z = signal.sosfilt(signal.butter(4, [300, 7000], 'band', fs=16000, output='sos'), x); x = np.tanh(z / (np.abs(z).max() + 1e-9) * 2) * .5
            if cond == 'room': pn = pink(len(x)); a_ = np.sqrt(np.mean(x[np.abs(x) > np.abs(x).max() * .05] ** 2)); x = x + pn * a_ * 10 ** (-12 / 20) / np.sqrt(np.mean(pn ** 2))
            seq += [x.astype(np.float32), np.zeros(14000, np.float32)]
        full = np.concatenate(seq); ref = ' '.join(b['text'] for b in best.values())
        for nm, e in (('small.en', e1), (os.environ.get('EAR2', 'large-v3'), e2)): h = listen(e, full); er, n = werr(ref, h); heard.append(dict(cond=cond, ear=nm, err=er, words=n, heard=h)); print(only, cond, nm, er, '/', n, '|', h, flush=True)
    if only == 'narrator' and spec.get('crowd'):                              # the crowd: single sounds in many of our own voices
        C = OUT / 'crowd'; C.mkdir(exist_ok=True, parents=True)
        for j, t in enumerate(spec.get('crowd', [])):
            for vv in ('af_bella', 'af_sky', 'af_nova', 'af_jessica', 'af_river', 'am_adam', 'am_puck', 'am_liam', 'am_eric', 'am_fenrir', 'bf_emma', 'bf_lily', 'bm_george', 'bm_lewis', 'bm_daniel', 'af_kore'): y, w = say(pipes, t, vv, vv[0], 1.0); sf.write(C / f'{j}_{vv}.wav', y, SR, subtype='PCM_16')
    (OUT / f'pilot_{only}.json').write_text(json.dumps(dict(rows=rows, heard=heard, best=best), ensure_ascii=False))


if __name__ == '__main__':
    cmd = sys.argv[1]
    only = sys.argv[3] if len(sys.argv) > 3 else ''
    if cmd == 'gen': gen(json.load(open(sys.argv[2], encoding='utf-8')), only)
    elif cmd == 'score': score()
    elif cmd == 'dress':
        pick = json.load(open(sys.argv[2], encoding='utf-8')); pick = {k: v for k, v in pick.items() if not only or k == only}
        for w, ids in pick.items(): gen_best(json.load(open('v/cast.json', encoding='utf-8')), w, ids)
        dressed(pick)
    elif cmd == 'pilot': pilot(json.load(open(sys.argv[2], encoding='utf-8')), only)
