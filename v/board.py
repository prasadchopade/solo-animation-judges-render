# The audition board (point D). Each entry is one voice: its takes of every line, the machines' checks on each take, the best take of each
# line laid out with the same pauses for every voice, then dressed and heard again through a phone and in a noisy room.
# The machines only say what's broken (words, sounds, creak, laughs that aren't laughs). The user's ears decide.
#   python v/board.py refs <entry>     Kokoro sample clips, before any other engine is installed
#   python v/board.py gen <entry>      the takes            -> out/board/<entry>/takes/<unit>_t<k>.wav
#   python v/board.py check <entry>    checks and passage   -> out/board/<entry>/report.json, passage.wav, passage_dressed.wav
import sys, os, json, re
from pathlib import Path
import numpy as np, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SR = 24000; OUT = Path('out/board'); B = json.load(open(os.path.join(HERE, 'board.json'), encoding='utf-8')); U = B['units']
LAUGHS = ('Laughter', 'Baby laughter', 'Giggle', 'Snicker', 'Belly laugh', 'Chuckle, chortle')


def entry(name): return B['entries'][name]
def unit_list(e): return B[e['units']]
def said(u, eng): return U[u].get({'turbo': 'turbo', 'qwen': 'qtext', 'qwen_clone': 'ctext', 'kokoro': 'ktext'}.get(eng, 'text'), U[u]['text'])     # what the engine is given
def seed(e, k): return e['seeds'][k % len(e['seeds'])] if 'seeds' in e else 1000 * k + 7
def takes_for(e, u): return e.get('laugh_takes', e['takes']) if U[u].get('laugh') else e['takes']


def refs(name):
    e = entry(name); d = OUT / name / 'refs'; d.mkdir(parents=True, exist_ok=True)
    if 'ref' in e:
        from vlab import say
        r = e['ref']; y, _ = say({}, B['ref_text'], r['voice'], r['lang'], r['speed']); y = np.asarray(y, np.float32); sf.write(d / 'ref.wav', y / np.abs(y).max() * .8, SR); print(name, 'ref', r['voice'], round(len(y) / SR, 1), 's', flush=True)


def save(name, u, k, y, sr, extra=None):
    d = OUT / name / 'takes'; d.mkdir(parents=True, exist_ok=True); p = d / f'{u}_t{k}.wav'; sf.write(p, y, sr)
    m = dict(unit=u, who=U[u]['who'] if u in U else 'narrator', take=k, said=extra.get('said') if extra else None, secs=round(len(y) / sr, 2)); m.update(extra or {}); p.with_suffix('.json').write_text(json.dumps(m, ensure_ascii=False), encoding='utf-8'); print(name, u, k, m['secs'], 's', flush=True)


def gen(name):
    import time
    e = entry(name); eng = e['engine']
    if eng == 'kokoro':
        from vlab import say
        pipes = {}
        for u in unit_list(e):
            for k in range(takes_for(e, u)):
                v = e.get('voices', {}).get(U[u]['who'], dict(voice=e.get('voice'), lang=e.get('lang'), speed=1.0)); base = U[u].get('speed', v.get('speed', 1.0))
                sp = float(np.clip(base * (1.0, .975, 1.025, .99)[k % 4], .96, 1.04)) if U[u]['who'] == 'narrator' else round(base * (1.0, .97, 1.03, 1.0)[k % 4], 3)
                y, w = say(pipes, said(u, eng), v['voice'], v['lang'], round(sp, 3))
                save(name, u, k, np.asarray(y, np.float32), SR, dict(said=said(u, eng), speed=round(sp, 3), engine='kokoro', voice=v['voice'], lang=v['lang']))
    elif eng == 'turbo':
        import torch
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        torch.set_num_threads(os.cpu_count() or 4); m = ChatterboxTurboTTS.from_pretrained(device='cpu')
        for u in unit_list(e):
            ref = str(OUT / name / 'refs' / 'ref.wav') if 'ref' in e else str(OUT / e['refs_from'] / 'refs' / f"{U[u]['who']}.wav")
            for k in range(takes_for(e, u)):
                torch.manual_seed(1000 * k + 7); t = time.time(); w = m.generate(said(u, eng), audio_prompt_path=ref)
                save(name, u, k, w.squeeze(0).cpu().numpy().astype(np.float32), m.sr, dict(said=said(u, eng), engine='turbo', ref=ref, gen=round(time.time() - t, 1)))
    elif eng == 'qwen_clone':
        import torch
        from qwen_tts import Qwen3TTSModel
        torch.set_num_threads(os.cpu_count() or 4); m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32, attn_implementation="sdpa")
        ys = [];
        for p in e['clone_ref']['audio']: y, sr0 = sf.read(os.path.join(HERE, p), dtype='float32'); ys += [y, np.zeros(int(.3 * sr0), np.float32)]
        prompt = m.create_voice_clone_prompt(ref_audio=(np.concatenate(ys), sr0), ref_text=e['clone_ref']['text'])
        for u in unit_list(e):
            for k in range(takes_for(e, u)):
                torch.manual_seed(1000 * k + 7); t = time.time(); wavs, sr = m.generate_voice_clone(text=said(u, eng), language="English", voice_clone_prompt=prompt)
                save(name, u, k, np.asarray(wavs[0], np.float32), sr, dict(said=said(u, eng), engine='qwen_clone', gen=round(time.time() - t, 1)))
    elif eng == 'qwen':
        import torch
        from qwen_tts import Qwen3TTSModel
        torch.set_num_threads(os.cpu_count() or 4); m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32, attn_implementation="sdpa")
        def q(text, how, k): torch.manual_seed(seed(e, k)); wavs, sr = m.generate_voice_design(text=text, language="English", instruct=how); return np.asarray(wavs[0], np.float32), sr
        for who in e.get('design_refs', []):                                  # a sample clip in the described voice, for Chatterbox to copy
            d = OUT / name / 'refs'; d.mkdir(parents=True, exist_ok=True); y, sr = q(B['ref_text'], B['desc'][who] + " Reading aloud to a friend, warm and amused.", 0); sf.write(d / f'{who}.wav', y, sr); print(name, 'designed ref', who, flush=True)
        if e.get('who') == 'narrator':                                         # the narrator's whole part in one go, so it stays one voice
            text = ' ... '.join(U[u]['text'] for u in unit_list(e))
            for k in range(e['takes']): t = time.time(); y, sr = q(text, B['desc']['narrator'] + " " + B['qwen_passage_how'], k); save(name, 'passage', k, y, sr, dict(said=text, engine='qwen', gen=round(time.time() - t, 1)))
        else:
            for u in unit_list(e):
                for k in range(takes_for(e, u)):
                    t = time.time(); y, sr = q(said(u, eng), B['desc'][U[u]['who']] + " " + U[u]['how'], k); save(name, u, k, y, sr, dict(said=said(u, eng), engine='qwen', gen=round(time.time() - t, 1)))


def tools():
    import librosa
    from vlab import ears, phones
    from laugh import ast
    T = dict(e1=None, e2=None, pc=None, ast=ast(), mos=None, emb=None)
    T['e1'], T['e2'] = ears(); T['pc'] = phones()
    try:
        import torch; T['mos'] = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True, skip_validation=True).eval()
    except Exception as x: print('no naturalness score:', x, flush=True)
    try:
        from vlab import emb; T['emb'] = emb()
    except Exception as x: print('no likeness score:', x, flush=True)
    return T


def heard_words(model, y16):
    segs, _ = model.transcribe(np.concatenate([np.zeros(4800, np.float32), y16, np.zeros(8000, np.float32)]), beam_size=5, language='en', condition_on_previous_text=False, word_timestamps=True)
    ws = [w for s in segs for w in (s.words or [])]; return ' '.join(w.word.strip() for w in ws), [(w.start - .3, w.end - .3, w.word.strip()) for w in ws]


def laugh_score(T, y24, ws):
    """The laugh classifier on the whole take and on its biggest stretch without words (where a laugh should be)."""
    whole = T['ast'](y24); best = dict(whole=whole['laugh'], top=whole['top'])
    edges = [0.0] + [x for a, b, _ in ws for x in (a, b)] + [len(y24) / SR]; gaps = [(edges[i + 1] - edges[i], edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2)]
    g, a, b = max(gaps) if gaps else (0, 0, 0)
    if g > .25: z = T['ast'](y24[int(max(0, a - .05) * SR):int((b + .05) * SR)]); best.update(gap=[round(a, 2), round(b, 2)], gap_laugh=z['laugh'], gap_top=z['top'])
    best['laugh'] = max(best['whole'], best.get('gap_laugh', 0)); best['passed'] = best['laugh'] >= .3; return best


def pace(ws):
    """Words per second in each second of speech: the slowest and fastest should differ by at least a third."""
    if len(ws) < 4: return None
    t0, t1 = ws[0][0], ws[-1][1]; n = [sum(1 for a, _, _ in ws if s <= a < s + 1) for s in np.arange(t0, t1 - .5, 1.0)]; n = [x for x in n if x > 0]
    return round(max(n) / min(n), 2) if len(n) > 2 else None


def check(name):
    import librosa, torch
    from vlab import werr, damage, listen, pink
    import dress as DR
    from scipy import signal
    e = entry(name); T = tools(); rows = []; d = OUT / name; ref = d / 'refs' / 'ref.wav'
    L = e.get('lang') or (e.get('ref') or {}).get('lang') or ('a' if e.get('who') == 'narrator' else 'b')       # which accent the sound check expects
    ref_e = None
    if T['emb'] and ref.exists(): r, sr = sf.read(ref, dtype='float32'); ref_e = T['emb'](librosa.resample(r, orig_sr=sr, target_sr=16000).astype(np.float32))
    for p in sorted((d / 'takes').glob('*.wav')):
        meta = json.loads(p.with_suffix('.json').read_text(encoding='utf-8')); u = meta['unit']; y, sr = sf.read(p, dtype='float32'); y24 = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y; y16 = librosa.resample(y24, orig_sr=SR, target_sr=16000).astype(np.float32)
        text = ' '.join(U[x]['text'] for x in unit_list(e)) if u == 'passage' else U[u]['text']; h, ws = heard_words(T['e1'], y16); r = dict(meta, heard=h)
        if u == 'passage' or U[u].get('words', True): r['err'], r['words'] = werr(text, h); r['flags'], r['per'] = T['pc'](y16, text, L)
        else: r['err'], r['words'], r['flags'], r['per'] = 0, 0, [], 0
        cr, f0, st, end, cen = damage(y24.astype(np.float64), SR); r.update(creak=round(cr, 1), f0=round(f0), range=round(st, 1), pace=pace(ws))
        if T['mos']:
            with torch.no_grad(): r['mos'] = round(float(T['mos'](torch.from_numpy(y16)[None], 16000).item()), 2)
        if ref_e is not None: r['like'] = round(float(T['emb'](y16) @ ref_e), 3)
        if u == 'passage' or U[u].get('laugh'): r['laugh'] = laugh_score(T, y24, ws)
        if e.get('all_ears'):
            import dress as DR
            from scipy import signal
            from vlab import pink
            dd = DR.dress(e.get('who', 'narrator'), librosa.resample(y24, orig_sr=SR, target_sr=48000).astype(float), seed=3, extras=False); x16 = librosa.resample(dd.mean(1), orig_sr=48000, target_sr=16000).astype(np.float32); six = []
            for cond in ('clean', 'phone', 'room'):
                if cond == 'phone': z = signal.sosfilt(signal.butter(4, [300, 7000], 'band', fs=16000, output='sos'), x16); z = (np.tanh(z / (np.abs(z).max() + 1e-9) * 2) * .5).astype(np.float32)
                elif cond == 'room': pn = pink(len(x16)); a = np.sqrt(np.mean(x16[np.abs(x16) > np.abs(x16).max() * .05] ** 2)); z = (x16 + pn * a * 10 ** (-12 / 20) / np.sqrt(np.mean(pn ** 2))).astype(np.float32)
                else: z = x16
                zp = np.concatenate([np.zeros(4800, np.float32), z, np.zeros(8000, np.float32)])
                for nm, m in (('small', T['e1']), ('large', T['e2'])): h = listen(m, zp); six.append(dict(cond=cond, ear=nm, heard=h, err=werr(text, h)[0]))
            r['six'] = six; r['six_ok'] = sum(1 for x in six if x['err'] == 0)
        rows.append(r); print(name, u, meta['take'], 'err', r['err'], '/', r['words'], 'creak', r['creak'], 'range', r['range'], 'mos', r.get('mos'), 'like', r.get('like'), 'laugh', (r.get('laugh') or {}).get('laugh'), '|', h, flush=True)
    # the best take of each line: words first, then sounds, then creak, then naturalness. A laugh line keeps a take the classifier heard laughing, if there is one.
    best = {}
    for u in sorted(set(r['unit'] for r in rows)):
        R = [r for r in rows if r['unit'] == u]; key = lambda r: (r['err'], len(r['flags']), r['creak'] > 3, -(r.get('mos') or 0))
        lau = [r for r in R if (r.get('laugh') or {}).get('passed')]; best[u] = dict(min(lau or R, key=key), laugh_passed=bool(lau))
    order = ['passage'] if 'passage' in best else [u for u in unit_list(e) if u in best]; parts = []
    for u in order:
        y, sr = sf.read(d / 'takes' / f"{u}_t{best[u]['take']}.wav", dtype='float32'); y = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
        on = np.flatnonzero(np.abs(y) > np.abs(y).max() * .01); y = y[max(0, on[0] - 240):on[-1] + 480] if len(on) else y
        parts += [y / (np.abs(y).max() + 1e-9) * .7, np.zeros(int((0 if u == 'passage' else U[u].get('gap', .4)) * SR), np.float32)]
    pas = np.concatenate([np.zeros(int(.3 * SR), np.float32)] + parts); sf.write(d / 'passage.wav', pas, SR)
    who = e.get('who') or 'cast'; y48 = librosa.resample(pas, orig_sr=SR, target_sr=48000).astype(float)
    if who == 'judges':
        segs = []
        for u in order:
            y, sr = sf.read(d / 'takes' / f"{u}_t{best[u]['take']}.wav", dtype='float32'); y = librosa.resample(y, orig_sr=sr, target_sr=48000).astype(float); segs += [DR.dress(U[u]['who'], y / (np.abs(y).max() + 1e-9) * .7, seed=3, extras=False), np.zeros((int(.3 * 48000), 2))]
        dr = np.concatenate(segs)
    else: dr = DR.dress('narrator' if who == 'narrator' else 'frank', y48, seed=3, extras=False)
    dr = dr / max(1.0, np.abs(dr).max() / .89); sf.write(d / 'passage_dressed.wav', dr, 48000, subtype='PCM_16')
    x16 = librosa.resample(dr.mean(1), orig_sr=48000, target_sr=16000).astype(np.float32); words_ref = ' '.join(U[u]['text'] for u in unit_list(e) if U[u].get('words', True)); ears = []
    for cond in ('clean', 'phone', 'room'):
        if cond == 'phone': z = signal.sosfilt(signal.butter(4, [300, 7000], 'band', fs=16000, output='sos'), x16); z = (np.tanh(z / (np.abs(z).max() + 1e-9) * 2) * .5).astype(np.float32)
        elif cond == 'room': pn = pink(len(x16)); a = np.sqrt(np.mean(x16[np.abs(x16) > np.abs(x16).max() * .05] ** 2)); z = (x16 + pn * a * 10 ** (-12 / 20) / np.sqrt(np.mean(pn ** 2))).astype(np.float32)
        else: z = x16
        for nm, m in (('small', T['e1']), ('large', T['e2'])): h = listen(m, z); er, n = werr(words_ref, h); ears.append(dict(cond=cond, ear=nm, err=er, words=n, heard=h)); print(name, 'dressed', cond, nm, er, '/', n, flush=True)
    p16 = librosa.resample(pas, orig_sr=SR, target_sr=16000).astype(np.float32); _, ws = heard_words(T['e1'], p16); cr, f0, st, _, _ = damage(pas.astype(np.float64), SR)
    summary = dict(entry=name, engine=e['engine'], secs=round(len(pas) / SR, 1), pace=pace(ws), range=round(st, 1), creak=round(cr, 1), ears=ears,
                   best={u: dict(take=b['take'], err=b['err'], creak=b['creak'], mos=b.get('mos'), like=b.get('like'), laugh=(b.get('laugh') or {}).get('laugh'), laugh_passed=b['laugh_passed'], heard=b['heard']) for u, b in best.items()})
    json.dump(dict(summary=summary, rows=rows), open(d / 'report.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(json.dumps(summary, indent=1, ensure_ascii=False)[:3000], flush=True)


if __name__ == '__main__':
    {'refs': refs, 'gen': gen, 'check': check}[sys.argv[1]](sys.argv[2])
