# Chatterbox Turbo and Nano on a plain CPU machine (no graphics card): how long a line takes, whether the words come out right,
# and whether its laughs are heard as laughter. The voices are ours: each is copied from a clip Kokoro made, never the engine's own.
#   python v/probe_cb.py refs          -> out/probe/refs/<who>.wav         (Kokoro; run before Chatterbox is installed)
#   python v/probe_cb.py turbo|nano    -> out/probe/<engine>/<who>_<line>_t<k>.wav, out/probe/<engine>/probe.json
import sys, os, json, time, re
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SR = 24000; OUT = Path('out/probe'); TAKES = 2
REF_TEXT = ("I walked home the long way today, past the bakery and the little park by the river. "
            "The bread was still warm, so I bought two loaves, and I ate the end of one before I got to the gate.")
VOICES = {'narrator': ('af_heart', 'a', 1.0), 'grandma': ('bf_emma,af_nicole', 'b', .96)}   # the grandma's is a stand-in until point D
LINES = {
    'narrator': [('hook_chuckle', 'Every Friday, this grandma robs the same bank. [chuckle] With a banana.'),
                 ('hook_laugh', 'Every Friday, this grandma robs the same bank. [laugh] With a banana.'),
                 ('rude', "She won't start hers without him. That'd be rude.")],
    'grandma': [('stick', "Stick 'em up, dear. [chuckle] Is that rude?"),
                ('tuesday', "[laugh] It's Tuesday, dear."),
                ('rather', "I'd rather rob a bank.")],
}


def refs():
    from vlab import say
    pipes = {}; d = OUT / 'refs'; d.mkdir(parents=True, exist_ok=True)
    for who, (voice, lang, speed) in VOICES.items():
        y, _ = say(pipes, REF_TEXT, voice, lang, speed); y = np.asarray(y, np.float32); sf.write(d / f'{who}.wav', y / np.abs(y).max() * .8, SR); print(who, round(len(y) / SR, 1), 's')


def words(s): return re.findall(r"[a-z0-9']+", re.sub(r'\[[^\]]*\]', ' ', s.lower()))


def errors(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def run(engine):
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    t0 = time.time(); m = ChatterboxTurboTTS.from_pretrained(device='cpu', nano=True) if engine == 'nano' else ChatterboxTurboTTS.from_pretrained(device='cpu'); load = time.time() - t0
    d = OUT / engine; d.mkdir(parents=True, exist_ok=True); rows = []
    for who, lines in LINES.items():
        ref = str(OUT / 'refs' / f'{who}.wav')
        for lid, text in lines:
            for k in range(TAKES):
                torch.manual_seed(1000 * k + 7); t = time.time(); wav = m.generate(text, audio_prompt_path=ref); g = time.time() - t
                y = wav.squeeze(0).cpu().numpy().astype(np.float32); sr = m.sr; p = d / f'{who}_{lid}_t{k}.wav'; sf.write(p, y, sr)
                rows.append(dict(who=who, line=lid, text=text, take=k, file=p.name, secs=round(len(y) / sr, 2), gen=round(g, 1), rtf=round(g / max(.1, len(y) / sr), 2), sr=sr)); print(rows[-1], flush=True)
    json.dump(dict(engine=engine, load=round(load, 1), threads=torch.get_num_threads(), rows=rows), open(d / 'probe.json', 'w'), indent=1)
    listen(engine)


def listen(engine):
    """Words through Whisper; laughs through AST, on the whole clip and on the biggest gap between words (where a tag should be)."""
    import librosa
    from faster_whisper import WhisperModel
    from laugh import ast
    d = OUT / engine; j = json.load(open(d / 'probe.json')); ear = ast(); w = WhisperModel('small.en', device='cpu', compute_type='int8')
    for r in j['rows']:
        y, _ = librosa.load(d / r['file'], sr=SR); segs, _ = w.transcribe(str(d / r['file']), language='en', word_timestamps=True, beam_size=5)
        ws = [x for s in segs for x in (s.words or [])]; heard = ' '.join(x.word.strip() for x in ws)
        r['heard'] = heard; r['errors'] = errors(words(r['text']), words(heard)); r['n_words'] = len(words(r['text']))
        whole = ear(y); r['laugh_whole'] = whole['laugh']; r['top_whole'] = whole['top']
        gaps = [(ws[i + 1].start - ws[i].end, ws[i].end, ws[i + 1].start) for i in range(len(ws) - 1)]
        if ws: gaps += [(ws[0].start, 0.0, ws[0].start)]
        if gaps:
            g, a, b = max(gaps); r['gap'] = [round(a, 2), round(b, 2)]
            if g > .25: z = y[int(max(0, a - .05) * SR):int((b + .05) * SR)]; e = ear(z); r['laugh_gap'] = e['laugh']; r['top_gap'] = e['top']
        print(engine, r['who'], r['line'], r['take'], f"{r['gen']}s for {r['secs']}s (x{r['rtf']})", 'err', r['errors'], '/', r['n_words'], 'laugh', r.get('laugh_gap'), r.get('top_gap'), '|', heard, flush=True)
    json.dump(j, open(d / 'probe.json', 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv[1]
    refs() if a == 'refs' else run(a)
