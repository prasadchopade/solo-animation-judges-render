# Qwen3-TTS 1.7B VoiceDesign on a plain CPU machine: a voice described in words (nobody's real voice), told how to say each line,
# laughs included. How long a line takes, whether the words come out right, and whether its laughs are heard as laughter.
#   python v/probe_qwen.py      -> out/probe/qwen/<who>_<line>_t<k>.wav, out/probe/qwen/probe.json
# A guard stops making lines after 20 minutes, so a slow machine can't eat the budget.
import sys, os, json, time
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = Path('out/probe/qwen'); TAKES = 1; GUARD = 20 * 60
VOICE = {
    'narrator': "A woman in her thirties with a warm, low, friendly voice, talking quietly to one friend sitting next to her in a dark cinema. Natural and unhurried, never like an announcer.",
    'grandma': "A tiny English grandmother in her eighties: a light, slightly thin and breathy old voice, warm, mischievous and very pleased with herself.",
}
LINES = [   # who, id, text, how to say it
    ('grandma', 'tuesday', "Ha ha ha! It's Tuesday, dear.", "She is laughing for real, breathless with delight, and still laughing as she speaks."),
    ('narrator', 'hook', "Every Friday, this grandma robs the same bank. With a banana.", "She is trying not to laugh; a small giggle escapes just before 'With a banana', and she says those words through a smile."),
    ('grandma', 'stick', "Stick 'em up, dear. Is that rude?", "Grand and theatrical on the first sentence, then she giggles behind her hand and asks the question sweetly."),
    ('narrator', 'rude', "She won't start hers without him. That'd be rude.", "Very plain and gentle, slow, no smile."),
    ('grandma', 'rather', "I'd rather rob a bank.", "A proud little sniff first, chin up, teasing."),
    ('narrator', 'hook_haha', "Every Friday, this grandma robs the same bank. Ha! With a banana.", "Amused, trying to keep a straight face, then a little laugh breaks out."),
]


def run():
    import torch
    from qwen_tts import Qwen3TTSModel
    torch.set_num_threads(os.cpu_count() or 4); t0 = time.time()
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32, attn_implementation="sdpa"); load = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True); rows = []; start = time.time()
    for who, lid, text, how in LINES:
        for k in range(TAKES):
            if time.time() - start > GUARD: print('guard: stopping, 20 minutes spent', flush=True); break
            torch.manual_seed(1000 * k + 7); t = time.time()
            wavs, sr = m.generate_voice_design(text=text, language="English", instruct=VOICE[who] + " " + how); g = time.time() - t
            y = np.asarray(wavs[0], np.float32); p = OUT / f'{who}_{lid}_t{k}.wav'; sf.write(p, y, sr)
            rows.append(dict(who=who, line=lid, text=text, how=how, take=k, file=p.name, secs=round(len(y) / sr, 2), gen=round(g, 1), rtf=round(g / max(.1, len(y) / sr), 2), sr=sr)); print(rows[-1], flush=True)
            json.dump(dict(engine='qwen', load=round(load, 1), threads=torch.get_num_threads(), rows=rows), open(OUT / 'probe.json', 'w'), indent=1)
    from probe_cb import listen
    listen('qwen')


if __name__ == '__main__':
    run()
