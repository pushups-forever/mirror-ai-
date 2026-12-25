"""キャラクターの声（voice/）を作るスクリプト。index.html のセリフを変えたときに使う。

  pip install onnxruntime phonemizer espeakng-loader numpy soundfile
  モデル: https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX （Apache-2.0）
    onnx/model.onnx, tokenizer.json, voices/{af_heart,am_puck,bf_emma,bm_george}.bin を1つのフォルダに置く
  python tools/make_voices.py <モデルのフォルダ>       （node と ffmpeg も必要）

すでにある音声は作り直さず、使われなくなった音声は消す。
"""
import json, re, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path(sys.argv[1] if len(sys.argv) > 1 else "model")
VOICES = {  # キャラクター: (声, 話し方, 速さ)
    "bear": ("af_heart", "en-us", 0.90),
    "fox": ("am_puck", "en-us", 1.04),
    "cat": ("bf_emma", "en-gb", 0.94),
    "owl": ("bm_george", "en-gb", 0.90),
}
RATE, FPS = 24000, 15


def lines():
    js = re.search(r"/\* =+ キャラクター =+ \*/.*?function voiceLines.*?\n", (ROOT / "index.html").read_text("utf-8"), re.S).group(0)
    js += ";console.log(JSON.stringify(Object.fromEntries(Object.keys(CHARS).map(c=>[c,voiceLines(c)]))))"
    return json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)


def key(text):  # index.html の vkey と同じ計算（FNV-1a）
    h = 2166136261
    for c in text:
        h = ((h ^ ord(c)) * 16777619) & 0xFFFFFFFF
    return f"{h:08x}"


def init():
    global SESS, VOCAB, PHON
    import espeakng_loader, onnxruntime as ort
    from phonemizer.backend import EspeakBackend
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    o = ort.SessionOptions(); o.intra_op_num_threads = 1
    SESS = ort.InferenceSession(str(MODEL / "model.onnx"), o, providers=["CPUExecutionProvider"])
    VOCAB = json.loads((MODEL / "tokenizer.json").read_text("utf-8"))["model"]["vocab"]
    PHON = {l: EspeakBackend(l, preserve_punctuation=True, with_stress=True, tie="^") for l in ("en-us", "en-gb")}


def phonemes(text, lang):
    p = PHON[lang].phonemize([text.replace("’", "'")])[0].strip()
    for a, b in [("a^ɪ", "I"), ("a^ʊ", "W"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("ə^l", "ᵊl"), ("o^ʊ", "O"), ("ə^ʊ", "Q"),
                 ("e^ə", "ɛː"), ("i^ə", "iə"), ("ʊ^ə", "ʊə"), ("ɚ", "əɹ"), ("ɬ", "l"), ("ʔ", "t"), ("r", "ɹ"), ("x", "k"), ("ɐ", "ə")]:
        p = p.replace(a, b)
    if lang == "en-us":
        p = p.replace("ɜːɹ", "ɜɹ").replace("ɜː", "ɜɹ").replace("ɪə", "iə").replace("ː", "")
    return p.replace("^", "").replace("o", "ɔ")


def make(job):
    char, text = job
    voice, lang, speed = VOICES[char]
    out = ROOT / "voice" / char / f"{key(text)}.mp3"
    ids = [VOCAB[c] for c in phonemes(text, lang) if c in VOCAB]
    style = np.fromfile(MODEL / f"{voice}.bin", np.float32).reshape(-1, 1, 256)[len(ids)]
    wav = SESS.run(None, {"input_ids": np.array([[0, *ids, 0]], np.int64), "style": style, "speed": np.array([speed], np.float32)})[0].squeeze()
    loud = np.flatnonzero(np.abs(wav) > 0.003)  # 語頭の h や w が切れないよう、低めの音量から残す
    wav = wav[max(0, loud[0] - 1200): loud[-1] + 2900]
    wav = np.concatenate([wav, np.zeros(1200, np.float32)])
    level = np.sqrt(np.mean(wav[np.abs(wav) > 0.01] ** 2))
    wav = np.clip(wav * min(0.13 / level, 0.95 / np.abs(wav).max()), -1, 1)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "-", "-b:a", "48k", str(out)],
                   input=wav.astype(np.float32).tobytes(), check=True)
    n = RATE // FPS
    e = np.array([np.sqrt(np.mean(wav[i:i + n] ** 2)) for i in range(0, len(wav), n)])
    return char, key(text), "".join(str(int(x)) for x in np.clip(e / np.percentile(e, 92) * 9, 0, 9))


if __name__ == "__main__":
    idx = ROOT / "voice" / "index.json"
    old = json.loads(idx.read_text())["chars"] if idx.exists() else {}
    want = lines(); chars = {}; jobs = []
    for c, ls in want.items():
        (ROOT / "voice" / c).mkdir(parents=True, exist_ok=True)
        keep = {key(t) for t in ls}
        assert len(keep) == len(ls), "キーの重複"
        chars[c] = {k: v for k, v in old.get(c, {}).items() if k in keep and (ROOT / "voice" / c / f"{k}.mp3").exists()}
        for f in (ROOT / "voice" / c).glob("*.mp3"):
            if f.stem not in keep: f.unlink()
        jobs += [(c, t) for t in ls if key(t) not in chars[c]]
    with Pool(4, init) as p:
        for i, (c, k, env) in enumerate(p.imap_unordered(make, jobs, 4), 1):
            chars[c][k] = env
            if i % 40 == 0: print(i, "/", len(jobs), flush=True)
    idx.write_text(json.dumps({"fps": FPS, "chars": {c: dict(sorted(v.items())) for c, v in chars.items()}}, separators=(",", ":")))
    print("done", len(jobs))
