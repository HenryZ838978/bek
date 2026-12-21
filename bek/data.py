"""Bek v0 训练数据：Easy-Turn 训练集（wenet tar 分片，中文 4 类）+ smart-turn v3.1/v3.2（多语，二类）。

设计要点
- 类别流：每个类别一个无限循环的分片流，按权重抽样，保证 backchannel / wait 这类小类也有足够样本。
- 尾部静音：所有类别统一随机补 0–2s 低噪静音 —— eot-bench 的决策点在停顿结束处，
  且各类同分布，逼模型看内容/韵律而不是看静音长度。
- 电话信道：50% 概率走 8k G.711；30% 概率加噪声。
- 输出：16k float32 波形 + 类别 id。fbank 在 collate（worker 进程）里算。
"""
from __future__ import annotations

import glob
import io
import os
import random
import sys
import tarfile

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import IterableDataset, get_worker_info

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
from common import TelephonyChannel  # noqa: E402

ROOT = "/cache/zhangjing/voiceagent"
CLASSES = ["complete", "incomplete", "backchannel", "wait"]   # 0..3
EOT_CLASSES = (0, 3)                                          # complete / wait 视为让出发言权
SR = 16000
MAX_S = 8.0


# ---------------------------------------------------------------- 源

def easyturn_shards(split_ratio: float = 0.98, train: bool = True) -> dict[int, list[str]]:
    """按类别收集分片；每类末尾 2% 分片留作验证。"""
    base = f"{ROOT}/data/Easy-Turn-Trainset/shards"
    out: dict[int, list[str]] = {i: [] for i in range(len(CLASSES))}
    for sub in sorted(os.listdir(base)):
        if not os.path.isdir(f"{base}/{sub}"):
            continue
        cls = sub.split("_")[0]
        if cls not in CLASSES:
            continue
        files = sorted(glob.glob(f"{base}/{sub}/**/*.tar", recursive=True))
        k = max(1, int(len(files) * split_ratio)) if len(files) > 1 else len(files)
        out[CLASSES.index(cls)] += files[:k] if train else files[k:]
    return out


def iter_tar(path: str):
    """wenet 分片：同前缀的 .wav / .txt 成组。产出 (wav_bytes, txt)。"""
    try:
        with tarfile.open(path, "r") as tf:
            cur, item = None, {}
            for m in tf:
                if not m.isfile():
                    continue
                stem, ext = m.name.rsplit(".", 1)
                if cur is not None and stem != cur:
                    if "wav" in item:
                        yield item["wav"], item.get("txt", "")
                    item = {}
                cur = stem
                if ext in ("wav", "txt"):
                    data = tf.extractfile(m).read()
                    item[ext] = data if ext == "wav" else data.decode("utf8", "ignore")
            if "wav" in item:
                yield item["wav"], item.get("txt", "")
    except (tarfile.TarError, OSError):
        return


def smartturn_items(train: bool = True):
    """smart-turn v3.1+v3.2：endpoint_bool True→complete，False→incomplete。按 id 哈希留 2% 验证。"""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(f"{ROOT}/data/smart-turn-v3.1-test/data/*.parquet")) + \
        sorted(glob.glob(f"{ROOT}/data/smart-turn-v3.2-test/data/*.parquet"))
    return files


def iter_smartturn(files: list[str], train: bool):
    import pyarrow.parquet as pq

    for f in files:
        t = pq.read_table(f, columns=["audio", "id", "endpoint_bool"])
        for a, i, e in zip(t.column("audio").to_pylist(), t.column("id").to_pylist(),
                           t.column("endpoint_bool").to_pylist()):
            held = (hash(i) % 50 == 0)
            if held == train:
                continue
            yield a["bytes"], (0 if e else 1)


# ---------------------------------------------------------------- 增强

def decode(wav_bytes: bytes) -> np.ndarray | None:
    try:
        x, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    except Exception:
        return None
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype(np.float32)


class Augment:
    def __init__(self, seed: int, p_phone: float = 0.5, p_noise: float = 0.3, max_tail: float = 2.0):
        self.rng = random.Random(seed)
        self.np = np.random.default_rng(seed)
        self.p_phone, self.p_noise, self.max_tail = p_phone, p_noise, max_tail
        self.phone = TelephonyChannel(narrowband=True)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        r, g = self.rng, self.np
        x = x * (10 ** (r.uniform(-6, 6) / 20))
        tail = int(r.uniform(0.0, self.max_tail) * SR)
        if tail:
            x = np.concatenate([x, g.normal(0, 1e-4, tail).astype(np.float32)])
        if r.random() < self.p_noise:
            snr = r.uniform(5, 25)
            n = g.normal(0, 1, len(x)).astype(np.float32)
            if r.random() < 0.5:                        # 粉噪
                n = np.cumsum(n); n = n - np.convolve(n, np.ones(64) / 64, mode="same")
            sp = float(np.mean(x ** 2)) + 1e-10
            x = x + n * np.sqrt(sp / (10 ** (snr / 10)) / (float(np.mean(n ** 2)) + 1e-10))
        if r.random() < self.p_phone:
            self.phone.law = "mulaw" if r.random() < 0.5 else "alaw"
            x = self.phone(x, SR)
        x = x[-int(MAX_S * SR):]
        peak = float(np.max(np.abs(x))) if len(x) else 1.0
        if peak > 1.0:
            x = x / peak
        return x.astype(np.float32)


# ---------------------------------------------------------------- 数据集

class BekTrainSet(IterableDataset):
    """按类别权重抽样的无限流。weights: easy-turn 四类 + smart-turn 的权重。"""

    def __init__(self, weights=(0.30, 0.30, 0.10, 0.10, 0.20), seed: int = 0, rank: int = 0, world: int = 1):
        self.weights = weights
        self.seed, self.rank, self.world = seed, rank, world
        self.shards = easyturn_shards(train=True)
        self.st_files = smartturn_items(train=True)

    def _stream_tar(self, files: list[str], rng: random.Random):
        while True:
            files = files[:]
            rng.shuffle(files)
            for f in files:
                for wav, _ in iter_tar(f):
                    yield wav

    def _stream_st(self, files: list[str], rng: random.Random):
        while True:
            files = files[:]
            rng.shuffle(files)
            for item in iter_smartturn(files, train=True):
                yield item

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        gid, gn = self.rank * nw + wid, self.world * nw
        rng = random.Random(self.seed * 1000 + gid)
        aug = Augment(self.seed * 1000 + gid)
        streams = []
        for c in range(len(CLASSES)):
            fs = self.shards[c][gid::gn] or self.shards[c]
            streams.append(self._stream_tar(fs, rng) if fs else None)
        st_files = self.st_files[gid::gn] or self.st_files
        st = self._stream_st(st_files, rng)
        idx = list(range(len(CLASSES) + 1))
        while True:
            k = rng.choices(idx, weights=self.weights)[0]
            if k < len(CLASSES):
                if streams[k] is None:
                    continue
                wav, label = next(streams[k]), k
            else:
                wav, label = next(st)
            x = decode(wav)
            if x is None or len(x) < int(0.2 * SR):
                continue
            yield aug(x), label


class BekValSet(torch.utils.data.Dataset):
    """Easy-Turn testset（中文 4 类）+ smart-turn 留出 2%。不加增强、不补静音以外的东西（补固定 0.5s 尾静音）。"""

    def __init__(self, max_per_class: int = 400):
        items = []
        base = f"{ROOT}/data/Easy-Turn-Testset/testset"
        for cls in CLASSES:
            ws = sorted(glob.glob(f"{base}/{cls}/**/*.wav", recursive=True))[:max_per_class]
            items += [("file", w, CLASSES.index(cls)) for w in ws]
        st = list(iter_smartturn(smartturn_items(), train=False))[:800]
        items += [("bytes", b, lab) for b, lab in st]
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        kind, src, lab = self.items[i]
        if kind == "file":
            try:
                x = decode(open(src, "rb").read())
            except OSError:
                x = None
        else:
            x = decode(src)
        if x is None or len(x) < 1600:
            x = np.zeros(SR, np.float32); lab = -1          # 坏文件：标 -1，评测时跳过
        x = np.concatenate([x, np.zeros(int(0.5 * SR), np.float32)])[-int(MAX_S * SR):]
        return x.astype(np.float32), lab


# ---------------------------------------------------------------- collate：fbank 在 worker 里算

_FE = None


def frontend():
    global _FE
    if _FE is None:
        from funasr.frontends.wav_frontend import WavFrontend
        _FE = WavFrontend(cmvn_file=f"{ROOT}/models/SenseVoiceSmall/am.mvn", fs=16000, window="hamming",
                          n_mels=80, frame_length=25, frame_shift=10, lfr_m=7, lfr_n=6)
    return _FE


def collate(batch):
    from funasr.utils.load_utils import extract_fbank

    batch = [b for b in batch if b[1] >= 0] or batch[:1]
    wavs = [torch.from_numpy(x) for x, _ in batch]
    labels = torch.tensor([y for _, y in batch], dtype=torch.long)
    feats, flen = extract_fbank(wavs, data_type="sound", frontend=frontend())
    return feats, flen, labels
