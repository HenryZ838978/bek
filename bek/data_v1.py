"""Bek v1.1 训练数据（v1 = 仅 perit，v1.1 扩三个来源）：
  1. perit-duplex-support-en（45 通双轨客服，8 说话人）
  2. duplex-cue（80 通双轨自然对话，事件表 eval/duplexcue_events.jsonl）
  3. Easy-Turn 剪片池（data/easyturn_16k，真实+合成说话人大池 → 修 FD-Bench 说话人域失配）

样本 = 6.0s 定长窗口（user 流 + agent 流同轴）+ 93 帧标签（31 chunk × 3 帧）。
- user 流 = 某一个声道，加增益/噪声/电话信道，60% 概率混入 agent 的延迟衰减回声
  （训练「回声不许触发」）。
- agent 流 = 对方声道 / 循环 TTS / 静音（干净，独立随机增益，模拟 TTS 参考信号）。
- 左右声道各当一次 user → 数据 ×2。
标签（只认用户声道上的事件——v1 不过滤声道，一半正标签贴在静音流上，v1.1 修复）：
  0 quiet / 1 backchannel / 2 interrupt / 3 speech（安静中开口）。
"""
from __future__ import annotations

import glob
import io
import json
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import IterableDataset, get_worker_info

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v1 import CHUNK_SAMPLES, FRAME_CENTERS_MS, FRAMES_PER_CHUNK  # noqa: E402

ROOT = "/cache/zhangjing/voiceagent"
SR = 16000
WIN_S = 6.0
WIN = int(WIN_S * SR)
ENROLL_S = 4.0                                    # v1.11 注册音频定长（截/补）
ENROLL_N = int(ENROLL_S * SR)
N_CHUNK = WIN // CHUNK_SAMPLES                    # 31
T_TOTAL = N_CHUNK * FRAMES_PER_CHUNK              # 93
CLASSES = ["quiet", "backchannel", "interrupt", "speech"]
LABEL_OF = {"backchannel": 1, "interruption": 2, "turn_start": 3}
VAL_FOLD = 5                                      # 文件名哈希 %5==0 为验证
# 旁人孪生额外配比（默认 0 = v1.8 的 3%；v1.9b 消融设 0.06 → 9%）
_BYSTANDER_EXTRA = float(os.environ.get("BEK_BYSTANDER_EXTRA", "0"))
_DURS = None


def load_file_events() -> dict[str, list[dict]]:
    evs: dict[str, list[dict]] = {}
    for l in open(f"{ROOT}/eval/results/perit_events.jsonl"):
        e = json.loads(l)
        e["src"] = "perit"
        evs.setdefault(e["file"], []).append(e)
    for l in open(f"{ROOT}/eval/results/duplexcue_events.jsonl"):
        e = json.loads(l)
        e["src"] = "duplexcue"
        evs.setdefault(e["file"], []).append(e)
    return evs


def audio_paths(name: str, src: str, ch: str) -> str:
    """ch: 'L'/'R'（perit）或 '0'/'1'（duplex-cue）→ 16k 分轨路径。"""
    if src == "perit":
        stem = name.rsplit(".", 1)[0]
        return f"{ROOT}/data/perit-duplex-support-en/16k/{stem}.{ch}.wav"
    return f"{ROOT}/data/duplex-cue/16k/{name}.{ch}.wav"


def other_ch(name: str, src: str, ch: str) -> str:
    if src == "perit":
        return "R" if ch == "L" else "L"
    return "1" if ch == "0" else "0"


def ev_channel(src: str, uch: str) -> str:
    """用户声道号 → 事件表 channel 字段值（perit 用 left/right，duplex-cue 用 0/1）。"""
    return {"L": "left", "R": "right"}[uch] if src == "perit" else uch


def user_ch(src: str, ch: str) -> str:
    """事件表 channel 字段值 → 用户声道号。"""
    return {"left": "L", "right": "R"}[ch] if src == "perit" else ch


def decode_channel(path: str, ch: int) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] < 2:
        x = np.stack([x[:, 0], x[:, 0]], 1)
    if sr != SR:
        import librosa
        x = librosa.resample(x.T, orig_sr=sr, target_sr=SR, axis=1).T.astype(np.float32)
    return x[:, ch].copy()


def read_channel_slice(path: str, start: int, frames: int) -> np.ndarray:
    """从 16k 预转分轨随机切片（无全文件解码）。"""
    import contextlib
    with contextlib.closing(sf.SoundFile(path)) as f:
        f.seek(start)
        x = f.read(frames, dtype="float32", always_2d=False)
    if len(x) < frames:
        x = np.pad(x, (0, frames - len(x)))
    return x.astype(np.float32)


class Augment:
    """user 流：增益/噪声/电话；agent 流：仅增益。回声在样本组装时混。"""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.np = np.random.default_rng(seed)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
        from common import TelephonyChannel
        self.phone = TelephonyChannel(narrowband=True)

    def gain(self, x: np.ndarray, lo=-10, hi=10):
        return x * (10 ** (self.rng.uniform(lo, hi) / 20))

    def user(self, x: np.ndarray, gain: bool = True) -> np.ndarray:
        r, g = self.rng, self.np
        if gain:
            x = self.gain(x)
        if r.random() < 0.3:
            snr = r.uniform(5, 25)
            n = g.normal(0, 1, len(x)).astype(np.float32)
            if r.random() < 0.5:
                n = np.cumsum(n)
                n = n - np.convolve(n, np.ones(64) / 64, mode="same")
            sp = float(np.mean(x ** 2)) + 1e-10
            x = x + n * np.sqrt(sp / (10 ** (snr / 10)) / (float(np.mean(n ** 2)) + 1e-10))
        if r.random() < 0.5:
            self.phone.law = "mulaw" if r.random() < 0.5 else "alaw"
            x = self.phone(x, SR)
        peak = float(np.max(np.abs(x))) if len(x) else 1.0
        return (x / peak * 0.99).astype(np.float32) if peak > 1.0 else x.astype(np.float32)

    def echo(self, user: np.ndarray, agent: np.ndarray) -> np.ndarray:
        """agent 延迟 50–300ms、衰减 25–40dB 混入 user（v1.5 收紧）。

        v1.2–v1.4 用 60%/−15~−35dB：事件窗（标签=打断/附和）里高频混入偏响回声，
        教的是「agent 在说 + 用户流有 agent 形状能量 → 打断」——与纯回声窗的
        「不许触发」梯度直接冲突（echo 自打断 64–77% 的嫌疑因素之一）。收紧到
        30%/−25~−40dB：回声始终显著低于真实用户语音，正标签窗里余弦特征仍低。"""
        r = self.rng
        if r.random() > 0.3:
            return user
        d = int(r.uniform(0.05, 0.30) * SR)
        g = 10 ** (-r.uniform(25, 40) / 20)
        out = user.copy()
        e = (agent * g).astype(np.float32)
        if d + len(e) > len(out):
            e = e[: len(out) - d]
        out[d:d + len(e)] += e
        return out


def load_durations() -> dict[str, float]:
    d = {}
    for l in open(f"{ROOT}/data/perit-duplex-support-en/data/metadata.csv"):
        p = l.rstrip("\n").split(",")
        if p[0] != "file_name":
            d[p[0]] = float(p[1])
    return d


_ET = None  # (bc_paths, sp_paths, tts_tracks) 惰性缓存（每 worker 一份）


def _easyturn_pool():
    global _ET
    if _ET is None:
        clips = [json.loads(l) for l in open(f"{ROOT}/data/easyturn_16k/index.jsonl")]
        bc = [c["path"] for c in clips if c["state"].startswith("backchannel")]
        sp = [c["path"] for c in clips if not c["state"].startswith("backchannel")]
        tts = []
        for p in sorted(glob.glob(f"{ROOT}/eval/echo_data/agent_*.wav")):
            x, sr = sf.read(p, dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(1)
            if sr != SR:
                import librosa
                x = librosa.resample(x, orig_sr=sr, target_sr=SR)
            r = float(np.sqrt(np.mean(x ** 2)) + 1e-10)
            tts.append((x * (0.10 / r)).astype(np.float32))   # 归一 rms 0.10，同回声实验
        _ET = (bc, sp, tts)
    return _ET


def easyturn_window(rng: random.Random, aug: Augment):
    """Easy-Turn 剪片窗：user = 剪片（前置静音 0.5–2.5s），agent = 循环 TTS 参考轨或静音。
    - backchannel 剪片 → agent 播放中（附和定义）→ 标签 1；
    - speech 剪片（complete/incomplete/wait）→ 50% agent 播放中（标签 2，打断式）
      / 50% agent 静音（标签 3，安静中开口）。"""
    bc, sp, tts = _easyturn_pool()
    pre = rng.uniform(0.5, 2.5)
    pre_n = int(pre * SR)
    if rng.random() < 0.45:
        clip_path = rng.choice(bc)
        lab, agent_on = 1, True
    else:
        clip_path = rng.choice(sp)
        agent_on = rng.random() < 0.5
        lab = 2 if agent_on else 3
    x, _ = sf.read(clip_path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    x = x[: WIN - pre_n]
    user = np.zeros(WIN, np.float32)
    user[pre_n:pre_n + len(x)] = x
    if agent_on:
        tr = tts[rng.randrange(len(tts))]
        gap = np.zeros(int(0.3 * SR), np.float32)
        parts = [tr]
        while sum(len(p) for p in parts) < WIN:
            parts.append(np.concatenate([gap, tr]))
        agent = aug.gain(np.concatenate(parts)[:WIN]).astype(np.float32)
    else:
        agent = np.zeros(WIN, np.float32)
    labs = np.zeros(T_TOTAL, np.int64)
    clip_end = pre + len(x) / SR
    for j in range(T_TOTAL):
        c, i = divmod(j, FRAMES_PER_CHUNK)
        t = c * (CHUNK_SAMPLES / SR) + FRAME_CENTERS_MS[i] / 1000
        if pre <= t <= clip_end:
            labs[j] = lab
    user = aug.user(aug.echo(user, agent))
    # v1.11 注册：Easy-Turn 剪片无前缀，注册 = 剪片自身（同人自比 sim 高）；
    # 「同人异句」泛化由 int_spk/bc_spk 孪生教。
    enroll = x[:ENROLL_N] if x is not None else None
    return user.astype(np.float32), agent.astype(np.float32), enroll, labs


_CHORUS = None  # chorus babble 窗池路径（惰性）


def _chorus_pool() -> list[str] | None:
    global _CHORUS
    if _CHORUS is None:
        import os as _os
        f = f"{ROOT}/data/chorus_babble_16k/index.jsonl"
        _CHORUS = ([json.loads(l)["id"] for l in open(f)]
                   if _os.path.exists(f) else [])
    return _CHORUS or None


def make_echo_only(agent: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """纯回声窗（v1.3：起播结构）。返回 (user, agent)。

    agent 静默 0.5–3s 后中途起播（复刻 FD-Bench/生产：agent 参考轨从静默转播放），
    user = agent 的延迟 50–300ms、衰减 15–35dB 副本。标签恒 0。
    起播后 0–2s 内出现「用户流语音」恰是打断事件的时序模式，必须专门训「起播后的
    回声不是打断」（v1.2 缺此结构，echo 自打断反升到 76.5%）。"""
    onset = int(rng.uniform(0.5, 3.0) * SR)
    d = int(rng.uniform(0.05, 0.30) * SR)
    g = 10 ** (-rng.uniform(15, 35) / 20)
    a2 = np.zeros(WIN, np.float32)
    n = min(WIN - onset, len(agent))
    a2[onset:onset + n] = agent[:n]
    out = np.zeros(WIN, np.float32)
    e = (a2 * g).astype(np.float32)
    if d + len(e) > WIN:
        e = e[: WIN - d]
    out[d:d + len(e)] = e
    return out, a2


_DC_POOL = None   # duplex-cue 对话声道路径池（分轨即说话人）


def _dc_pool() -> list[tuple[str, str]]:
    """[(对话名, 声道), ...]——duplex-cue 双轨=两人，分轨即说话人。"""
    global _DC_POOL
    if _DC_POOL is None:
        convs = sorted({json.loads(l)["file"]
                        for l in open(f"{ROOT}/eval/results/duplexcue_events.jsonl")})
        _DC_POOL = [(name, ch) for name in convs for ch in ("0", "1")]
    return _DC_POOL


def _dc_slice(rng: random.Random, path: str, dur: float) -> np.ndarray | None:
    """从分轨随机取 dur 秒有语音片段（能量门限 rms>0.02），取不到返回 None。"""
    try:
        with sf.SoundFile(path) as f:
            n = len(f)
            if n < int((dur + 1.0) * SR):
                return None
            for _ in range(4):
                a = rng.randrange(0, n - int(dur * SR))
                f.seek(a)
                seg = f.read(int(dur * SR), dtype="float32", always_2d=False)
                if float(np.sqrt((seg ** 2).mean())) > 0.02:
                    return seg.astype(np.float32)
    except Exception:
        return None
    return None


def speech_echo_window(rng: random.Random, aug: Augment, mode: str = "echo"):
    """FD-Bench 同构前缀窗（v1.5–v1.8 迭代）：
    用户先说话（标签 3），静音，agent 起播，之后用户流 =
      "echo"    → 纯回声（标签 0）——根因修复（v1.5：echo 64.5→9.0%）；
      "int"     → 真实插话（标签 2）/ "bc" → 附和剪片（标签 1）/ "silent" → 无事（0）；
      "int_spk" / "bc_spk" → 前缀与起播后剪片 = 同一 duplex-cue 对话同一声道
      （同一说话人）——教「与首轮同人的插话/附和」；
      "bystander" → 前缀 = 对话 A 某声道，起播后 = 对话 B（不同说话人），标签 0
      ——教「异人说话不触发」（P1-5 声纹条件化的数据面）。

    迭代教训：
    - v1.5（只加 echo）：该时序结构全成 quiet，clean 检出 76→15%；
    - v1.6（echo 8% vs int 10%）：int 版「起播后 0–1.5s 必有插话」是确定性结构 +
      quiet 类权重 0.25 → 起播瞬间盲开火在损失上划算（FD-Bench gap 期触发 90–96%，
      时延 p50 = −2.78s，对一切 98–100% 触发；in-domain val 看不出）。
    - v1.7：四孪生让「起播→插话」先验降到 ~4/24≈17%，起播时 P(int)<0.5，
      必须靠帧级证据（能量 + 延迟余弦）过阈——clean 检出 93.5%、gap 触发 2.5%。
    - v1.7 剩余失败模式：附和 33.7%/旁人 92%——插话与附和/旁人都是「真人语音 +
      agent 在说」，差异只在说话人/时长——Easy-Turn 剪片无说话人信息，随机拼前缀
      教不出「同人 vs 异人」判别。→ v1.8 说话人一致孪生（duplex-cue 分轨）。
    - v1.8 ERL 耦合：v1.7 前回声从 pre-gain agent 构建再叠 ±10dB 用户增益，
      模型可观测的「用户流/agent 能量比」被搅到 ±20dB、与真实语音重叠——能量
      这一最可靠判别线索被增强洗掉（FD-Bench 实测 ERL 严格 15–35dB）。现在回声
      一律 = post-gain agent × g_e，能量比严格落在 15–40dB。"""
    bc, sp, tts = _easyturn_pool()

    # 1) 取前缀语音段（说话人按 mode 定）
    spk_mode = mode in ("int_spk", "bc_spk", "bystander")
    x = None
    if spk_mode:
        pool = _dc_pool()
        for _ in range(5):
            conv, ch = rng.choice(pool)
            x = _dc_slice(rng, f"{ROOT}/data/duplex-cue/16k/{conv}.{ch}.wav",
                         rng.uniform(1.0, 3.0))
            if x is not None:
                break
        if x is None:   # 兜底
            mode, spk_mode = ("int" if mode != "bystander" else "silent"), False
    if not spk_mode:
        clip_path = rng.choice(sp)
        x, _ = sf.read(clip_path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        x = x[: int(rng.uniform(1.0, 3.0) * SR)]

    pre = rng.uniform(0.0, 0.5)
    pre_n = int(pre * SR)
    g_u = 10 ** (rng.uniform(-10, 10) / 20)     # 用户通道增益（人声成分共用）
    user = np.zeros(WIN, np.float32)
    user[pre_n:pre_n + len(x)] = x * g_u
    clip_end = pre + len(x) / SR
    a0n = int((clip_end + rng.uniform(0.3, 1.0)) * SR)
    tr = tts[rng.randrange(len(tts))]
    gap = np.zeros(int(0.3 * SR), np.float32)
    parts = [tr]
    while sum(len(p) for p in parts) < WIN - a0n:
        parts.append(np.concatenate([gap, tr]))
    agent = np.zeros(WIN, np.float32)
    agent[a0n:] = np.concatenate(parts)[: WIN - a0n]
    labs = np.zeros(T_TOTAL, np.int64)
    for j in range(T_TOTAL):
        c, i = divmod(j, FRAMES_PER_CHUNK)
        t = c * (CHUNK_SAMPLES / SR) + FRAME_CENTERS_MS[i] / 1000
        if pre <= t <= clip_end:
            labs[j] = 3

    # v1.8 ERL 耦合：用户流增益 g_u 只作用于人声成分，回声 = post-gain agent × g_e，
    # 不再叠加 g_u——模型可观测的「用户流/agent 能量比」严格落在 g_e（15–40dB），
    # 与真实语音（比 ~0dB）拉开 20dB+。（v1.7 前 echo 从 pre-gain agent 构建再叠
    # ±10dB 用户增益，ERL 被搅到 ±20dB，与语音能量比重叠——能量线索被洗掉。）
    agent = (agent * 10 ** (rng.uniform(-10, 10) / 20)).astype(np.float32)

    # 2) 起播后内容
    post_lab = None   # None = echo/silent（无语音剪片）
    if mode in ("int", "bc", "int_spk", "bc_spk"):
        post_lab = 2 if mode.startswith("int") else 1
        if spk_mode:
            y = None
            for _ in range(5):
                y = _dc_slice(rng, f"{ROOT}/data/duplex-cue/16k/{conv}.{ch}.wav",
                              rng.uniform(1.0, 3.0))
                if y is not None:
                    break
            if y is None:   # 兜底 Easy-Turn
                y_path = rng.choice(sp if post_lab == 2 else bc)
                y, _ = sf.read(y_path, dtype="float32", always_2d=False)
                if y.ndim > 1:
                    y = y.mean(1)
        else:
            y_path = rng.choice(sp if mode == "int" else bc)
            y, _ = sf.read(y_path, dtype="float32", always_2d=False)
            if y.ndim > 1:
                y = y.mean(1)
    elif mode == "bystander":
        post_lab = 0    # 异人说话 → 不触发（标签 0）
        y = None
        for _ in range(5):
            conv2, ch2 = rng.choice(_dc_pool())
            if conv2 != conv:
                y = _dc_slice(rng, f"{ROOT}/data/duplex-cue/16k/{conv2}.{ch2}.wav",
                              rng.uniform(2.0, 4.0))
                if y is not None:
                    break
        if y is None:
            y = np.zeros(0, np.float32)

    if post_lab is not None and len(y):
        off = int(rng.uniform(0.0, 1.5) * SR)
        s = a0n + off
        y = y[: WIN - s] * g_u
        user[s:s + len(y)] += y
        for j in range(T_TOTAL):
            c, i = divmod(j, FRAMES_PER_CHUNK)
            t = c * (CHUNK_SAMPLES / SR) + FRAME_CENTERS_MS[i] / 1000
            if s / SR <= t <= (s + len(y)) / SR:
                labs[j] = post_lab
        # 人声混入回声（30%/−25~−40dB，同样从 post-gain agent 构建且不叠 g_u）
        if rng.random() < 0.3:
            d = int(rng.uniform(0.05, 0.30) * SR)
            g = 10 ** (-rng.uniform(25, 40) / 20)
            e = agent[a0n:] * g
            s2 = a0n + d
            user[s2:s2 + len(e[: WIN - s2])] += e[: WIN - s2]
        user = aug.user(user, gain=False)     # 信道（噪声/电话）照加，增益已在 g_u
    elif mode == "echo":
        d = int(rng.uniform(0.05, 0.30) * SR)
        g = 10 ** (-rng.uniform(15, 40) / 20)
        e = agent[a0n:] * g
        s = a0n + d
        user[s:s + len(e[: WIN - s])] += e[: WIN - s]
        user = aug.user(user, gain=False)
    else:   # silent / bystander 无可用剪片：起播后用户流保持静音
        user = aug.user(user, gain=False)
    # v1.11 注册 = 前缀语音（用户自己的话，agent 起播前）；
    # 无前缀（兜底静音）时 None → sim 全 0（模型学「无注册 = 无身份信息」）
    enroll = x[:ENROLL_N] if (x is not None and len(x)) else None
    return user.astype(np.float32), agent.astype(np.float32), enroll, labs


_ENROLL_POOL: list[np.ndarray] | None = None


def _enroll_pool() -> list[np.ndarray]:
    """异说话人注册池：perit/duplex-cue 主叫声道事件附近的 4s 段（确定性采样 64 个）。

    v1.12：chorus 旁人窗的注册从这里取（≠旁人 babble 说话人）——模型才能学到
    「语音 + 低 sim → 不触发」。v1.11 曾 enroll=None（sim 恒 0），等于没有
    旁人负例信号（spk_diag 证特征本身有分离：打断 0.36 vs 旁人 0.08）。"""
    global _ENROLL_POOL
    if _ENROLL_POOL is None:
        rng = random.Random(1234)
        pool = []
        for name, evs in sorted(load_file_events().items()):
            if len(pool) >= 64:
                break
            e = next((x for x in evs if x["label"] in ("interruption", "turn_start")), None)
            if e is None:
                continue
            uch = user_ch(e["src"], e["channel"])
            a = max(0, int((e["start"] - 1.0) * SR))
            w = read_channel_slice(audio_paths(name, e["src"], uch), a, ENROLL_N)
            if float(np.sqrt((w ** 2).mean())) > 1e-2:
                pool.append(w)
        _ENROLL_POOL = pool
    return _ENROLL_POOL


def chorus_window(rng: random.Random, aug: Augment):
    """chorus babble 窗：user = L（旁人 babble），agent = R（TTS 参考），标签恒 0。
    v1.12 注册 = 异说话人注册池随机段（v1.11 曾 None → sim 恒 0，负例信号被废）。"""
    ids = _chorus_pool()
    wid = rng.choice(ids)
    user, _ = sf.read(f"{ROOT}/data/chorus_babble_16k/{wid}.u.wav", dtype="float32", always_2d=False)
    agent, _ = sf.read(f"{ROOT}/data/chorus_babble_16k/{wid}.a.wav", dtype="float32", always_2d=False)
    agent = aug.gain(agent).astype(np.float32)
    user = aug.user(aug.echo(user, agent))
    pool = _enroll_pool()
    enroll = rng.choice(pool) if pool else None
    return user.astype(np.float32), agent.astype(np.float32), enroll, np.zeros(T_TOTAL, np.int64)


class PeritStream(IterableDataset):
    """无限流（v1.8）：8% chorus babble quiet 窗 + 20% Easy-Turn 剪片窗 + 28% 七孪生
    前缀窗（echo 8 / int 3 / bc 3 / silent 3 / int_spk 4 / bc_spk 4 / bystander 3）+
    44% 事件表窗（perit + duplex-cue，事件锚定为主）；每窗再 12% 概率转纯回声
    quiet 窗（ERL 耦合）。回声一律从 post-gain agent 构建、不叠用户增益。"""

    def __init__(self, train: bool = True, seed: int = 0):
        self.train, self.seed = train, seed
        self.events = load_file_events()
        self.durs = load_durations()
        # duplex-cue 时长用事件表末端估计
        for name, evs in self.events.items():
            if name not in self.durs:
                self.durs[name] = max(e["end"] for e in evs) + 0.5
        self.files = sorted(self.events.keys())
        # 按类索引文件：先选类，再从「有该类事件的文件」里选
        self.by_class: dict[str, list[str]] = {"backchannel": [], "interruption": [], "turn_start": []}
        for name in self.files:
            if not self._split(name):
                continue
            for lab in self.by_class:
                if any(e["label"] == lab for e in self.events.get(name, [])):
                    self.by_class[lab].append(name)

    def _split(self, f: str) -> bool:
        import zlib
        return (zlib.crc32(f.encode()) % VAL_FOLD == 0) != self.train   # train: 哈希非 0；val: ==0

    def _label_at(self, evs: list[dict], t: float, ckey: str) -> int:
        """v1.1 修复：只认用户声道上的事件（v1 不过滤，一半正标签贴在静音声道上）。"""
        for e in evs:
            if e["channel"] == ckey and e["start"] <= t <= e["end"]:
                return LABEL_OF[e["label"]]
        return 0

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = random.Random(self.seed * 1000 + wid)
        aug = Augment(self.seed * 1000 + wid)
        files = [os.path.basename(f) for f in self.files if self._split(os.path.basename(f))]

        while True:
            # v1.7：8% chorus / 20% Easy-Turn / 20% 四孪生前缀窗（echo 8 + int 4 +
            # bc 4 + silent 4）/ 52% 事件表窗；每窗再 12% 概率转纯回声 quiet 窗
            r = rng.random()
            if r < 0.08 and _chorus_pool():
                user, agent, enroll, labs = chorus_window(rng, aug)
            elif r < 0.28:
                user, agent, enroll, labs = easyturn_window(rng, aug)
            elif r < 0.36:
                # v1.5–v1.8 七孪生（同前缀结构，起播后不同结局）：
                user, agent, enroll, labs = speech_echo_window(rng, aug, mode="echo")     # 8%
            elif r < 0.39:
                user, agent, enroll, labs = speech_echo_window(rng, aug, mode="int")      # 3%
            elif r < 0.42:
                user, agent, enroll, labs = speech_echo_window(rng, aug, mode="bc")       # 3%
            elif r < 0.45:
                user, agent, enroll, labs = speech_echo_window(rng, aug, mode="silent")   # 3%
            elif r < 0.49:
                user, agent, enroll, labs = speech_echo_window(rng, aug, mode="int_spk")  # 4%
            elif r < 0.53:
                user, agent, enroll, labs = speech_echo_window(rng, aug, mode="bc_spk")    # 4%
            elif r < 0.56 + _BYSTANDER_EXTRA:
                # 旁人孪生 3%（v1.9b 消融可经 BEK_BYSTANDER_EXTRA 加到 9%）
                user, agent, enroll, labs = speech_echo_window(rng, aug, mode="bystander")
            else:
                user, agent, enroll, labs = self._event_window(rng, aug, files)
            if rng.random() < 0.12:
                # 纯回声转换：ERL 耦合（不叠用户增益，见 speech_echo_window 注释）。
                # 注册丢弃（无用户语音可注册 → sim 0，与「回声不是主叫」一致）
                user, agent = make_echo_only(agent, rng)
                user = aug.user(user, gain=False)
                labs = np.zeros(T_TOTAL, np.int64)
                enroll = None
            yield user.astype(np.float32), agent.astype(np.float32), enroll, labs

    def _event_window(self, rng: random.Random, aug: Augment, files: list[str]):
            r = rng.random()
            if r < 0.35 and self.by_class["backchannel"]:
                name = rng.choice(self.by_class["backchannel"])
            elif r < 0.60 and self.by_class["interruption"]:
                name = rng.choice(self.by_class["interruption"])
            elif r < 0.80:
                name = rng.choice(files)
            else:
                name = rng.choice(files)
            evs = self.events.get(name, [])
            src = evs[0]["src"]
            n = int(self.durs.get(name, WIN_S + 1) * SR)
            # 锚点：按类加权（附和/打断小类，必须过采样），否则随机
            anc = {"backchannel": [], "interruption": [], "turn_start": []}
            for e in evs:
                if e["label"] in anc:
                    anc[e["label"]].append(e)
            r2 = rng.random()
            if r2 < 0.5 and anc["backchannel"]:
                e = rng.choice(anc["backchannel"])
            elif r2 < 0.75 and anc["interruption"]:
                e = rng.choice(anc["interruption"])
            elif r2 < 0.9 and anc["turn_start"]:
                e = rng.choice(anc["turn_start"])
            else:
                e = None
            if e is not None:
                pre = rng.uniform(0.5, 2.5)
                a = int((e["start"] - pre) * SR)
            else:
                a = int(rng.uniform(0, n - WIN - 1))
            a = max(0, min(a, n - WIN - 1))
            # 锚定了事件就用事件声道当 user（事件真在用户流里），否则随机
            if e is not None:
                uch = user_ch(src, e["channel"])
            else:
                uch = rng.choice(["L", "R"]) if src == "perit" else rng.choice(["0", "1"])
            ach = other_ch(name, src, uch)
            ckey = ev_channel(src, uch)
            user = read_channel_slice(audio_paths(name, src, uch), a, WIN)
            agent = read_channel_slice(audio_paths(name, src, ach), a, WIN)
            # 标签：chunk c 帧 i 中心 = 窗内 c*CHUNK + i*60+35 ms
            labs = np.zeros(T_TOTAL, np.int64)
            for j in range(T_TOTAL):
                c, i = divmod(j, FRAMES_PER_CHUNK)
                t = a / SR + c * (CHUNK_SAMPLES / SR) + FRAME_CENTERS_MS[i] / 1000
                labs[j] = self._label_at(evs, t, ckey)
            # 增强：agent 独立增益 → 混回声 → user 信道
            agent = aug.gain(agent).astype(np.float32)
            user = aug.user(aug.echo(user, agent))
            # v1.11 注册：窗口起点前 3s 用户声道（通话进行中最近的主叫语音；
            # 静音段 → embed 返 None → sim 0，模拟「无注册」）
            enroll = read_channel_slice(audio_paths(name, src, uch),
                                        max(0, a - 3 * SR), 3 * SR)
            return user.astype(np.float32), agent.astype(np.float32), enroll, labs


class PeritVal(torch.utils.data.Dataset):
    """验证：确定性锚定（每个事件固定 pre=1.0s），不打增强（干净 + 一档回声两版）。"""

    def __init__(self, echo: bool = False):
        self.echo = echo
        self.items = []
        evs_all = load_file_events()
        for f in sorted(glob.glob(f"{ROOT}/data/perit-duplex-support-en/data/*.wav")):
            name = os.path.basename(f)
            import zlib
            if zlib.crc32(name.encode()) % VAL_FOLD != 0:
                continue
            evs = evs_all.get(name, [])
            if not evs:
                continue
            for k, e in enumerate(evs):
                self.items.append((f, evs, k))
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        global _DURS
        f, evs, k = self.items[idx]
        name = os.path.basename(f)
        e = evs[k]
        if _DURS is None:
            _DURS = load_durations()
        durs = _DURS
        n = int(durs.get(name, WIN_S + 1) * SR)
        a = max(0, min(int((e["start"] - 1.0) * SR), n - WIN - 1))
        uch = user_ch("perit", e["channel"])   # 锚定事件所在声道 = 用户流
        ach = other_ch(name, "perit", uch)
        ckey = ev_channel("perit", uch)
        user = read_channel_slice(audio_paths(name, "perit", uch), a, WIN)
        agent = (read_channel_slice(audio_paths(name, "perit", ach), a, WIN) * 0.5).astype(np.float32)   # 固定 -6dB
        if self.echo:
            d = int(0.15 * SR)
            g = 10 ** (-20 / 20)
            ea = (agent * g).astype(np.float32)
            user = user.copy()
            if d + len(ea) > len(user):
                ea = ea[: len(user) - d]
            user[d:d + len(ea)] += ea
        labs = np.zeros(T_TOTAL, np.int64)
        for j in range(T_TOTAL):
            c, i = divmod(j, FRAMES_PER_CHUNK)
            t = a / SR + c * (CHUNK_SAMPLES / SR) + FRAME_CENTERS_MS[i] / 1000
            for ev in evs:
                if ev["channel"] == ckey and ev["start"] <= t <= ev["end"]:
                    labs[j] = LABEL_OF[ev["label"]]
                    break
        enroll = read_channel_slice(audio_paths(name, "perit", uch),
                                    max(0, a - 3 * SR), 3 * SR)
        return user.astype(np.float32), agent.astype(np.float32), enroll, labs


def collate_chunks(batch):
    """(user, agent, enroll, labels) → worker 里算好 fbank 的 chunk 特征 + 韵律 +
    原始波形 + 注册段 + 标签。
    返回 (user_feats (B*N_CHUNK,3,560), user_flen), (agent_feats, agent_flen),
    (user_prosody (B,T_TOTAL,4), agent_prosody), user_raw (B,WIN),
    enroll (B,ENROLL_N), enroll_ok (B,), labels (B, T_TOTAL)。
    韵律恒算（~30ms/窗，纯 CPU）；注册恒透传，头侧 spk_dim=0 时忽略。"""
    from funasr.utils.load_utils import extract_fbank
    from data import frontend
    from prosody import prosody_frames

    us, as_, es, ys = zip(*batch)
    uc, ac = [], []
    for u, a in zip(us, as_):
        for c in range(N_CHUNK):
            uc.append(torch.from_numpy(u[c * CHUNK_SAMPLES:(c + 1) * CHUNK_SAMPLES].copy()))
            ac.append(torch.from_numpy(a[c * CHUNK_SAMPLES:(c + 1) * CHUNK_SAMPLES].copy()))
    fu, lu = extract_fbank(uc, data_type="sound", frontend=frontend())
    fa, la = extract_fbank(ac, data_type="sound", frontend=frontend())
    pu = torch.from_numpy(np.stack([prosody_frames(u) for u in us]))
    pa = torch.from_numpy(np.stack([prosody_frames(a) for a in as_]))
    ur = torch.from_numpy(np.stack(us))
    en = np.zeros((len(es), ENROLL_N), np.float32)
    ok = np.zeros(len(es), bool)
    for i, e in enumerate(es):
        if e is not None and len(e) and float(np.sqrt((np.asarray(e) ** 2).mean())) > 1e-3:
            e = np.asarray(e, np.float32)[:ENROLL_N]
            en[i, : len(e)] = e
            ok[i] = True
    return (fu, lu), (fa, la), (pu, pa), ur, torch.from_numpy(en), torch.from_numpy(ok), \
        torch.tensor(np.stack(ys), dtype=torch.long)
