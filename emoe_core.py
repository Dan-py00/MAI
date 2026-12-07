"""
EMoE v6 Dual-Backend — вариант A (shared bus + low-rank expert delta).
torch (ПК/GPU) и numpy (телефон/CPU: только numpy + stdlib).
Единый API: forward / generate / create_expert / train / save / load.
Паритет: общий PCG64-генератор инициализации + зеркальные формулы;
ручной backward сверяется с autograd функцией check_gradient_parity().
"""
from __future__ import annotations

import os
import re
import json
import math
import time
import shutil
import tempfile
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple, Callable, Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

TEXT_EXTS = {
    ".txt", ".md", ".rst", ".json", ".jsonl", ".csv", ".tsv",
    ".py", ".js", ".ts", ".html", ".css", ".xml",
    ".yaml", ".yml", ".log", ".ini", ".cfg", ".tex",
}
SYSTEM_FIELDS = {
    "system", "system_prompt", "instruction", "instructions",
    "developer", "meta", "metadata", "note", "notes",
    "comment", "comments", "_system", "sys",
}


# ======================================================================
# Конфиг
# ======================================================================
@dataclass
class EMoEConfig:
    vocab_size: int = 12000
    max_seq_len: int = 512
    n_layers: int = 2
    d_model: int = 128
    n_heads: int = 4
    dropout: float = 0.0
    ffn_mult: int = 8
    expert_depth: int = 2
    assoc_rank: int = 16
    drift_scale: float = 0.02
    initial_experts: int = 4
    num_experts: int = 4
    top_k: int = 1
    aux_loss_weight: float = 0.01
    router_z_loss: float = 1e-4
    tie_embeddings: bool = True
    amp: bool = False
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    backend: str = "auto"
    seed: int = 42

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = dict(d or {})
        if "num_experts" not in d:
            d["num_experts"] = d.get("initial_experts", 4)
        allowed = set(EMoEConfig.__dataclass_fields__.keys())
        return EMoEConfig(**{k: v for k, v in d.items() if k in allowed})

    def validate(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model должен делиться на n_heads.")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim должен быть чётным (RoPE).")
        if self.top_k < 1:
            raise ValueError("top_k >= 1.")
        if self.expert_depth < 1:
            raise ValueError("expert_depth >= 1 (ТЗ 2.1).")
        if self.assoc_rank > 32:
            raise ValueError("assoc_rank <= 32 (ТЗ 2.1).")
        if not (0.001 <= self.drift_scale <= 0.1):
            raise ValueError("drift_scale ∈ [0.001, 0.1] (ТЗ 2.1).")
        if self.ffn_mult < 1:
            raise ValueError("ffn_mult >= 1.")
        if self.num_experts < self.initial_experts:
            self.num_experts = self.initial_experts
        if self.top_k > self.num_experts:
            self.top_k = self.num_experts
        b = self.resolve_backend()
        if b == "numpy" and self.amp:
            raise ValueError("AMP недоступен для numpy-бэкенда (ТЗ 2.1).")
        if b == "numpy":
            self.dropout = 0.0

    def resolve_backend(self):
        b = self.backend
        if b == "auto":
            return "torch" if HAS_TORCH else "numpy"
        if b == "torch" and not HAS_TORCH:
            raise RuntimeError("backend=torch, но torch не установлен.")
        if b not in ("torch", "numpy"):
            raise ValueError(f"Неизвестный backend: {b}")
        return b


class DependencyError(RuntimeError):
    pass


def _import_sentencepiece():
    try:
        import sentencepiece as spm
        return spm
    except ImportError:
        raise DependencyError(
            "sentencepiece не установлен (опциональный быстрый путь для ПК).\n"
            "Чистый NumpyBPETokenizer работает без него.")


# ======================================================================
# Общий генератор инициализации (PCG64) — same seed => same weights
# ======================================================================
class WeightGen:
    """Единственный источник случайных весов для обоих бэкендов."""
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def normal(self, shape, std=0.02):
        return self.rng.normal(0.0, std, size=shape).astype(np.float32)

    def zeros(self, shape):
        return np.zeros(shape, dtype=np.float32)

    def ones(self, shape):
        return np.ones(shape, dtype=np.float32)


# ======================================================================
# Очистка корпуса
# ======================================================================
def read_text_file(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _extract_user_turns(obj):
    turns = []
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                role = str(item.get("role", "")).lower()
                if role in ("system", "developer", "instruction"):
                    continue
                content = item.get("content") or item.get("text") or item.get("value")
                if content:
                    turns.append(str(content))
        return turns
    if isinstance(obj, dict):
        for key in ("messages", "conversation", "dialog", "dialogue", "turns", "chat"):
            if key in obj and isinstance(obj[key], list):
                turns.extend(_extract_user_turns(obj[key]))
        if turns:
            return turns
        for u, a in [("user", "assistant"), ("human", "assistant"), ("human", "bot"),
                     ("user", "bot"), ("question", "answer"), ("prompt", "response"),
                     ("input", "output")]:
            if obj.get(u):
                turns.append(str(obj[u]))
            if obj.get(a):
                turns.append(str(obj[a]))
        if turns:
            return turns
        for k, v in obj.items():
            if k.lower() in SYSTEM_FIELDS:
                continue
            if isinstance(v, str) and v.strip():
                turns.append(v)
    return turns


def clean_json_text(raw_text):
    text = raw_text.strip()
    if not text:
        return []
    if "\n" in text and text.lstrip().startswith("{"):
        turns = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                turns.extend(_extract_user_turns(json.loads(line)))
            except json.JSONDecodeError:
                continue
        if turns:
            return turns
    try:
        turns = _extract_user_turns(json.loads(text))
        if turns:
            return turns
    except json.JSONDecodeError:
        pass
    return [text]


def clean_file_for_training(path):
    path = Path(path)
    raw = read_text_file(path)
    if path.suffix.lower() in (".json", ".jsonl"):
        return "\n".join(t for t in clean_json_text(raw) if t.strip())
    return raw


def collect_text_files(paths):
    found = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in TEXT_EXTS:
                    found.append(str(f))
        elif p.is_file():
            found.append(str(p))
    seen, out = set(), []
    for f in found:
        key = str(Path(f).resolve())
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def load_texts(paths, max_chars_per_file=None, clean_json=True):
    texts = []
    for f in collect_text_files(paths):
        t = clean_file_for_training(f) if clean_json else read_text_file(f)
        if max_chars_per_file is not None:
            t = t[:max_chars_per_file]
        if t.strip():
            texts.append(t)
    return texts


# ======================================================================
# Чистый byte-level BPE (numpy + stdlib)
# ======================================================================
class NumpyBPETokenizer:
    """
    Byte-level BPE без внешних библиотек.
    Базовый алфавит: 256 байт + 4 спецтокена (pad/bos/eos/unk).
    encode: претокенизация по regex + кэш слов + rank-merge.
    """
    PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""",
                     re.UNICODE)

    def __init__(self):
        self.merges: Dict[Tuple[int, int], int] = {}
        self.merge_ranks: Dict[Tuple[int, int], int] = {}
        self.vocab: Dict[int, bytes] = {}
        self._word_cache: Dict[str, List[int]] = {}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = 0, 1, 2, 3
        self._init_base_vocab()
        self.model_path = None

    def _init_base_vocab(self):
        self.vocab = {i: bytes([i - 4]) for i in range(4, 260)}
        # спецтокены 0..3 — пустые байты
        for i in range(4):
            self.vocab[i] = b""

    @property
    def ready(self):
        return len(self.vocab) > 260 or bool(self.merges)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def train(self, texts, vocab_size=12000, verbose=False, callback=None):
        if isinstance(texts, (str, Path)):
            texts = [texts]
        # претокенизация -> частоты слов (в байтах)
        freq: Dict[Tuple[int, ...], int] = {}
        for ti, text in enumerate(texts):
            if isinstance(text, Path):
                text = read_text_file(text)
            for piece in self.PAT.findall(text):
                b = piece.encode("utf-8", errors="ignore")
                if not b:
                    continue
                key = tuple(x + 4 for x in b)
                freq[key] = freq.get(key, 0) + 1
            if callback and ti % 50 == 0:
                callback(ti, len(texts))
        self._init_base_vocab()
        self.merges = {}
        self.merge_ranks = {}
        next_id = 260
        target = max(260, int(vocab_size))
        while next_id < target:
            pairs: Dict[Tuple[int, int], int] = {}
            for word, cnt in freq.items():
                for a, b in zip(word, word[1:]):
                    p = (a, b)
                    pairs[p] = pairs.get(p, 0) + cnt
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break
            new_freq: Dict[Tuple[int, ...], int] = {}
            a, b = best
            for word, cnt in freq.items():
                merged = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        merged.append(next_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                new_freq[tuple(merged)] = new_freq.get(tuple(merged), 0) + cnt
            freq = new_freq
            self.merges[best] = next_id
            self.merge_ranks[best] = len(self.merge_ranks)
            self.vocab[next_id] = self.vocab[a] + self.vocab[b]
            next_id += 1
            if verbose and next_id % 500 == 0:
                print(f"BPE vocab={next_id}")
        self._word_cache.clear()
        return self

    def _encode_word(self, word: str) -> List[int]:
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached
        ids = [x + 4 for x in word.encode("utf-8", errors="ignore")]
        if len(ids) >= 2 and self.merge_ranks:
            while True:
                best_rank = None
                best_pair = None
                for p in zip(ids, ids[1:]):
                    r = self.merge_ranks.get(p)
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best_pair = p
                if best_pair is None:
                    break
                a, b = best_pair
                new_id = self.merges[best_pair]
                out = []
                i = 0
                while i < len(ids):
                    if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(ids[i])
                        i += 1
                ids = out
                if len(ids) == 1:
                    break
        if len(self._word_cache) < 200000:
            self._word_cache[word] = ids
        return ids

    def encode(self, text, add_bos=False, add_eos=False):
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for piece in self.PAT.findall(text):
            ids.extend(self._encode_word(piece))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        if HAS_TORCH and isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()
        if isinstance(ids, np.ndarray):
            ids = ids.tolist()
        buf = bytearray()
        for i in ids:
            i = int(i)
            if i in (self.pad_id, self.bos_id, self.eos_id, self.unk_id):
                continue
            buf.extend(self.vocab.get(i, b""))
        return buf.decode("utf-8", errors="replace")

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "format": "emoe_numpy_bpe_v1",
            "merges": [[a, b, nid] for (a, b), nid in self.merges.items()],
            "specials": [self.pad_id, self.bos_id, self.eos_id, self.unk_id],
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        self.model_path = str(path)
        return str(path)

    def load(self, path):
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != "emoe_numpy_bpe_v1":
            raise ValueError("Не формат NumpyBPE (.json). Для .model используй SentencePieceTokenizer.")
        self._init_base_vocab()
        self.merges = {}
        self.merge_ranks = {}
        for a, b, nid in data["merges"]:
            a, b, nid = int(a), int(b), int(nid)
            self.merges[(a, b)] = nid
            self.merge_ranks[(a, b)] = len(self.merge_ranks)
            self.vocab[nid] = self.vocab[a] + self.vocab[b]
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = data["specials"]
        self._word_cache.clear()
        self.model_path = str(path)
        return self


class SentencePieceTokenizer:
    """Опциональный быстрый путь для ПК. На телефоне не требуется."""
    def __init__(self, model_path=None):
        self.model_path = str(model_path) if model_path else None
        self.sp = None
        if self.model_path:
            self.load(self.model_path)

    @property
    def ready(self):
        return self.sp is not None

    @property
    def vocab_size(self):
        if self.sp is None:
            raise RuntimeError("Tokenizer не обучен и не загружен.")
        return self.sp.get_piece_size()

    @property
    def pad_id(self):
        return self.sp.pad_id()

    @property
    def bos_id(self):
        return self.sp.bos_id()

    @property
    def eos_id(self):
        return self.sp.eos_id()

    @property
    def unk_id(self):
        return self.sp.unk_id()

    def train(self, input_paths, vocab_size=12000, model_type="unigram",
              model_prefix="models/emoe_tokenizer", clean_json=True):
        spm = _import_sentencepiece()
        files = collect_text_files(input_paths)
        if not files:
            raise RuntimeError("Нет текстовых файлов.")
        final_prefix = Path(model_prefix).absolute()
        final_prefix.parent.mkdir(parents=True, exist_ok=True)
        tmpdir = tempfile.mkdtemp(prefix="emoe_sp_")
        try:
            staged = []
            for i, f in enumerate(files):
                dst = Path(tmpdir) / f"part_{i:05d}.txt"
                content = (clean_file_for_training(f)
                           if clean_json and Path(f).suffix.lower() in (".json", ".jsonl")
                           else read_text_file(f))
                dst.write_text(content, encoding="utf-8")
                staged.append(str(dst))
            tmp_prefix = str(Path(tmpdir) / "tok")
            spm.SentencePieceTrainer.train(
                input=",".join(staged), model_prefix=tmp_prefix,
                vocab_size=int(vocab_size), model_type=model_type,
                character_coverage=1.0, pad_id=0, bos_id=1, eos_id=2, unk_id=3,
                hard_vocab_limit=False, input_sentence_size=1_000_000,
                shuffle_input_sentence=True,
                num_threads=max(1, min(8, os.cpu_count() or 1)))
            for ext in (".model", ".vocab"):
                src = Path(tmp_prefix + ext)
                if src.exists():
                    shutil.copyfile(src, str(final_prefix) + ext)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        model_file = str(final_prefix) + ".model"
        if not Path(model_file).exists():
            raise RuntimeError(f"SentencePiece не создал модель: {model_file}")
        self.load(model_file)
        return self.model_path

    def load(self, model_path):
        spm = _import_sentencepiece()
        self.model_path = str(model_path)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(self.model_path)

    def encode(self, text, add_bos=False, add_eos=False):
        ids = self.sp.encode(text, out_type=int)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids):
        if HAS_TORCH and isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()
        return self.sp.decode([int(x) for x in ids])


def make_tokenizer(kind="numpy_bpe", path=None):
    if kind == "sentencepiece":
        return SentencePieceTokenizer(path)
    tok = NumpyBPETokenizer()
    if path:
        tok.load(path)
    return tok


# ======================================================================
# Математика (numpy)
# ======================================================================
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _silu(x):
    return x * _sigmoid(x)


def _silu_grad(x, dy):
    s = _sigmoid(x)
    return dy * (s + x * s * (1 - s))


def _softmax(x, axis=-1):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def _rmsnorm_fwd(x, w, eps=1e-6):
    xf = x.astype(np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf / rms) * w, rms


def _rmsnorm_bwd(dy, x, w, rms):
    xf = x.astype(np.float32)
    normed = xf / rms
    d_normed = dy * w
    mean_term = np.mean(d_normed * normed, axis=-1, keepdims=True)
    dx = (d_normed - normed * mean_term) / rms
    dw = np.sum(dy * normed, axis=tuple(range(dy.ndim - 1)))
    return dx, dw


def _rope_apply(q, k, offset=0):
    B, H, T, D = q.shape
    pos = np.arange(offset, offset + T, dtype=np.float32)
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, D, 2, dtype=np.float32) / D))
    freqs = np.outer(pos, inv_freq)
    cos = np.repeat(np.cos(freqs), 2, axis=-1)[None, None, :, :]
    sin = np.repeat(np.sin(freqs), 2, axis=-1)[None, None, :, :]

    def rot(x):
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return np.stack((-x2, x1), axis=-1).reshape(x.shape)

    return (q * cos + rot(q) * sin).astype(q.dtype), (k * cos + rot(k) * sin).astype(k.dtype)


def _rope_backward(dq, dk, offset=0):
    # RoPE ортогонален: обратный поворот = транспонирование (угол со знаком -)
    B, H, T, D = dq.shape
    pos = np.arange(offset, offset + T, dtype=np.float32)
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, D, 2, dtype=np.float32) / D))
    freqs = np.outer(pos, inv_freq)
    cos = np.repeat(np.cos(freqs), 2, axis=-1)[None, None, :, :]
    sin = np.repeat(np.sin(freqs), 2, axis=-1)[None, None, :, :]

    def rot_t(x):
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return np.stack((x2, -x1), axis=-1).reshape(x.shape)

    return dq * cos + rot_t(dq) * sin, dk * cos + rot_t(dk) * sin


class NumpyArray:
    __slots__ = ("data", "grad", "requires_grad", "name")

    def __init__(self, data, requires_grad=False, name=""):
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = None
        self.requires_grad = requires_grad
        self.name = name

    def zero_grad(self):
        self.grad = None

    def accumulate_grad(self, g):
        if not self.requires_grad:
            return
        g = np.asarray(g, dtype=np.float32)
        if self.grad is None:
            self.grad = g.copy()
        else:
            self.grad += g


# ======================================================================
# NPDriftingLinear: base + scale*tanh(drift), материализованный W_eff
# ======================================================================
class NPDriftingLinear:
    def __init__(self, in_f, out_f, gen: WeightGen, drift_scale=0.02, name=""):
        self.base = NumpyArray(gen.normal((out_f, in_f)), name=name + ".base")
        self.drift = NumpyArray(gen.zeros((out_f, in_f)),
                                requires_grad=True, name=name + ".drift")
        self.drift_scale = float(drift_scale)
        self._w_eff = None
        self._cache_x = None
        self.refresh()

    def refresh(self):
        self._w_eff = self.base.data + self.drift_scale * np.tanh(self.drift.data)

    def trainable_params(self):
        return [self.drift] if self.drift.requires_grad else []

    def all_params(self):
        return [self.base, self.drift]

    def forward(self, x):
        self._cache_x = x
        return x @ self._w_eff.T

    def backward(self, dy):
        x = self._cache_x
        dx = dy @ self._w_eff
        if self.drift.requires_grad:
            flat_dy = dy.reshape(-1, dy.shape[-1])
            flat_x = x.reshape(-1, x.shape[-1])
            d_w = flat_dy.T @ flat_x
            sech2 = 1.0 - np.tanh(self.drift.data) ** 2
            self.drift.accumulate_grad(d_w * self.drift_scale * sech2)
        return dx


# ======================================================================
# NPBusSwiGLU: общая шина слоя (замораживается после этапа base)
# ======================================================================
class NPBusSwiGLU:
    def __init__(self, d_model, ffn_mult, gen: WeightGen, drift_scale=0.02, name="bus"):
        h = d_model * ffn_mult
        self.w1 = NPDriftingLinear(d_model, h, gen, drift_scale, name + ".w1")
        self.w3 = NPDriftingLinear(d_model, h, gen, drift_scale, name + ".w3")
        self.w2 = NPDriftingLinear(h, d_model, gen, drift_scale, name + ".w2")
        self.frozen = False
        self._cache = {}

    def set_frozen(self, frozen):
        self.frozen = bool(frozen)
        for lin in (self.w1, self.w3, self.w2):
            lin.drift.requires_grad = not frozen

    def trainable_params(self):
        ps = []
        for lin in (self.w1, self.w3, self.w2):
            ps.extend(lin.trainable_params())
        return ps

    def all_params(self):
        ps = []
        for lin in (self.w1, self.w3, self.w2):
            ps.extend(lin.all_params())
        return ps

    def forward(self, x):
        a1 = self.w1.forward(x)
        a3 = self.w3.forward(x)
        hidden = _silu(a1) * a3
        out = self.w2.forward(hidden)
        self._cache = {"a1": a1, "a3": a3, "hidden": hidden}
        return out

    def backward(self, dy):
        c = self._cache
        d_hidden = self.w2.backward(dy)
        d_a1 = _silu_grad(c["a1"], d_hidden * c["a3"])
        d_a3 = d_hidden * _silu(c["a1"])
        d_x1 = self.w1.backward(d_a1)
        d_x3 = self.w3.backward(d_a3)
        return d_x1 + d_x3


# ======================================================================
# NPAssocDelta: только low-rank поправка (экспертный блок)
# ======================================================================
class NPAssocDelta:
    def __init__(self, d_model, ffn_mult, rank, gen: WeightGen, drift_scale=0.02, name="assoc"):
        h = d_model * ffn_mult
        self.coeff_proj = NPDriftingLinear(d_model, rank, gen, drift_scale, name + ".coeff")
        self.blend1 = NPDriftingLinear(rank, h, gen, drift_scale, name + ".blend1")
        self.blend2 = NPDriftingLinear(h, d_model, gen, drift_scale, name + ".blend2")
        self._cache = {}

    def trainable_params(self):
        ps = []
        for lin in (self.coeff_proj, self.blend1, self.blend2):
            ps.extend(lin.trainable_params())
        return ps

    def all_params(self):
        ps = []
        for lin in (self.coeff_proj, self.blend1, self.blend2):
            ps.extend(lin.all_params())
        return ps

    def forward(self, x):
        c = self.coeff_proj.forward(x)
        b1 = self.blend1.forward(c)
        hidden = _silu(b1)
        out = self.blend2.forward(hidden)
        self._cache = {"b1": b1}
        return out

    def backward(self, dy):
        d_hidden = self.blend2.backward(dy)
        d_b1 = _silu_grad(self._cache["b1"], d_hidden)
        d_c = self.blend1.backward(d_b1)
        return self.coeff_proj.backward(d_c)


class NPExpertSubnet:
    """Эксперт = residual-стек AssocDelta (без base FFN)."""
    def __init__(self, cfg, gen: WeightGen, name="exp"):
        self.blocks = [NPAssocDelta(cfg.d_model, cfg.ffn_mult, cfg.assoc_rank,
                                    gen, cfg.drift_scale, f"{name}.blk{i}")
                       for i in range(cfg.expert_depth)]

    def set_frozen(self, frozen):
        for b in self.blocks:
            for lin in (b.coeff_proj, b.blend1, b.blend2):
                lin.drift.requires_grad = not frozen

    def trainable_params(self):
        ps = []
        for b in self.blocks:
            ps.extend(b.trainable_params())
        return ps

    def all_params(self):
        ps = []
        for b in self.blocks:
            ps.extend(b.all_params())
        return ps

    def forward(self, x):
        h = x
        for b in self.blocks:
            h = h + b.forward(h)
        return h

    def backward(self, dy):
        dh = dy
        for b in reversed(self.blocks):
            dh = dh + b.backward(dh)
        return dh


# ======================================================================
# NPRouter: top-k + aux balance, честный backward через softmax-jacobian
# ======================================================================
class NPRouter:
    def __init__(self, d_model, num_experts, gen: WeightGen, z_loss=1e-4, name="router"):
        self.gate = NumpyArray(gen.normal((num_experts, d_model)),
                               requires_grad=True, name=name + ".gate")
        self.z_loss = float(z_loss)
        self._cache = {}

    def trainable_params(self):
        return [self.gate] if self.gate.requires_grad else []

    def all_params(self):
        return [self.gate]

    def resize(self, new_n, gen: WeightGen):
        old = self.gate.data
        n = old.shape[0]
        if new_n == n:
            return
        new = np.zeros((new_n, old.shape[1]), dtype=np.float32)
        new[:min(n, new_n)] = old[:min(n, new_n)]
        if new_n > n:
            new[n:] = gen.normal((new_n - n, old.shape[1]), std=0.005) - 1.0
        self.gate.data = new
        self.gate.grad = None

    def remove_column(self, idx):
        self.gate.data = np.delete(self.gate.data, idx, axis=0)
        self.gate.grad = None

    def forward(self, x, top_k):
        logits = x @ self.gate.data.T          # [B,T,E]
        B, T, E = logits.shape
        k = min(top_k, E)
        flat = logits.reshape(B * T, E)
        idx = np.argpartition(-flat, k - 1, axis=-1)[:, :k]
        vals = np.take_along_axis(flat, idx, axis=-1)
        probs = _softmax(vals, axis=-1)
        full_probs = _softmax(logits, axis=-1)
        importance = full_probs.mean(axis=(0, 1))
        load = np.zeros(E, dtype=np.float32)
        np.add.at(load, idx.reshape(-1), 1.0)
        load /= max(1, idx.size)
        aux = E * float(np.sum(importance * load))
        lse = None
        if self.z_loss > 0:
            m = logits.max(axis=-1, keepdims=True)
            lse = (np.log(np.sum(np.exp(logits - m), axis=-1, keepdims=True)) + m).squeeze(-1)
            aux += self.z_loss * float(np.mean(lse ** 2))
        usage = load * E / k
        self._cache = {"x": x, "logits": logits, "idx": idx, "probs": probs,
                       "full_probs": full_probs, "importance": importance,
                       "load": load, "k": k, "lse": lse, "B": B, "T": T, "E": E}
        return probs, idx, aux, usage

    def backward(self, d_probs_flat, aux_weight):
        """
        d_probs_flat: [N,k] градиент по top-k probs от выхода экспертов.
        aux_weight: вес aux-loss в общем loss.
        Возвращает градиент по входу x [B,T,d].
        """
        c = self._cache
        B, T, E, k = c["B"], c["T"], c["E"], c["k"]
        N = B * T
        logits = c["logits"].reshape(N, E)
        idx = c["idx"]
        probs = c["probs"]
        full_probs = c["full_probs"].reshape(N, E)
        d_logits = np.zeros((N, E), dtype=np.float32)

        # 1) градиент через top-k softmax (по выбранным слотам)
        if d_probs_flat is not None:
            dp = d_probs_flat
            dot = np.sum(dp * probs, axis=-1, keepdims=True)
            d_vals = probs * (dp - dot)               # [N,k]
            np.add.at(d_logits, (np.arange(N)[:, None], idx), d_vals)

        # 2) aux balance: E * sum(importance * load), importance = mean(full_probs)
        if aux_weight > 0:
            load = c["load"]
            d_importance = aux_weight * E * load      # [E]
            d_full = (full_probs * (d_importance[None, :]
                      - np.sum(full_probs * d_importance[None, :], axis=-1, keepdims=True))) / N
            d_logits += d_full

        # 3) z-loss
        if self.z_loss > 0 and c["lse"] is not None:
            lse = c["lse"].reshape(N, 1)
            d_lse = aux_weight * self.z_loss * 2.0 * lse / N
            d_logits += d_lse * full_probs

        x = c["x"]
        flat_x = x.reshape(N, x.shape[-1])
        d_gate = d_logits.T @ flat_x
        self.gate.accumulate_grad(d_gate)
        d_x = (d_logits @ self.gate.data).reshape(B, T, x.shape[-1])
        return d_x


# ======================================================================
# NPAttention: RoPE + causal + KV-cache, полный backward
# ======================================================================
class NPAttention:
    def __init__(self, d_model, n_heads, gen: WeightGen, drift_scale=0.02, name="attn"):
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = NPDriftingLinear(d_model, 3 * d_model, gen, drift_scale, name + ".qkv")
        self.out = NPDriftingLinear(d_model, d_model, gen, drift_scale, name + ".out")
        self._cache = {}

    def trainable_params(self):
        return self.qkv.trainable_params() + self.out.trainable_params()

    def all_params(self):
        return self.qkv.all_params() + self.out.all_params()

    def forward(self, x, kv_cache=None):
        B, T, C = x.shape
        qkv = self.qkv.forward(x)
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        offset = kv_cache[0].shape[2] if kv_cache is not None else 0
        q, k = _rope_apply(q, k, offset)
        past_len = offset
        if kv_cache is not None:
            k = np.concatenate([kv_cache[0], k], axis=2)
            v = np.concatenate([kv_cache[1], v], axis=2)
        present = (k, v)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale
        Tk = k.shape[2]
        if past_len == 0 and T > 1:
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            scores = np.where(mask[None, None, :, :], -1e9, scores)
        attn = _softmax(scores, axis=-1)
        y = attn @ v
        y_pre = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        out = self.out.forward(y_pre)
        self._cache = {"q": q, "k": k, "v": v, "attn": attn,
                       "past_len": past_len, "T": T, "Tk": Tk, "B": B, "C": C,
                       "causal": bool(past_len == 0 and T > 1)}
        return out, present

    def backward(self, dy):
        c = self._cache
        B, T, C, Tk = c["B"], c["T"], c["C"], c["Tk"]
        d_y = self.out.backward(dy)
        d_y = d_y.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        d_attn = d_y @ c["v"].transpose(0, 1, 3, 2)
        d_v = c["attn"].transpose(0, 1, 3, 2) @ d_y
        scale = 1.0 / math.sqrt(self.head_dim)
        d_scores = c["attn"] * (d_attn - np.sum(d_attn * c["attn"], axis=-1, keepdims=True)) * scale
        if c.get("causal"):
            # обнуляем градиент там, где causal mask запрещал attention
            Tq = d_scores.shape[2]
            causal_mask = np.tril(np.ones((Tq, Tk), dtype=bool))
            d_scores = np.where(causal_mask[None, None, :, :], d_scores, 0.0)
        d_q = d_scores @ c["k"]
        d_k = d_scores.transpose(0, 1, 3, 2) @ c["q"]
        # обратный RoPE
        d_q, d_k_new = _rope_backward(d_q, d_k[:, :, c["past_len"]:, :], c["past_len"])
        d_q = d_q.transpose(0, 2, 1, 3).reshape(B, T, C)
        d_k_new = d_k_new.transpose(0, 2, 1, 3).reshape(B, T, C)
        d_v_new = d_v[:, :, c["past_len"]:, :].transpose(0, 2, 1, 3).reshape(B, T, C)
        d_qkv = np.concatenate([d_q, d_k_new, d_v_new], axis=-1)
        return self.qkv.backward(d_qkv)


# ======================================================================
# NPLayer: attention + shared bus + sparse expert delta
# ======================================================================
class NPLayer:
    def __init__(self, cfg, gen: WeightGen, li=0):
        self.cfg = cfg
        self.attn_norm_w = NumpyArray(gen.ones(cfg.d_model), requires_grad=True, name=f"L{li}.attn_norm")
        self.attn = NPAttention(cfg.d_model, cfg.n_heads, gen, cfg.drift_scale, f"L{li}.attn")
        self.moe_norm_w = NumpyArray(gen.ones(cfg.d_model), requires_grad=True, name=f"L{li}.moe_norm")
        self.bus = NPBusSwiGLU(cfg.d_model, cfg.ffn_mult, gen, cfg.drift_scale, f"L{li}.bus")
        self.router = NPRouter(cfg.d_model, cfg.num_experts, gen, cfg.router_z_loss, f"L{li}.router")
        self.experts = [NPExpertSubnet(cfg, gen, f"L{li}.exp{ei}") for ei in range(cfg.num_experts)]
        self._cache = {}

    def trainable_params(self):
        ps = [p for p in (self.attn_norm_w, self.moe_norm_w) if p.requires_grad]
        ps += self.attn.trainable_params()
        ps += self.bus.trainable_params()
        ps += self.router.trainable_params()
        for e in self.experts:
            ps += e.trainable_params()
        return ps

    def all_params(self):
        ps = [self.attn_norm_w, self.moe_norm_w]
        ps += self.attn.all_params()
        ps += self.bus.all_params()
        ps += self.router.all_params()
        for e in self.experts:
            ps += e.all_params()
        return ps

    def forward(self, x, kv_cache=None):
        xn, rms = _rmsnorm_fwd(x, self.attn_norm_w.data)
        h, present = self.attn.forward(xn, kv_cache)
        x2 = x + h
        zn, rms2 = _rmsnorm_fwd(x2, self.moe_norm_w.data)

        bus_out = self.bus.forward(zn)                 # ОДИН на слой
        probs, idx, aux, usage = self.router.forward(zn, self.cfg.top_k)

        B, T, C = zn.shape
        k = idx.shape[-1]
        flat_z = zn.reshape(B * T, C)
        flat_idx = idx.reshape(B * T, k)
        flat_p = probs.reshape(B * T, k)
        out = np.zeros((B * T, C), dtype=np.float32)
        active = np.unique(flat_idx).tolist()
        dispatch = {}
        for e in active:
            tp, sp = np.where(flat_idx == e)
            if len(tp) == 0:
                continue
            xe = flat_z[tp]
            ye = self.experts[e].forward(xe)
            we = flat_p[tp, sp][:, None]
            out[tp] += ye * we
            dispatch[e] = (tp, sp, we, ye)
        out = out.reshape(B, T, C)
        x3 = x2 + bus_out + out
        self._cache = {"x": x, "x2": x2, "zn": zn, "rms": rms, "rms2": rms2,
                       "idx": idx, "probs": probs, "dispatch": dispatch,
                       "B": B, "T": T, "C": C, "k": k}
        return x3, present, aux, usage

    def backward(self, dy, aux_weight):
        c = self._cache
        B, T, C, k = c["B"], c["T"], c["C"], c["k"]
        N = B * T
        d_out = dy.reshape(N, C)

        d_zn = np.zeros((N, C), dtype=np.float32)
        d_probs = np.zeros((N, k), dtype=np.float32)
        for e, (tp, sp, we, ye) in c["dispatch"].items():
            d_ye = d_out[tp] * we
            d_xe = self.experts[e].backward(d_ye)
            d_zn[tp] += d_xe                      # градиент входа эксперта -> zn
            d_probs[tp, sp] = np.sum(d_out[tp] * ye, axis=-1)
        # --- bus backward ---
        d_zn_bus = self.bus.backward(dy)
        d_zn_full = d_zn.reshape(B, T, C) + d_zn_bus
        # --- router backward ---
        d_zn_router = self.router.backward(d_probs, aux_weight)
        d_zn_total = d_zn_full + d_zn_router
        # --- moe norm ---
        d_x2_moe, dw_moe = _rmsnorm_bwd(d_zn_total, c["x2"], self.moe_norm_w.data, c["rms2"])
        self.moe_norm_w.accumulate_grad(dw_moe)
        d_x2 = dy + d_x2_moe
        # --- attention ---
        d_xn, dw_attn = _rmsnorm_bwd(d_x2, c["x"], self.attn_norm_w.data, c["rms"])
        self.attn_norm_w.accumulate_grad(dw_attn)
        d_h = self.attn.backward(d_xn)
        return d_x2 + d_h


# ======================================================================
# NumpyEMoE
# ======================================================================
class NumpyEMoE:
    def __init__(self, cfg: EMoEConfig, seed=None):
        cfg.validate()
        self.cfg = cfg
        self.gen = WeightGen(cfg.seed if seed is None else seed)
        self.tok_emb = NumpyArray(self.gen.normal((cfg.vocab_size, cfg.d_model)),
                                  requires_grad=True, name="tok_emb")
        self.layers = [NPLayer(cfg, self.gen, li) for li in range(cfg.n_layers)]
        self.norm_w = NumpyArray(self.gen.ones(cfg.d_model), requires_grad=True, name="final_norm")
        if cfg.tie_embeddings:
            self.lm_head = self.tok_emb
        else:
            self.lm_head = NumpyArray(self.gen.normal((cfg.vocab_size, cfg.d_model)),
                                      requires_grad=True, name="lm_head")
        self.last_usage = None
        self.registry = ExpertRegistry()
        self.registry.rebuild_from_numpy(self)
        self._ce_cache = None

    # ---------- параметры ----------
    def all_params(self):
        seen, ps = set(), []
        def add(p):
            if id(p) not in seen:
                seen.add(id(p))
                ps.append(p)
        add(self.tok_emb)
        add(self.norm_w)
        add(self.lm_head)
        for l in self.layers:
            for p in l.all_params():
                add(p)
        return ps

    def trainable_params(self):
        return [p for p in self.all_params() if p.requires_grad]

    def freeze_all(self):
        for p in self.all_params():
            p.requires_grad = False

    def zero_grad(self):
        for p in self.all_params():
            p.zero_grad()

    def set_train_mode(self, mode):
        self.freeze_all()
        if mode == "base":
            for p in self.all_params():
                p.requires_grad = True
            for l in self.layers:
                l.bus.set_frozen(False)
        elif mode == "router":
            for l in self.layers:
                for p in l.router.trainable_params():
                    p.requires_grad = True
                for p in l.router.all_params():
                    p.requires_grad = True
        elif mode == "experts_router":
            for l in self.layers:
                l.bus.set_frozen(True)
                for p in l.router.all_params():
                    p.requires_grad = True
                for e in l.experts:
                    for p in e.all_params():
                        if p.name.endswith(".drift"):
                            p.requires_grad = True
        elif mode == "bus_frozen_experts":
            self.set_train_mode("experts_router")

    def train_single_expert(self, expert_index):
        self.freeze_all()
        for l in self.layers:
            l.bus.set_frozen(True)
            for p in l.router.all_params():
                p.requires_grad = True
            for p in l.experts[expert_index].all_params():
                if p.name.endswith(".drift"):
                    p.requires_grad = True

    def create_expert(self, name="", source="random", copy_from=None, step=0, freeze_others=False):
        idx = self.cfg.num_experts
        for l in self.layers:
            if freeze_others:
                for e in l.experts:
                    e.set_frozen(True)
            new_e = NPExpertSubnet(self.cfg, self.gen, f"L{len(l.experts)}.exp{idx}")
            if source == "copy" and copy_from is not None:
                self._copy_expert_weights(l.experts[int(copy_from)], new_e)
            l.experts.append(new_e)
            l.router.resize(idx + 1, self.gen)
        self.cfg.num_experts = idx + 1
        self.registry.records[idx] = ExpertRecord(
            index=idx, name=name or f"expert_{idx}", source=source,
            created_step=int(step), frozen=False)
        return idx

    def _copy_expert_weights(self, src, dst):
        for sb, db in zip(src.blocks, dst.blocks):
            for sl, dl in zip([sb.coeff_proj, sb.blend1, sb.blend2],
                              [db.coeff_proj, db.blend1, db.blend2]):
                dl.base.data = sl.base.data.copy()
                dl.drift.data = sl.drift.data.copy()
                dl.refresh()

    def remove_expert(self, index):
        if self.cfg.num_experts <= 1:
            raise RuntimeError("Нельзя удалить последнего эксперта.")
        for l in self.layers:
            del l.experts[index]
            l.router.remove_column(index)
        self.cfg.num_experts -= 1
        self.registry.shift_after_removal(index)

    def set_expert_frozen(self, index, frozen):
        for l in self.layers:
            l.experts[index].set_frozen(frozen)
        rec = self.registry.records.get(index)
        if rec:
            rec.frozen = bool(frozen)

    # ---------- forward ----------
    def forward(self, input_ids, targets=None, kv_caches=None):
        input_ids = np.asarray(input_ids, dtype=np.int64)
        B, T = input_ids.shape
        if kv_caches is None:
            kv_caches = [None] * len(self.layers)
        x = self.tok_emb.data[input_ids]
        presents, auxes, usages = [], [], []
        for layer, kc in zip(self.layers, kv_caches):
            x, present, aux, usage = layer.forward(x, kc)
            presents.append(present)
            auxes.append(aux)
            usages.append(usage)
        xn, rms_final = _rmsnorm_fwd(x, self.norm_w.data)
        logits = xn @ self.lm_head.data.T
        self.last_usage = np.stack(usages)
        self.registry.update_usage_numpy(self)
        loss = None
        if targets is not None:
            V = self.cfg.vocab_size
            flat_logits = logits.reshape(-1, V)
            flat_targets = np.asarray(targets, dtype=np.int64).reshape(-1)
            m = flat_logits.max(axis=-1, keepdims=True)
            lse = np.log(np.sum(np.exp(flat_logits - m), axis=-1)) + m.squeeze(-1)
            ce = lse - flat_logits[np.arange(flat_logits.shape[0]), flat_targets]
            aux_mean = float(np.mean(auxes))
            loss = float(ce.mean()) + self.cfg.aux_loss_weight * aux_mean
            self._ce_cache = {"flat_logits": flat_logits, "flat_targets": flat_targets,
                              "logits_shape": logits.shape, "xn": xn, "x_pre_norm": x,
                              "rms_final": rms_final, "aux_mean": aux_mean,
                              "n_tokens": flat_logits.shape[0]}
        return {"logits": logits, "loss": loss, "presents": presents}

    def backward_ce(self):
        c = self._ce_cache
        if c is None:
            raise RuntimeError("Сначала forward с targets.")
        flat_logits = c["flat_logits"]
        flat_targets = c["flat_targets"]
        N = c["n_tokens"]
        probs = _softmax(flat_logits, axis=-1)
        probs[np.arange(N), flat_targets] -= 1.0
        probs /= N
        d_logits = probs.reshape(c["logits_shape"])
        xn = c["xn"]
        flat_xn = xn.reshape(-1, xn.shape[-1])
        d_lm = d_logits.reshape(-1, d_logits.shape[-1]).T @ flat_xn
        self.lm_head.accumulate_grad(d_lm)
        d_xn = d_logits @ self.lm_head.data
        d_x, dw_norm = _rmsnorm_bwd(d_xn, c["x_pre_norm"], self.norm_w.data, c["rms_final"])
        self.norm_w.accumulate_grad(dw_norm)
        aux_weight = self.cfg.aux_loss_weight / len(self.layers)
        dh = d_x
        for layer in reversed(self.layers):
            dh = layer.backward(dh, aux_weight)
        # embedding scatter-add (учитываем tie_embeddings: lm_head == tok_emb)
        tgt = self.lm_head if self.lm_head.requires_grad else self.tok_emb
        if tgt.requires_grad:
            if tgt.grad is None:
                tgt.grad = np.zeros_like(tgt.data)
            np.add.at(tgt.grad, self._last_input_ids, dh)
        return dh

    def adamw_step(self, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, state=None):
        if state is None:
            state = {}
        t = state.get("t", 0) + 1
        state["t"] = t
        b1, b2 = betas
        bc1 = 1 - b1 ** t
        bc2 = 1 - b2 ** t
        for p in self.trainable_params():
            if p.grad is None:
                continue
            g = p.grad
            key = id(p)
            st = state.get(key)
            if st is None:
                st = {"m": np.zeros_like(g), "v": np.zeros_like(g)}
                state[key] = st
            m, v = st["m"], st["v"]
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * (g * g)
            p.data -= lr * ((m / bc1) / (np.sqrt(v / bc2) + eps) + weight_decay * p.data)
            if p.name.endswith(".drift"):
                pass  # refresh ниже
        # обновляем материализованные W_eff у всех drifting-слоёв
        for l in self.layers:
            for lin in (l.attn.qkv, l.attn.out, l.bus.w1, l.bus.w3, l.bus.w2):
                lin.refresh()
            for e in l.experts:
                for b in e.blocks:
                    for lin in (b.coeff_proj, b.blend1, b.blend2):
                        lin.refresh()
        return state

    # ---------- генерация ----------
    @staticmethod
    def _sample(logits_row, temperature=0.8, top_p=0.95, top_k=0, rng=None):
        rng = rng or np.random.default_rng()
        if temperature <= 0:
            return int(np.argmax(logits_row))
        z = logits_row / temperature
        if top_k and top_k > 0:
            k = min(top_k, len(z))
            idx = np.argpartition(-z, k - 1)[:k]
            mask = np.full_like(z, -1e9)
            mask[idx] = z[idx]
            z = mask
        p = _softmax(z)
        if top_p and 0 < top_p < 1:
            order = np.argsort(-p)
            cum = np.cumsum(p[order])
            cut = np.searchsorted(cum, top_p) + 1
            keep = order[:cut]
            mask = np.zeros(len(p), dtype=bool)
            mask[keep] = True
            p = np.where(mask, p, 0.0)
            p /= p.sum() + 1e-9
        return int(rng.choice(len(p), p=p))

    def generate(self, input_ids, max_new_tokens=128, temperature=0.8, top_p=0.95,
                 top_k=0, stop_sequences=None, decoder=None, token_callback=None,
                 stop_flag=None, rng=None, **kwargs):
        ids = np.asarray(input_ids, dtype=np.int64).reshape(1, -1)
        prompt_len = ids.shape[1]
        kv_caches = None
        generated = 0
        stop_reason = "max_tokens"
        meta_text = ""
        rng = rng or np.random.default_rng()
        for _ in range(int(max_new_tokens)):
            if stop_flag is not None and stop_flag():
                stop_reason = "user_stop"
                break
            inp = ids if kv_caches is None else ids[:, -1:]
            out = self.forward(inp, kv_caches=kv_caches)
            kv_caches = out["presents"]
            nxt = self._sample(out["logits"][0, -1, :], temperature, top_p, top_k, rng)
            ids = np.concatenate([ids, [[nxt]]], axis=1)
            generated += 1
            if token_callback is not None:
                token_callback(nxt, generated, ids)
            if nxt == self.cfg.eos_id:
                stop_reason = "eos"
                break
            if stop_sequences and decoder is not None:
                txt = decoder(ids[0, prompt_len:])
                cut, hit = _cut_at_sequence(txt, stop_sequences)
                if hit:
                    meta_text = cut
                    stop_reason = "stop_seq"
                    break
        if not meta_text and decoder is not None:
            meta_text = decoder(ids[0, prompt_len:])
        return ids, generated, {"stop_reason": stop_reason, "text": meta_text}

    # ---------- сериализация ----------
    def state_dict(self):
        sd = {"tok_emb": self.tok_emb.data, "norm_w": self.norm_w.data}
        if not self.cfg.tie_embeddings:
            sd["lm_head"] = self.lm_head.data
        for li, l in enumerate(self.layers):
            sd[f"L{li}_attn_norm"] = l.attn_norm_w.data
            sd[f"L{li}_moe_norm"] = l.moe_norm_w.data
            sd[f"L{li}_gate"] = l.router.gate.data
            for nm, lin in [("qkv", l.attn.qkv), ("out", l.attn.out),
                            ("bus_w1", l.bus.w1), ("bus_w3", l.bus.w3), ("bus_w2", l.bus.w2)]:
                sd[f"L{li}_{nm}_base"] = lin.base.data
                sd[f"L{li}_{nm}_drift"] = lin.drift.data
            for ei, e in enumerate(l.experts):
                for bi, b in enumerate(e.blocks):
                    for nm, lin in [("coeff", b.coeff_proj), ("blend1", b.blend1), ("blend2", b.blend2)]:
                        sd[f"L{li}_E{ei}_B{bi}_{nm}_base"] = lin.base.data
                        sd[f"L{li}_E{ei}_B{bi}_{nm}_drift"] = lin.drift.data
        return sd

    def save(self, path, tokenizer_path=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = self.state_dict()
        np.savez_compressed(str(path), **sd)
        meta = {"format": "emoe_numpy_v6_busA", "config": self.cfg.to_dict(),
                "registry": self.registry.state_dict(),
                "tokenizer_path": str(tokenizer_path) if tokenizer_path else None,
                "array_keys": list(sd.keys()), "saved_at": time.time()}
        path.with_suffix(".meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def load(path):
        path = Path(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        cfg = EMoEConfig.from_dict(meta["config"])
        cfg.backend = "numpy"
        model = NumpyEMoE(cfg)
        data = np.load(str(path), allow_pickle=False)
        model.tok_emb.data = data["tok_emb"].astype(np.float32)
        model.norm_w.data = data["norm_w"].astype(np.float32)
        if not cfg.tie_embeddings:
            model.lm_head.data = data["lm_head"].astype(np.float32)
        for li, l in enumerate(model.layers):
            l.attn_norm_w.data = data[f"L{li}_attn_norm"]
            l.moe_norm_w.data = data[f"L{li}_moe_norm"]
            l.router.gate.data = data[f"L{li}_gate"]
            for nm, lin in [("qkv", l.attn.qkv), ("out", l.attn.out),
                            ("bus_w1", l.bus.w1), ("bus_w3", l.bus.w3), ("bus_w2", l.bus.w2)]:
                lin.base.data = data[f"L{li}_{nm}_base"]
                lin.drift.data = data[f"L{li}_{nm}_drift"]
                lin.refresh()
            for ei, e in enumerate(l.experts):
                for bi, b in enumerate(e.blocks):
                    for nm, lin in [("coeff", b.coeff_proj), ("blend1", b.blend1), ("blend2", b.blend2)]:
                        lin.base.data = data[f"L{li}_E{ei}_B{bi}_{nm}_base"]
                        lin.drift.data = data[f"L{li}_E{ei}_B{bi}_{nm}_drift"]
                        lin.refresh()
        model.registry.load_state_dict(meta.get("registry", []))
        return model, meta


def _cut_at_sequence(text, seqs):
    pos, hit = len(text), False
    for s in seqs:
        if not s:
            continue
        i = text.find(s)
        if i != -1 and i < pos:
            pos, hit = i, True
    return (text[:pos].rstrip(), True) if hit else (text, False)


# ======================================================================
# Реестр экспертов
# ======================================================================
@dataclass
class ExpertRecord:
    index: int
    name: str = ""
    source: str = "initial"
    created_step: int = 0
    frozen: bool = False
    usage: float = 0.0
    trained_on: str = ""
    saved_path: str = ""


class ExpertRegistry:
    def __init__(self):
        self.records: Dict[int, ExpertRecord] = {}

    def rebuild_from_numpy(self, model):
        n = model.cfg.num_experts
        old = dict(self.records)
        self.records = {}
        for ei in range(n):
            rec = old.get(ei) or ExpertRecord(
                index=ei, name=f"expert_{ei}",
                source="initial" if ei < model.cfg.initial_experts else "random")
            rec.index = ei
            self.records[ei] = rec

    def rebuild_from_torch(self, model, step=0):
        n = model.num_experts
        old = dict(self.records)
        self.records = {}
        for ei in range(n):
            frozen = all(not p.requires_grad for l in model.layers
                         for p in l.experts[ei].parameters())
            rec = old.get(ei) or ExpertRecord(
                index=ei, name=f"expert_{ei}",
                source="initial" if ei < model.cfg.initial_experts else "random",
                created_step=0, frozen=frozen)
            rec.index = ei
            rec.frozen = frozen
            self.records[ei] = rec

    def rename(self, idx, name):
        if idx in self.records:
            self.records[idx].name = name

    def update_usage_numpy(self, model):
        if model.last_usage is None:
            return
        mean = model.last_usage.mean(0)
        for ei, rec in self.records.items():
            if ei < mean.shape[0]:
                rec.usage = float(mean[ei])

    def update_usage_torch(self, model):
        if model.last_usage is None:
            return
        mean = model.last_usage.mean(0)
        for ei, rec in self.records.items():
            if ei < mean.size(0):
                rec.usage = float(mean[ei])

    def shift_after_removal(self, removed_idx):
        new = {}
        for k, rec in self.records.items():
            if k == removed_idx:
                continue
            nk = k - 1 if k > removed_idx else k
            rec.index = nk
            new[nk] = rec
        self.records = new

    def to_list(self):
        return [asdict(r) for k, r in sorted(self.records.items())]

    def state_dict(self):
        return self.to_list()

    def load_state_dict(self, data):
        self.records = {}
        if isinstance(data, list):
            for v in data:
                self.records[int(v["index"])] = ExpertRecord(**v)
        elif isinstance(data, dict):
            for key, v in data.items():
                try:
                    ei = int(key.split("_E")[1])
                except Exception:
                    continue
                self.records[ei] = ExpertRecord(
                    index=ei, name=v.get("label", f"expert_{ei}"),
                    frozen=bool(v.get("frozen", False)),
                    created_step=int(v.get("added_at_step", 0)),
                    usage=float(v.get("usage", 0.0)))


# ======================================================================
# TORCH-БЭКЕНД (зеркальный, вариант A)
# ======================================================================
if HAS_TORCH:
    class TorchDriftingLinear(nn.Module):
        def __init__(self, in_f, out_f, drift_scale=0.02):
            super().__init__()
            self.base = nn.Parameter(torch.zeros(out_f, in_f), requires_grad=False)
            self.drift = nn.Parameter(torch.zeros(out_f, in_f))
            self.drift_scale = float(drift_scale)

        def forward(self, x):
            w = self.base + self.drift_scale * torch.tanh(self.drift)
            return F.linear(x, w)

    class TorchBusSwiGLU(nn.Module):
        def __init__(self, d_model, ffn_mult, drift_scale=0.02):
            super().__init__()
            h = d_model * ffn_mult
            self.w1 = TorchDriftingLinear(d_model, h, drift_scale)
            self.w3 = TorchDriftingLinear(d_model, h, drift_scale)
            self.w2 = TorchDriftingLinear(h, d_model, drift_scale)

        def set_frozen(self, frozen):
            for lin in (self.w1, self.w3, self.w2):
                lin.drift.requires_grad_(not frozen)

        def forward(self, x):
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class TorchAssocDelta(nn.Module):
        def __init__(self, d_model, ffn_mult, rank, drift_scale=0.02):
            super().__init__()
            h = d_model * ffn_mult
            self.coeff_proj = TorchDriftingLinear(d_model, rank, drift_scale)
            self.blend1 = TorchDriftingLinear(rank, h, drift_scale)
            self.blend2 = TorchDriftingLinear(h, d_model, drift_scale)

        def forward(self, x):
            return self.blend2(F.silu(self.blend1(self.coeff_proj(x))))

    class TorchExpertSubnet(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.blocks = nn.ModuleList([
                TorchAssocDelta(cfg.d_model, cfg.ffn_mult, cfg.assoc_rank, cfg.drift_scale)
                for _ in range(cfg.expert_depth)])

        def set_frozen(self, frozen):
            for b in self.blocks:
                for lin in (b.coeff_proj, b.blend1, b.blend2):
                    lin.drift.requires_grad_(not frozen)

        def forward(self, x):
            for b in self.blocks:
                x = x + b(x)
            return x

    class TorchRouter(nn.Module):
        def __init__(self, cfg, num_experts):
            super().__init__()
            self.gate = nn.Linear(cfg.d_model, num_experts, bias=False)
            self.top_k = cfg.top_k
            self.z_loss = cfg.router_z_loss

        def resize(self, new_n, init_tensor=None):
            old = self.gate
            n = old.out_features
            if new_n == n:
                return
            new = nn.Linear(old.in_features, new_n, bias=False).to(
                device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                m = min(n, new_n)
                new.weight[:m].copy_(old.weight[:m])
                if new_n > n and init_tensor is not None:
                    new.weight[n:].copy_(init_tensor)
            self.gate = new

        def remove_column(self, idx):
            old = self.gate
            keep = [i for i in range(old.out_features) if i != idx]
            new = nn.Linear(old.in_features, len(keep), bias=False).to(
                device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                new.weight.copy_(old.weight[keep])
            self.gate = new

        def forward(self, x):
            # gate в dtype входа (совместимость с .double() для parity-тестов);
            # softmax/aux — во float32 для численного совпадения с numpy-бэкендом
            if self.gate.weight.dtype != x.dtype:
                logits = F.linear(x, self.gate.weight.to(x.dtype))
            else:
                logits = self.gate(x)
            lf = logits.float()
            E = logits.size(-1)
            k = min(self.top_k, E)
            vals, idx = torch.topk(lf, k, dim=-1)
            probs = F.softmax(vals, dim=-1).to(x.dtype)
            importance = F.softmax(lf, dim=-1).mean(dim=(0, 1))
            load = torch.zeros_like(importance)
            load.scatter_add_(0, idx.reshape(-1),
                              torch.ones(idx.numel(), device=logits.device, dtype=importance.dtype))
            load = load / max(1, idx.numel())
            aux = E * torch.sum(importance * load)
            if self.z_loss > 0:
                aux = aux + self.z_loss * torch.logsumexp(lf, dim=-1).pow(2).mean()
            usage = (load * E / k).detach()
            return probs, idx, aux, usage

    def _torch_rope(q, k, offset=0):
        _, _, t, d = q.shape
        pos = torch.arange(offset, offset + t, device=q.device, dtype=torch.float32)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=q.device, dtype=torch.float32) / d))
        freqs = torch.outer(pos, inv_freq)
        cos = torch.repeat_interleave(freqs.cos(), 2, -1)[None, None]
        sin = torch.repeat_interleave(freqs.sin(), 2, -1)[None, None]

        def rot(x):
            return torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)

        qf, kf = q.float(), k.float()
        return ((qf * cos + rot(qf) * sin).to(q.dtype),
                (kf * cos + rot(kf) * sin).to(k.dtype))

    class TorchAttention(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.n_heads = cfg.n_heads
            self.head_dim = cfg.d_model // cfg.n_heads
            self.dropout = cfg.dropout
            self.qkv = TorchDriftingLinear(cfg.d_model, 3 * cfg.d_model, cfg.drift_scale)
            self.out = TorchDriftingLinear(cfg.d_model, cfg.d_model, cfg.drift_scale)

        def forward(self, x, past_kv=None, use_cache=False):
            b, t, c = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            offset = past_kv[0].size(2) if past_kv is not None else 0
            q, k = _torch_rope(q, k, offset)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            present = (k, v) if use_cache else None
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0,
                is_causal=(past_kv is None and t > 1))
            return self.out(y.transpose(1, 2).contiguous().view(b, t, c)), present

    class TorchRMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return xf.to(x.dtype) * self.weight

    class TorchLayer(nn.Module):
        def __init__(self, cfg, num_experts):
            super().__init__()
            self.attn_norm = TorchRMSNorm(cfg.d_model)
            self.attn = TorchAttention(cfg)
            self.moe_norm = TorchRMSNorm(cfg.d_model)
            self.bus = TorchBusSwiGLU(cfg.d_model, cfg.ffn_mult, cfg.drift_scale)
            self.router = TorchRouter(cfg, num_experts)
            self.experts = nn.ModuleList([TorchExpertSubnet(cfg) for _ in range(num_experts)])

        def forward(self, x, past_kv=None, use_cache=False):
            h, present = self.attn(self.attn_norm(x), past_kv, use_cache)
            x = x + h
            z = self.moe_norm(x)
            bus_out = self.bus(z)
            w, idx, aux, usage = self.router(z)
            b, t, c = z.shape
            k = idx.size(-1)
            fx = z.reshape(b * t, c)
            fi = idx.reshape(b * t, k)
            fw = w.reshape(b * t, k)
            out = torch.zeros_like(fx)
            for e in torch.unique(fi).detach().cpu().tolist():
                tp, sp = (fi == int(e)).nonzero(as_tuple=True)
                ye = self.experts[int(e)](fx[tp]).to(out.dtype)
                we = fw[tp, sp].unsqueeze(-1).to(out.dtype)
                out.index_add_(0, tp, ye * we)
            return x + bus_out + out.view(b, t, c), present, aux, usage

    class TorchEMoE(nn.Module):
        def __init__(self, cfg: EMoEConfig, seed=None):
            super().__init__()
            cfg.validate()
            self.cfg = cfg
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.drop = nn.Dropout(cfg.dropout)
            self.layers = nn.ModuleList([TorchLayer(cfg, cfg.num_experts) for _ in range(cfg.n_layers)])
            self.norm = TorchRMSNorm(cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self._init_from_gen(WeightGen(cfg.seed if seed is None else seed))
            if cfg.tie_embeddings:
                self.lm_head.weight = self.tok_emb.weight
            self.last_usage = None
            self.registry = ExpertRegistry()
            self.registry.rebuild_from_torch(self)

        def _init_from_gen(self, gen: WeightGen):
            """Тот же порядок вызовов gen, что и в NumpyEMoE => бит-в-бит веса."""
            def setlin(lin, shape):
                with torch.no_grad():
                    lin.base.copy_(torch.from_numpy(gen.normal(shape)))
                    lin.drift.zero_()
            with torch.no_grad():
                self.tok_emb.weight.copy_(torch.from_numpy(gen.normal((self.cfg.vocab_size, self.cfg.d_model))))
            for l in self.layers:
                with torch.no_grad():
                    l.attn_norm.weight.copy_(torch.from_numpy(gen.ones(self.cfg.d_model)))
                setlin(l.attn.qkv, (3 * self.cfg.d_model, self.cfg.d_model))
                setlin(l.attn.out, (self.cfg.d_model, self.cfg.d_model))
                with torch.no_grad():
                    l.moe_norm.weight.copy_(torch.from_numpy(gen.ones(self.cfg.d_model)))
                h = self.cfg.d_model * self.cfg.ffn_mult
                setlin(l.bus.w1, (h, self.cfg.d_model))
                setlin(l.bus.w3, (h, self.cfg.d_model))
                setlin(l.bus.w2, (self.cfg.d_model, h))
                with torch.no_grad():
                    l.router.gate.weight.copy_(torch.from_numpy(
                        gen.normal((self.cfg.num_experts, self.cfg.d_model))))
                for e in l.experts:
                    for b in e.blocks:
                        r = self.cfg.assoc_rank
                        setlin(b.coeff_proj, (r, self.cfg.d_model))
                        setlin(b.blend1, (h, r))
                        setlin(b.blend2, (self.cfg.d_model, h))
            with torch.no_grad():
                self.norm.weight.copy_(torch.from_numpy(gen.ones(self.cfg.d_model)))
            if not self.cfg.tie_embeddings:
                with torch.no_grad():
                    self.lm_head.weight.copy_(torch.from_numpy(
                        gen.normal((self.cfg.vocab_size, self.cfg.d_model))))

        @property
        def num_experts(self):
            return self.layers[0].router.gate.out_features

        @property
        def device(self):
            return next(self.parameters()).device

        def freeze_all(self):
            for p in self.parameters():
                p.requires_grad_(False)

        def set_train_mode(self, mode):
            self.freeze_all()
            if mode == "base":
                for p in self.parameters():
                    p.requires_grad_(True)
                for l in self.layers:
                    l.bus.set_frozen(False)
            elif mode == "router":
                for l in self.layers:
                    for p in l.router.parameters():
                        p.requires_grad_(True)
            elif mode in ("experts_router", "bus_frozen_experts"):
                for l in self.layers:
                    l.bus.set_frozen(True)
                    for p in l.router.parameters():
                        p.requires_grad_(True)
                    for e in l.experts:
                        for b in e.blocks:
                            for lin in (b.coeff_proj, b.blend1, b.blend2):
                                lin.drift.requires_grad_(True)

        def train_single_expert(self, expert_index):
            self.freeze_all()
            for l in self.layers:
                l.bus.set_frozen(True)
                for p in l.router.parameters():
                    p.requires_grad_(True)
                for b in l.experts[expert_index].blocks:
                    for lin in (b.coeff_proj, b.blend1, b.blend2):
                        lin.drift.requires_grad_(True)

        def create_expert(self, name="", source="random", copy_from=None, step=0, freeze_others=False):
            idx = self.num_experts
            gen = WeightGen(self.cfg.seed + 100000 + idx)
            for l in self.layers:
                if freeze_others:
                    for e in l.experts:
                        e.set_frozen(True)
                ref = l.router.gate.weight
                new_e = TorchExpertSubnet(self.cfg).to(device=ref.device, dtype=ref.dtype)
                h = self.cfg.d_model * self.cfg.ffn_mult
                r = self.cfg.assoc_rank
                with torch.no_grad():
                    for b in new_e.blocks:
                        b.coeff_proj.base.copy_(torch.from_numpy(gen.normal((r, self.cfg.d_model))).to(ref))
                        b.blend1.base.copy_(torch.from_numpy(gen.normal((h, r))).to(ref))
                        b.blend2.base.copy_(torch.from_numpy(gen.normal((self.cfg.d_model, h))).to(ref))
                if source == "copy" and copy_from is not None:
                    new_e.load_state_dict(l.experts[int(copy_from)].state_dict())
                l.experts.append(new_e)
                extra = torch.from_numpy(gen.normal((1, self.cfg.d_model), std=0.005) - 1.0).to(ref)
                l.router.resize(idx + 1, extra)
            self.cfg.num_experts = idx + 1
            self.registry.records[idx] = ExpertRecord(
                index=idx, name=name or f"expert_{idx}", source=source,
                created_step=int(step), frozen=False)
            return idx

        def remove_expert(self, index):
            if self.num_experts <= 1:
                raise RuntimeError("Нельзя удалить последнего эксперта.")
            for l in self.layers:
                mods = list(l.experts)
                del mods[index]
                l.experts = nn.ModuleList(mods)
                l.router.remove_column(index)
            self.cfg.num_experts -= 1
            self.registry.shift_after_removal(index)

        def set_expert_frozen(self, index, frozen):
            for l in self.layers:
                l.experts[index].set_frozen(frozen)
            rec = self.registry.records.get(index)
            if rec:
                rec.frozen = bool(frozen)

        def forward(self, input_ids, targets=None, past_kvs=None, use_cache=False):
            if past_kvs is None:
                past_kvs = [None] * len(self.layers)
            x = self.drop(self.tok_emb(input_ids))
            presents, auxes, usages = [], [], []
            for layer, past in zip(self.layers, past_kvs):
                x, present, aux, usage = layer(x, past, use_cache)
                presents.append(present)
                auxes.append(aux)
                usages.append(usage)
            logits = self.lm_head(self.norm(x))
            self.last_usage = torch.stack(usages)
            self.registry.update_usage_torch(self)
            loss = None
            if targets is not None:
                ce = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size).float(),
                                     targets.reshape(-1))
                loss = ce + self.cfg.aux_loss_weight * torch.stack(auxes).mean()
            return {"logits": logits, "loss": loss,
                    "presents": presents if use_cache else None}

        @torch.no_grad()
        def generate(self, input_ids, max_new_tokens=128, temperature=0.8, top_p=0.95,
                     top_k=0, stop_sequences=None, decoder=None, token_callback=None,
                     stop_flag=None, **kwargs):
            self.eval()
            ids = input_ids.to(self.device)
            prompt_len = ids.size(1)
            past, generated = None, 0
            stop_reason, meta_text = "max_tokens", ""
            for _ in range(int(max_new_tokens)):
                if stop_flag is not None and stop_flag():
                    stop_reason = "user_stop"
                    break
                out = self.forward(ids if past is None else ids[:, -1:],
                                   past_kvs=past, use_cache=True)
                past = out["presents"]
                logits = out["logits"][:, -1, :].float()
                if temperature <= 0:
                    nxt = logits.argmax(-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k and top_k > 0:
                        k = min(top_k, logits.size(-1))
                        vals, _ = torch.topk(logits, k, -1)
                        logits = logits.masked_fill(logits < vals[:, -1:], -float("inf"))
                    probs = F.softmax(logits, -1)
                    if top_p and 0 < top_p < 1:
                        sp, si = torch.sort(probs, descending=True, dim=-1)
                        remove = torch.cumsum(sp, -1) > top_p
                        remove[:, 1:] = remove[:, :-1].clone()
                        remove[:, 0] = False
                        sp = sp.masked_fill(remove, 0.0)
                        sp = sp / sp.sum(-1, keepdim=True).clamp_min(1e-9)
                        nxt = si.gather(-1, torch.multinomial(sp, 1))
                    else:
                        nxt = torch.multinomial(probs, 1)
                ids = torch.cat([ids, nxt], 1)
                generated += 1
                if token_callback is not None:
                    token_callback(int(nxt.item()), generated, ids)
                if bool((nxt == self.cfg.eos_id).all()):
                    stop_reason = "eos"
                    break
                if stop_sequences and decoder is not None:
                    txt = decoder(ids[0, prompt_len:])
                    cut, hit = _cut_at_sequence(txt, stop_sequences)
                    if hit:
                        meta_text = cut
                        stop_reason = "stop_seq"
                        break
            if not meta_text and decoder is not None:
                meta_text = decoder(ids[0, prompt_len:])
            return ids, generated, {"stop_reason": stop_reason, "text": meta_text}

        def save(self, path, tokenizer_path=None):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"format": "emoe_torch_v6_busA", "config": self.cfg.to_dict(),
                        "state_dict": self.state_dict(),
                        "registry": self.registry.state_dict(),
                        "tokenizer_path": str(tokenizer_path) if tokenizer_path else None}, path)

        @staticmethod
        def load(path):
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            cfg = EMoEConfig.from_dict(ckpt["config"])
            cfg.backend = "torch"
            model = TorchEMoE(cfg)
            model.load_state_dict(ckpt["state_dict"], strict=False)
            model.registry.load_state_dict(ckpt.get("registry", []))
            return model, ckpt


# ======================================================================
# Фабрика
# ======================================================================
def make_model(cfg: EMoEConfig):
    backend = cfg.resolve_backend()
    if backend == "torch":
        return TorchEMoE(cfg), "torch"
    return NumpyEMoE(cfg), "numpy"


# ======================================================================
# Конвертеры torch <-> numpy
# ======================================================================
def _np_state_to_torch(sd_np, cfg):
    """Маппинг плоских numpy-ключей в state_dict TorchEMoE."""
    out = {}
    out["tok_emb.weight"] = torch.from_numpy(sd_np["tok_emb"])
    out["norm.weight"] = torch.from_numpy(sd_np["norm_w"])
    if not cfg.tie_embeddings and "lm_head" in sd_np:
        out["lm_head.weight"] = torch.from_numpy(sd_np["lm_head"])
    for li in range(cfg.n_layers):
        out[f"layers.{li}.attn_norm.weight"] = torch.from_numpy(sd_np[f"L{li}_attn_norm"])
        out[f"layers.{li}.moe_norm.weight"] = torch.from_numpy(sd_np[f"L{li}_moe_norm"])
        out[f"layers.{li}.router.gate.weight"] = torch.from_numpy(sd_np[f"L{li}_gate"])
        for nm, mod in [("qkv", "attn.qkv"), ("out", "attn.out"),
                        ("bus_w1", "bus.w1"), ("bus_w3", "bus.w3"), ("bus_w2", "bus.w2")]:
            out[f"layers.{li}.{mod}.base"] = torch.from_numpy(sd_np[f"L{li}_{nm}_base"])
            out[f"layers.{li}.{mod}.drift"] = torch.from_numpy(sd_np[f"L{li}_{nm}_drift"])
        for ei in range(cfg.num_experts):
            for bi in range(cfg.expert_depth):
                for nm, mod in [("coeff", "coeff_proj"), ("blend1", "blend1"), ("blend2", "blend2")]:
                    pre = f"L{li}_E{ei}_B{bi}_{nm}"
                    out[f"layers.{li}.experts.{ei}.blocks.{bi}.{mod}.base"] = torch.from_numpy(sd_np[pre + "_base"])
                    out[f"layers.{li}.experts.{ei}.blocks.{bi}.{mod}.drift"] = torch.from_numpy(sd_np[pre + "_drift"])
    return out


def convert_numpy_to_torch(npz_path, pt_path):
    if not HAS_TORCH:
        raise DependencyError("torch нужен для конвертации в .pt")
    npz_path = Path(npz_path)
    meta = json.loads(npz_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    cfg = EMoEConfig.from_dict(meta["config"])
    cfg.backend = "torch"
    data = np.load(str(npz_path), allow_pickle=False)
    sd_np = {k: data[k].astype(np.float32) for k in data.files}
    model = TorchEMoE(cfg)
    model.load_state_dict(_np_state_to_torch(sd_np, cfg), strict=False)
    model.save(pt_path, meta.get("tokenizer_path"))
    return pt_path


def convert_torch_to_numpy(pt_path, npz_path):
    if not HAS_TORCH:
        raise DependencyError("torch нужен для чтения .pt")
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg = EMoEConfig.from_dict(ckpt["config"])
    cfg.backend = "numpy"
    model = NumpyEMoE(cfg)
    tsd = ckpt["state_dict"]
    def cp(name, arr):
        return arr.detach().cpu().numpy().astype(np.float32)
    model.tok_emb.data = cp("tok_emb.weight", tsd["tok_emb.weight"])
    model.norm_w.data = cp("norm.weight", tsd["norm.weight"])
    if not cfg.tie_embeddings and "lm_head.weight" in tsd:
        model.lm_head.data = cp("lm_head.weight", tsd["lm_head.weight"])
    for li, l in enumerate(model.layers):
        l.attn_norm_w.data = cp("", tsd[f"layers.{li}.attn_norm.weight"])
        l.moe_norm_w.data = cp("", tsd[f"layers.{li}.moe_norm.weight"])
        l.router.gate.data = cp("", tsd[f"layers.{li}.router.gate.weight"])
        for nm, lin in [("qkv", l.attn.qkv), ("out", l.attn.out),
                        ("bus_w1", l.bus.w1), ("bus_w3", l.bus.w3), ("bus_w2", l.bus.w2)]:
            mod = {"qkv": "attn.qkv", "out": "attn.out", "bus_w1": "bus.w1",
                   "bus_w3": "bus.w3", "bus_w2": "bus.w2"}[nm]
            lin.base.data = cp("", tsd[f"layers.{li}.{mod}.base"])
            lin.drift.data = cp("", tsd[f"layers.{li}.{mod}.drift"])
            lin.refresh()
        for ei, e in enumerate(l.experts):
            for bi, b in enumerate(e.blocks):
                for nm, lin in [("coeff", b.coeff_proj), ("blend1", b.blend1), ("blend2", b.blend2)]:
                    mod = {"coeff": "coeff_proj", "blend1": "blend1", "blend2": "blend2"}[nm]
                    pre = f"layers.{li}.experts.{ei}.blocks.{bi}.{mod}"
                    lin.base.data = cp("", tsd[pre + ".base"])
                    lin.drift.data = cp("", tsd[pre + ".drift"])
                    lin.refresh()
    model.registry.load_state_dict(ckpt.get("registry", []))
    model.save(npz_path, ckpt.get("tokenizer_path"))
    return npz_path


# ======================================================================
# Обучение
# ======================================================================
def train_step_numpy(model, x, y, optimizer_state, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01):
    model.zero_grad()
    model._last_input_ids = np.asarray(x, dtype=np.int64)
    out = model.forward(x, targets=y)
    loss = out["loss"]
    model.backward_ce()
    optimizer_state = model.adamw_step(lr=lr, betas=betas, weight_decay=weight_decay,
                                       state=optimizer_state)
    return loss, optimizer_state


def train_numpy(model, tokenizer, texts, steps=1000, block_size=256, lr=3e-4,
                betas=(0.9, 0.95), weight_decay=0.01, log_every=10, callback=None,
                stop_flag=None, seed=0):
    streams = []
    for text in texts:
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        if len(ids) >= 2:
            streams.append(np.asarray(ids, dtype=np.int64))
    if not streams:
        raise RuntimeError("Dataset пуст.")
    rng = np.random.default_rng(seed)
    opt_state = {}
    losses, seen = [], 0
    t0 = time.time()
    need = block_size + 1
    for step in range(1, int(steps) + 1):
        if stop_flag is not None and stop_flag():
            break
        stream = streams[rng.integers(len(streams))]
        if len(stream) <= need:
            chunk = np.zeros(need, dtype=np.int64)
            chunk[:len(stream)] = stream
        else:
            start = rng.integers(0, len(stream) - need)
            chunk = stream[start:start + need]
        x = chunk[:-1][None, :]
        y = chunk[1:][None, :]
        loss, opt_state = train_step_numpy(model, x, y, opt_state, lr, betas, weight_decay)
        losses.append(loss)
        seen += x.size
        if callback and (step % log_every == 0 or step == 1):
            elapsed = max(1e-6, time.time() - t0)
            callback({"event": "step", "step": step, "loss": loss, "lr": lr,
                      "tokens_seen": seen, "tokens_per_sec_train": seen / elapsed,
                      "expert_usage": (model.last_usage.mean(0).tolist()
                                       if model.last_usage is not None else None)})
    return {"steps_done": len(losses), "last_loss": losses[-1] if losses else None,
            "tokens_seen": seen}


def benchmark_numpy(model, vocab_size, block_size=128, steps=20):
    opt_state = {}
    rng = np.random.default_rng(0)
    x = rng.integers(0, vocab_size, (1, block_size)).astype(np.int64)
    y = rng.integers(0, vocab_size, (1, block_size)).astype(np.int64)
    for _ in range(2):
        train_step_numpy(model, x, y, opt_state)
    t0 = time.time()
    for _ in range(steps):
        train_step_numpy(model, x, y, opt_state)
    elapsed = time.time() - t0
    return {"tok_per_sec": block_size * steps / elapsed,
            "ms_per_step": elapsed / steps * 1000,
            "block_size": block_size, "steps": steps}


def benchmark_inference_numpy(model, vocab_size, prompt_len=8, new_tokens=64):
    rng = np.random.default_rng(0)
    ids = rng.integers(0, vocab_size, (1, prompt_len)).astype(np.int64)
    t0 = time.time()
    _, gen, _ = model.generate(ids, max_new_tokens=new_tokens, temperature=0.0)
    elapsed = time.time() - t0
    return {"tok_per_sec": gen / max(1e-6, elapsed), "generated": gen}


# ======================================================================
# Проверка паритета градиентов (критерий приёмки №2)
# ======================================================================
def check_gradient_parity(seed=42, d_model=32, n_heads=4, n_layers=1, num_experts=2,
                          top_k=1, expert_depth=1, ffn_mult=2, assoc_rank=4,
                          vocab_size=64, block_size=8, tol=1e-5):
    if not HAS_TORCH:
        raise DependencyError("torch нужен для проверки паритета.")
    cfg = EMoEConfig(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                     n_layers=n_layers, num_experts=num_experts, initial_experts=num_experts,
                     top_k=top_k, expert_depth=expert_depth, ffn_mult=ffn_mult,
                     assoc_rank=assoc_rank, tie_embeddings=False, seed=seed,
                     aux_loss_weight=0.01, router_z_loss=1e-4)
    np_model = NumpyEMoE(cfg, seed=seed)
    th_model = TorchEMoE(cfg, seed=seed).double()
    # переводим numpy в float64 для точного сравнения
    for p in np_model.all_params():
        p.data = p.data.astype(np.float64)
    for l in np_model.layers:
        for lin in (l.attn.qkv, l.attn.out, l.bus.w1, l.bus.w3, l.bus.w2):
            lin.refresh()
        for e in l.experts:
            for b in e.blocks:
                for lin in (b.coeff_proj, b.blend1, b.blend2):
                    lin.refresh()
    rng = np.random.default_rng(7)
    x = rng.integers(0, vocab_size, (1, block_size)).astype(np.int64)
    y = rng.integers(0, vocab_size, (1, block_size)).astype(np.int64)
    # numpy
    np_model.zero_grad()
    np_model._last_input_ids = x
    out_np = np_model.forward(x, targets=y)
    np_model.backward_ce()
    # torch
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y)
    out_th = th_model(xt, targets=yt)
    out_th["loss"].backward()
    loss_diff = abs(float(out_np["loss"]) - float(out_th["loss"].item()))
    # сравниваем градиенты drift по всем слоям
    max_diff = 0.0
    details = []
    for li, (nl, tl) in enumerate(zip(np_model.layers, th_model.layers)):
        pairs = [(nl.attn.qkv.drift, tl.attn.qkv.drift),
                 (nl.attn.out.drift, tl.attn.out.drift),
                 (nl.bus.w1.drift, tl.bus.w1.drift),
                 (nl.bus.w2.drift, tl.bus.w2.drift),
                 (nl.router.gate, tl.router.gate.weight)]
        for ei, (ne, te) in enumerate(zip(nl.experts, tl.experts)):
            for bi, (nb, tb) in enumerate(zip(ne.blocks, te.blocks)):
                pairs += [(nb.coeff_proj.drift, tb.coeff_proj.drift),
                          (nb.blend2.drift, tb.blend2.drift)]
        for np_p, th_p in pairs:
            if np_p.grad is None or th_p.grad is None:
                continue
            diff = float(np.max(np.abs(np_p.grad - th_p.grad.detach().numpy())))
            max_diff = max(max_diff, diff)
            details.append((np_p.name, diff))
    ok = loss_diff < tol and max_diff < tol
    return {"ok": ok, "loss_diff": loss_diff, "max_grad_diff": max_diff,
            "details": details}


# ======================================================================
# Curriculum / Ratings / SelfPlay
# ======================================================================
@dataclass
class CurriculumStage:
    name: str
    paths: List[str]
    steps: int
    lr: float = 3e-4
    mode: str = "experts_router"


class RatingsStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, prompt, response, rating, comment="", source="chat"):
        rec = {"ts": time.time(), "prompt": prompt, "response": response,
               "rating": int(rating), "comment": comment, "source": source}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def load_all(self):
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def delete(self, indices):
        all_r = self.load_all()
        keep = [r for i, r in enumerate(all_r) if i not in set(indices)]
        with open(self.path, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def export(self, path):
        all_r = self.load_all()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_r),
                              encoding="utf-8")
        return len(all_r)

    def build_chosen_only(self):
        return [{"prompt": r["prompt"], "response": r["response"]}
                for r in self.load_all() if r["rating"] > 0]


class SelfPlayLoop:
    def __init__(self, model, tokenizer, max_turns=6, turn_tokens=80, temperature=0.8):
        self.model = model
        self.tokenizer = tokenizer
        self.max_turns = max_turns
        self.turn_tokens = turn_tokens
        self.temperature = temperature

    def run(self, seed="", roles=("Пользователь", "Ассистент"),
            message_callback=None, stop_flag=None):
        transcript = []
        context = seed.strip()
        stops = [f"\n{roles[0]}:", f"\n{roles[1]}:", "\n\n\n"]
        for turn in range(self.max_turns):
            if stop_flag is not None and stop_flag():
                break
            role = roles[turn % 2]
            prompt = (context + f"\n{role}: ") if context else f"{role}: "
            ids = self.tokenizer.encode(prompt, add_bos=True)
            if HAS_TORCH and isinstance(self.model, TorchEMoE):
                x = torch.tensor([ids], dtype=torch.long, device=self.model.device)
            else:
                x = np.asarray(ids, dtype=np.int64).reshape(1, -1)
            _, _, meta = self.model.generate(
                x, max_new_tokens=self.turn_tokens, temperature=self.temperature,
                stop_sequences=stops, decoder=self.tokenizer.decode, stop_flag=stop_flag)
            msg = (meta.get("text") or "").strip()
            if not msg:
                break
            transcript.append({"role": role, "content": msg})
            context = prompt + msg
            if message_callback and message_callback(turn, role, msg, transcript) is False:
                break
        return transcript