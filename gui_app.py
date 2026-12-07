"""
EMoE v6 — GUI для ПК (Windows/Linux, torch + numpy).
Запуск: python gui_pc.py     (НЕ через IDLE)
Опции: set EMOE_QT=pyqt6     — если PySide6 конфликтует с PyQt
       set EMOE_NO_PG=1      — отключить pyqtgraph
Совместим со старым emoe_core.py: отсутствующие функции отключают кнопки.
"""
import os
import sys
import time
import json
import traceback
from pathlib import Path

# --- Qt грузится ПЕРВЫМ, до numpy/torch/pyqtgraph ---
os.environ.setdefault("QT_API", "pyside6")
_FORCE = os.environ.get("EMOE_QT", "").lower()
QT_BINDING = None
_qt_err = []


def _load_pyside6():
    global QT_BINDING
    import PySide6
    pkg = Path(PySide6.__file__).parent
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(pkg))
        except Exception:
            pass
    from PySide6.QtCore import QObject, QThread, Signal, Qt
    from PySide6 import QtWidgets, QtGui
    QT_BINDING = "PySide6"
    return QObject, QThread, Signal, Qt, QtWidgets, QtGui


def _load_pyqt6():
    global QT_BINDING
    from PyQt6.QtCore import QObject, QThread, pyqtSignal as Signal, Qt
    from PyQt6 import QtWidgets, QtGui
    QT_BINDING = "PyQt6"
    return QObject, QThread, Signal, Qt, QtWidgets, QtGui


_order = [_load_pyqt6, _load_pyside6] if _FORCE == "pyqt6" else [_load_pyside6, _load_pyqt6]
for _loader in _order:
    try:
        QObject, QThread, Signal, Qt, QtWidgets, QtGui = _loader()
        break
    except Exception as e:
        _qt_err.append(f"{_loader.__name__}: {type(e).__name__}: {e}")
else:
    print("Не удалось загрузить Qt:\n" + "\n".join(_qt_err))
    print("\nЛечение: pip uninstall -y PySide6 PySide6-Essentials PySide6-Addons shiboken6"
          "\n         pip install PySide6\nили: set EMOE_QT=pyqt6")
    sys.exit(1)

# --- совместимость имён PyQt6/PySide6 ---
if QT_BINDING == "PyQt6":
    _exec = lambda o: o.exec()
    Qt_UserRole = Qt.ItemDataRole.UserRole
    Qt_Red, Qt_Green, Qt_Gray = Qt.GlobalColor.red, Qt.GlobalColor.green, Qt.GlobalColor.gray
    Qt_Horizontal = Qt.Orientation.Horizontal
    Qt_TextSelectableByMouse = Qt.TextInteractionFlag.TextSelectableByMouse
    QW = QtWidgets
    _HDR_STRETCH = QW.QHeaderView.ResizeMode.Stretch
    _SEL_ROWS = QW.QAbstractItemView.SelectionBehavior.SelectRows
    _DLG_OK = QW.QDialogButtonBox.StandardButton.Ok
    _DLG_CANCEL = QW.QDialogButtonBox.StandardButton.Cancel
    _MB_YES = QW.QMessageBox.StandardButton.Yes
    _DLG_ACCEPTED = QW.QDialog.DialogCode.Accepted
else:
    _exec = lambda o: o.exec()
    Qt_UserRole = Qt.UserRole
    Qt_Red, Qt_Green, Qt_Gray = Qt.red, Qt.green, Qt.gray
    Qt_Horizontal = Qt.Horizontal
    Qt_TextSelectableByMouse = Qt.TextSelectableByMouse
    QW = QtWidgets
    _HDR_STRETCH = QW.QHeaderView.Stretch
    _SEL_ROWS = QW.QAbstractItemView.SelectRows
    _DLG_OK = QW.QDialogButtonBox.Ok
    _DLG_CANCEL = QW.QDialogButtonBox.Cancel
    _MB_YES = QW.QMessageBox.Yes
    _DLG_ACCEPTED = QW.QDialog.Accepted

QApplication = QW.QApplication
QMainWindow = QW.QMainWindow
QWidget = QW.QWidget
QFileDialog = QW.QFileDialog
QMessageBox = QW.QMessageBox
QVBoxLayout = QW.QVBoxLayout
QHBoxLayout = QW.QHBoxLayout
QFormLayout = QW.QFormLayout
QPushButton = QW.QPushButton
QLabel = QW.QLabel
QLineEdit = QW.QLineEdit
QTextEdit = QW.QTextEdit
QSpinBox = QW.QSpinBox
QDoubleSpinBox = QW.QDoubleSpinBox
QComboBox = QW.QComboBox
QGroupBox = QW.QGroupBox
QListWidget = QW.QListWidget
QListWidgetItem = QW.QListWidgetItem
QScrollArea = QW.QScrollArea
QFrame = QW.QFrame
QInputDialog = QW.QInputDialog
QDialog = QW.QDialog
QDialogButtonBox = QW.QDialogButtonBox
QTabWidget = QW.QTabWidget
QTableWidget = QW.QTableWidget
QTableWidgetItem = QW.QTableWidgetItem
QHeaderView = QW.QHeaderView
QCheckBox = QW.QCheckBox
QProgressBar = QW.QProgressBar
QSplitter = QW.QSplitter

# --- только теперь остальное ---
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

HAS_PG = False
pg = None
if os.environ.get("EMOE_NO_PG") != "1":
    try:
        os.environ["PYQTGRAPH_QT_LIB"] = QT_BINDING
        import pyqtgraph as pg
        HAS_PG = True
    except Exception as e:
        _qt_err.append(f"pyqtgraph: {e}")

import emoe_core as core
from emoe_core import (EMoEConfig, make_model, NumpyEMoE, SentencePieceTokenizer,
                       DependencyError, load_texts, clean_file_for_training,
                       train_numpy, benchmark_numpy, RatingsStore, SelfPlayLoop,
                       CurriculumStage)
if HAS_TORCH:
    from emoe_core import TorchEMoE

HAS_BPE = hasattr(core, "NumpyBPETokenizer")
HAS_CONV = hasattr(core, "convert_torch_to_numpy") and hasattr(core, "convert_numpy_to_torch")
HAS_PARITY = hasattr(core, "check_gradient_parity")
HAS_INFER_BENCH = hasattr(core, "benchmark_inference_numpy")
HAS_BUS = hasattr(core, "NPBusSwiGLU") or hasattr(core, "TorchBusSwiGLU")
STAGE_HAS_MODE = "mode" in getattr(CurriculumStage, "__dataclass_fields__", {})

DEFAULT_STOP_SEQS = "\nПользователь:|\nUser:|\n###"


def gen_kwargs(model, sample_top_k):
    """Старый core: torch ждёт top_k_sample, numpy — top_k. Новый: оба top_k."""
    import inspect
    sig = inspect.signature(model.generate)
    kw = {}
    if "top_k_sample" in sig.parameters:
        kw["top_k_sample"] = sample_top_k
    if "top_k" in sig.parameters:
        kw["top_k"] = sample_top_k
    return kw


# ======================================================================
class TrainWorker(QObject):
    log = Signal(str)
    done = Signal(dict)
    error = Signal(str)

    def __init__(self, model, backend, tokenizer, texts, params):
        super().__init__()
        self.model, self.backend, self.tokenizer = model, backend, tokenizer
        self.texts, self.params = params and texts, params
        self.stop_requested = False

    def request_stop(self):
        self.stop_requested = True

    def run(self):
        try:
            if self.backend == "numpy":
                def cb(i):
                    u = ""
                    us = i.get("expert_usage")
                    if us:
                        top = sorted(range(len(us)), key=lambda k: -us[k])[:4]
                        u = " | hot " + ",".join(f"{k}:{us[k]*100:.0f}%" for k in top)
                    self.log.emit(f"step {i['step']} | loss {i['loss']:.4f} | "
                                  f"{i['tokens_per_sec_train']:.0f} tok/s{u}")
                res = train_numpy(self.model, self.tokenizer, self.texts,
                                  callback=cb, stop_flag=lambda: self.stop_requested,
                                  **self.params)
            else:
                res = self._torch()
            self.done.emit(res)
        except Exception:
            self.error.emit(traceback.format_exc())

    def _torch(self):
        steps = int(self.params.get("steps", 1000))
        block = int(self.params.get("block_size", 256))
        lr = float(self.params.get("lr", 3e-4))
        every = int(self.params.get("log_every", 10))
        dev = self.model.device
        streams = []
        for t in self.texts:
            ids = self.tokenizer.encode(t, add_bos=True, add_eos=True)
            if len(ids) >= 2:
                streams.append(np.asarray(ids, dtype=np.int64))
        if not streams:
            raise RuntimeError("Dataset пуст.")
        ps = [p for p in self.model.parameters() if p.requires_grad]
        if not ps:
            raise RuntimeError("Нет обучаемых параметров — выбери режим обучения.")
        opt = torch.optim.AdamW(ps, lr=lr)
        rng = np.random.default_rng(0)
        need = block + 1
        seen, losses = 0, []
        t0 = time.time()
        for step in range(1, steps + 1):
            if self.stop_requested:
                break
            s = streams[rng.integers(len(streams))]
            if len(s) <= need:
                chunk = np.zeros(need, dtype=np.int64)
                chunk[:len(s)] = s
            else:
                st = rng.integers(0, len(s) - need)
                chunk = s[st:st + need]
            x = torch.from_numpy(chunk[:-1][None, :]).to(dev)
            y = torch.from_numpy(chunk[1:][None, :]).to(dev)
            opt.zero_grad(set_to_none=True)
            out = self.model(x, targets=y)
            out["loss"].backward()
            opt.step()
            loss = float(out["loss"].item())
            losses.append(loss)
            seen += x.numel()
            if step % every == 0 or step == 1:
                el = max(1e-6, time.time() - t0)
                self.log.emit(f"step {step} | loss {loss:.4f} | {seen/el:.0f} tok/s")
        return {"steps_done": len(losses), "last_loss": losses[-1] if losses else None,
                "tokens_seen": seen}


class GenerateWorker(QObject):
    token = Signal(int, int, str)
    done = Signal(dict)
    error = Signal(str)

    def __init__(self, model, tokenizer, prompt_text, base_text, params):
        super().__init__()
        self.model, self.tokenizer = model, tokenizer
        self.prompt_text, self.base_text = prompt_text, base_text
        self.params = params
        self.stop_requested = False

    def request_stop(self):
        self.stop_requested = True

    def run(self):
        try:
            ids = self.tokenizer.encode(self.prompt_text, add_bos=True) or [self.tokenizer.bos_id]
            is_t = HAS_TORCH and isinstance(self.model, TorchEMoE)
            x = (torch.tensor([ids], dtype=torch.long, device=self.model.device) if is_t
                 else np.asarray(ids, dtype=np.int64).reshape(1, -1))
            plen = len(ids)
            t0 = time.time()

            def tcb(tok, g, full):
                arr = full[0]
                if hasattr(arr, "detach"):
                    arr = arr.detach().cpu().tolist()
                elif isinstance(arr, np.ndarray):
                    arr = arr.tolist()
                dec = self.tokenizer.decode(list(arr[plen:]))
                self.token.emit(g, int(g / max(1e-6, time.time() - t0)), self.base_text + dec)

            kw = dict(max_new_tokens=self.params["max_new_tokens"],
                      temperature=self.params["temperature"],
                      top_p=self.params["top_p"],
                      stop_sequences=self.params["stop_sequences"],
                      decoder=self.tokenizer.decode, token_callback=tcb,
                      stop_flag=lambda: self.stop_requested)
            kw.update(gen_kwargs(self.model, self.params.get("sample_top_k", 0)))
            _, g, meta = self.model.generate(x, **kw)
            el = max(1e-6, time.time() - t0)
            self.done.emit({"text": self.base_text + (meta.get("text") or ""),
                            "generated": g, "tokens_per_sec": g / el,
                            "stop_reason": meta.get("stop_reason", "max_tokens")})
        except Exception:
            self.error.emit(traceback.format_exc())


class SelfPlayWorker(QObject):
    message = Signal(int, str, str, list)
    done = Signal(list)
    error = Signal(str)

    def __init__(self, loop, seed):
        super().__init__()
        self.loop, self.seed = loop, seed
        self.stop_requested = False

    def request_stop(self):
        self.stop_requested = True

    def run(self):
        try:
            def cb(turn, role, msg, tr):
                self.message.emit(turn, role, msg, tr)
                return not self.stop_requested
            self.done.emit(self.loop.run(seed=self.seed, message_callback=cb,
                                         stop_flag=lambda: self.stop_requested))
        except TypeError:
            self.done.emit(self.loop.run(seed=self.seed,
                                         message_callback=lambda t, r, m, tr:
                                         self.message.emit(t, r, m, tr)))
        except Exception:
            self.error.emit(traceback.format_exc())


class TokWorker(QObject):
    log = Signal(str)
    done = Signal(str)
    error = Signal(str)

    def __init__(self, kind, paths, vocab, prefix, clean):
        super().__init__()
        self.kind, self.paths, self.vocab, self.prefix, self.clean = kind, paths, vocab, prefix, clean

    def run(self):
        try:
            if self.kind == "numpy_bpe":
                texts = load_texts(self.paths, clean_json=self.clean)
                if not texts:
                    raise RuntimeError("Тексты не прочитаны.")
                tok = core.NumpyBPETokenizer()
                self.log.emit(f"BPE: {len(texts)} текстов, vocab={self.vocab}...")
                tok.train(texts, vocab_size=self.vocab)
                p = str(Path(self.prefix).with_suffix(".json"))
                tok.save(p)
                self.done.emit(p)
            else:
                tok = SentencePieceTokenizer()
                self.log.emit("SentencePiece: обучение...")
                self.done.emit(tok.train(self.paths, self.vocab, "bpe", self.prefix,
                                         clean_json=self.clean))
        except Exception:
            self.error.emit(traceback.format_exc())


class BenchWorker(QObject):
    done = Signal(dict)
    error = Signal(str)

    def __init__(self, model, backend, block, steps):
        super().__init__()
        self.model, self.backend, self.block, self.steps = model, backend, block, steps

    def run(self):
        try:
            if self.backend == "numpy":
                tr = benchmark_numpy(self.model, self.model.cfg.vocab_size,
                                     block_size=self.block, steps=self.steps)
                inf = (core.benchmark_inference_numpy(self.model, self.model.cfg.vocab_size)
                       if HAS_INFER_BENCH else None)
                self.done.emit({"backend": "numpy", "train": tr, "infer": inf})
            else:
                dev = self.model.device
                bs, seq = 4, self.block
                x = torch.randint(0, self.model.cfg.vocab_size, (bs, seq), device=dev)
                ps = [p for p in self.model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(ps, lr=1e-4) if ps else None

                def one():
                    if opt:
                        opt.zero_grad(set_to_none=True)
                    out = self.model(x, targets=x)
                    if opt:
                        out["loss"].backward()
                        opt.step()
                for _ in range(3):
                    one()
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(self.steps):
                    one()
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                el = time.time() - t0
                self.done.emit({"backend": f"torch/{dev}",
                                "train": {"tok_per_sec": bs * seq * self.steps / el,
                                          "ms_per_step": el / self.steps * 1000,
                                          "block_size": seq, "steps": self.steps},
                                "infer": None})
        except Exception:
            self.error.emit(traceback.format_exc())


class StressWorker(QObject):
    point = Signal(int, float, float)
    log = Signal(str)
    done = Signal(dict)
    error = Signal(str)

    def __init__(self, model, backend, n, block, steps):
        super().__init__()
        self.model, self.backend, self.n, self.block, self.steps = model, backend, n, block, steps
        self.stop_requested = False

    def request_stop(self):
        self.stop_requested = True

    def _measure(self):
        if self.backend == "numpy":
            tr = benchmark_numpy(self.model, self.model.cfg.vocab_size,
                                 block_size=self.block, steps=self.steps)["tok_per_sec"]
            inf = (core.benchmark_inference_numpy(self.model, self.model.cfg.vocab_size,
                                                  new_tokens=32)["tok_per_sec"]
                   if HAS_INFER_BENCH else 0.0)
            return tr, inf
        dev = self.model.device
        x = torch.randint(0, self.model.cfg.vocab_size, (1, self.block), device=dev)
        ps = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(ps, lr=1e-4) if ps else None

        def one():
            if opt:
                opt.zero_grad(set_to_none=True)
            out = self.model(x, targets=x)
            if opt:
                out["loss"].backward()
                opt.step()
        for _ in range(2):
            one()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(self.steps):
            one()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tr = self.block * self.steps / max(1e-6, time.time() - t0)
        ids = torch.randint(0, self.model.cfg.vocab_size, (1, 8), device=dev)
        t0 = time.time()
        _, g, _ = self.model.generate(ids, max_new_tokens=32, temperature=0.0)
        return tr, g / max(1e-6, time.time() - t0)

    def run(self):
        try:
            n0 = self.model.cfg.num_experts
            tr0, inf0 = self._measure()
            pts = [(n0, tr0, inf0)]
            self.point.emit(n0, tr0, inf0)
            self.log.emit(f"baseline E={n0}: train {tr0:.0f} | infer {inf0:.0f} tok/s")
            for i in range(self.n):
                if self.stop_requested:
                    break
                self.model.create_expert(name=f"stress_{n0+i}", step=0)
                n = self.model.cfg.num_experts
                tr, inf = self._measure()
                pts.append((n, tr, inf))
                self.point.emit(n, tr, inf)
                self.log.emit(f"E={n}: train {tr:.0f} ({tr/tr0*100:.1f}%) | "
                              f"infer {inf:.0f} ({inf/max(1e-9,inf0)*100:.1f}%)")
            self.done.emit({"points": pts, "added": len(pts) - 1,
                            "train_delta_pct": (pts[-1][1] / tr0 - 1) * 100 if tr0 else 0,
                            "infer_delta_pct": (pts[-1][2] / inf0 - 1) * 100 if inf0 else 0})
        except Exception:
            self.error.emit(traceback.format_exc())


class CurrWorker(QObject):
    stage_start = Signal(int, str)
    log = Signal(str)
    done = Signal(dict)
    error = Signal(str)

    def __init__(self, model, backend, tok, stages, block, clean):
        super().__init__()
        self.model, self.backend, self.tok = model, backend, tok
        self.stages, self.block, self.clean = stages, block, clean
        self.stop_requested = False

    def request_stop(self):
        self.stop_requested = True

    def run(self):
        try:
            results = []
            for si, st in enumerate(self.stages):
                if self.stop_requested:
                    break
                self.stage_start.emit(si, st.name)
                mode = getattr(st, "mode", "experts_router")
                try:
                    self.model.set_train_mode(mode)
                except Exception:
                    self.model.set_train_mode("base")
                texts = load_texts(st.paths, clean_json=self.clean)
                if not texts:
                    self.log.emit(f"[{st.name}] нет текстов — пропуск")
                    continue
                self.log.emit(f"[{st.name}] mode={mode} steps={st.steps} lr={st.lr}")
                w = TrainWorker(self.model, self.backend, self.tok, texts,
                                dict(steps=st.steps, block_size=self.block,
                                     lr=st.lr, log_every=20))
                box = {}
                w.log.connect(lambda m: self.log.emit(m))
                w.done.connect(lambda r: box.update(r))
                w.error.connect(lambda e: box.update({"error": e}))
                w.run()
                if "error" in box:
                    raise RuntimeError(box["error"])
                results.append({"stage": st.name, **box})
            self.done.emit({"stages_done": len(results), "results": results})
        except Exception:
            self.error.emit(traceback.format_exc())


# ======================================================================
class Bubble(QFrame):
    rated = Signal(str, str, int, str, str)

    def __init__(self, role, text, prompt="", source="chat", parent=None):
        super().__init__(parent)
        self.role, self.text, self.prompt, self.source = role, text, prompt, source
        self.rating = 0
        is_user = role in ("Пользователь", "user", "human")
        self.setStyleSheet(f"Bubble {{ background:{'#2a3a52' if is_user else '#1f2d1f'}; border-radius:10px; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        head = QLabel(f"<b>{role}</b>")
        head.setStyleSheet("color:#9ab; background:transparent;")
        self.body = QLabel(text or "...")
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt_TextSelectableByMouse)
        self.body.setStyleSheet("color:#eee; background:transparent;")
        lay.addWidget(head)
        lay.addWidget(self.body)
        row = QHBoxLayout()
        self.lbl_rate = QLabel("оценка: —")
        self.lbl_rate.setStyleSheet("color:#888; background:transparent;")
        bu, bd, bc = QPushButton("👍"), QPushButton("👎"), QPushButton("коммент.")
        for b in (bu, bd, bc):
            b.setStyleSheet("background:#333; color:#eee;")
        bu.setFixedWidth(40)
        bd.setFixedWidth(40)
        bc.setFixedWidth(80)
        bu.clicked.connect(lambda: self._rate(1))
        bd.clicked.connect(lambda: self._rate(-1))
        bc.clicked.connect(self._comment)
        row.addWidget(self.lbl_rate)
        row.addStretch()
        row.addWidget(bu)
        row.addWidget(bd)
        row.addWidget(bc)
        lay.addLayout(row)

    def _rate(self, r):
        self.rating = r
        self.lbl_rate.setText(f"оценка: {'👍' if r > 0 else '👎'}")
        self.rated.emit(self.prompt, self.text, r, "", self.source)

    def _comment(self):
        t, ok = QInputDialog.getText(self, "Комментарий", "Что улучшить?")
        if ok:
            self.rated.emit(self.prompt, self.text, self.rating, t, self.source)

    def set_text(self, t):
        self.text = t
        self.body.setText(t or "...")


class StageDialog(QDialog):
    def __init__(self, provider, stage=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Этап curriculum")
        self.resize(560, 460)
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.name = QLineEdit(stage.name if stage else "")
        self.steps = QSpinBox()
        self.steps.setRange(1, 1000000)
        self.steps.setValue(stage.steps if stage else 1000)
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(7)
        self.lr.setRange(1e-7, 1.0)
        self.lr.setSingleStep(1e-4)
        self.lr.setValue(stage.lr if stage else 3e-4)
        self.mode = QComboBox()
        modes = ["base", "router", "experts_router"]
        if HAS_BUS:
            modes.append("bus_frozen_experts")
        self.mode.addItems(modes)
        if stage and hasattr(stage, "mode"):
            ix = self.mode.findText(stage.mode)
            if ix >= 0:
                self.mode.setCurrentIndex(ix)
        f.addRow("Название", self.name)
        f.addRow("Шаги", self.steps)
        f.addRow("LR", self.lr)
        f.addRow("Режим", self.mode)
        lay.addLayout(f)
        lay.addWidget(QLabel("Файлы и папки этапа:"))
        self.paths = QListWidget()
        if stage:
            for p in stage.paths:
                self.paths.addItem(p)
        lay.addWidget(self.paths)
        row = QHBoxLayout()
        b1, b2 = QPushButton("Файлы…"), QPushButton("Папка…")
        b3, b4 = QPushButton("Из «Данные»"), QPushButton("Убрать")
        b1.clicked.connect(self._files)
        b2.clicked.connect(self._folder)
        b3.clicked.connect(lambda: [self.paths.addItem(p) for p in provider() if not self._has(p)])
        b4.clicked.connect(lambda: self.paths.takeItem(self.paths.currentRow())
                           if self.paths.currentRow() >= 0 else None)
        for b in (b1, b2, b3, b4):
            row.addWidget(b)
        lay.addLayout(row)
        bb = QDialogButtonBox(_DLG_OK | _DLG_CANCEL)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _has(self, p):
        return any(self.paths.item(i).text() == p for i in range(self.paths.count()))

    def _files(self):
        ps, _ = QFileDialog.getOpenFileNames(self, "Файлы", "",
                                             "Text (*.txt *.md *.json *.jsonl);;All (*)")
        for p in ps:
            if not self._has(p):
                self.paths.addItem(p)

    def _folder(self):
        d = QFileDialog.getExistingDirectory(self, "Папка")
        if d and not self._has(d):
            self.paths.addItem(d)

    def result_stage(self):
        kw = dict(name=self.name.text().strip() or "этап",
                  paths=[self.paths.item(i).text() for i in range(self.paths.count())],
                  steps=self.steps.value(), lr=self.lr.value())
        if STAGE_HAS_MODE:
            kw["mode"] = self.mode.currentText()
        return CurriculumStage(**kw)


# ======================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"EMoE v6 — ПК [{QT_BINDING}]")
        self.resize(1380, 960)
        self.model = None
        self.backend = None
        self.tokenizer = core.NumpyBPETokenizer() if HAS_BPE else SentencePieceTokenizer()
        self.checkpoint_path = None
        self.data_paths = []
        self.ratings = RatingsStore("ratings/ratings.jsonl")
        self.chat_history = []
        self.threads = {}
        self._stress_pts = []
        self._build_ui()
        self.log(f"Qt={QT_BINDING} | torch={'да' if HAS_TORCH else 'нет'} | "
                 f"pyqtgraph={'да' if HAS_PG else 'нет'} | BPE={'да' if HAS_BPE else 'НЕТ (старый core)'} | "
                 f"конвертеры={'да' if HAS_CONV else 'НЕТ'} | bus-архитектура={'да' if HAS_BUS else 'НЕТ'}")
        if not HAS_BPE:
            self.log("ВНИМАНИЕ: emoe_core.py — старая версия. Часть функций отключена.")

    # ---------- UI ----------
    def _build_ui(self):
        root = QWidget()
        lay = QVBoxLayout(root)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs)
        names = ["Модель", "Данные", "Эксперты", "Curriculum", "Чат",
                 "Самообучение", "RLHF", "Тесты", "Логи"]
        self.tw = [QWidget() for _ in names]
        for w, n in zip(self.tw, names):
            self.tabs.addTab(w, n)
        self._ui_model()
        self._ui_data()
        self._ui_experts()
        self._ui_curr()
        self._ui_chat()
        self._ui_sp()
        self._ui_rlhf()
        self._ui_tests()
        lg = QVBoxLayout(self.tw[8])
        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        lg.addWidget(self.log_edit)
        self.setCentralWidget(root)

    def spin(self, lo, hi, v):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(v)
        return s

    def dspin(self, lo, hi, v, st, dec=6):
        s = QDoubleSpinBox()
        s.setDecimals(dec)
        s.setRange(lo, hi)
        s.setSingleStep(st)
        s.setValue(v)
        return s

    def _ui_model(self):
        lay = QVBoxLayout(self.tw[0])
        f = QFormLayout()
        self.backend_combo = QComboBox()
        self.backend_combo.addItems(["auto", "numpy", "torch"] if HAS_TORCH else ["auto", "numpy"])
        self.vocab_spin = self.spin(256, 200000, 12000)
        self.seq_spin = self.spin(32, 4096, 512)
        self.layers_spin = self.spin(1, 64, 8)
        self.dim_spin = self.spin(32, 4096, 512)
        self.heads_spin = self.spin(1, 64, 16)
        self.ffn_spin = self.spin(1, 32, 8)
        self.depth_spin = self.spin(1, 8, 2)
        self.rank_spin = self.spin(2, 128, 16)
        self.drift_spin = self.dspin(0.0, 1.0, 0.02, 0.005, 4)
        self.experts_spin = self.spin(1, 512, 8)
        self.topk_spin = self.spin(1, 64, 2)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda"])
        for lb, w in [("Backend", self.backend_combo), ("Device (torch)", self.device_combo),
                      ("Vocab", self.vocab_spin), ("Max seq", self.seq_spin),
                      ("Layers", self.layers_spin), ("d_model", self.dim_spin),
                      ("Heads", self.heads_spin), ("FFN mult", self.ffn_spin),
                      ("Expert depth", self.depth_spin), ("Assoc rank", self.rank_spin),
                      ("Drift scale", self.drift_spin), ("Experts", self.experts_spin),
                      ("top_k", self.topk_spin)]:
            f.addRow(lb, w)
        lay.addLayout(f)
        row = QHBoxLayout()
        for t, fn in [("Создать", self.create_model), ("Загрузить", self.load_model),
                      ("Сохранить", self.save_model), ("Benchmark", self.benchmark),
                      ("Конвертер", self.convert), ("Тест GPU", self.test_gpu)]:
            b = QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.model_info = QLabel("Модель не создана.")
        self.model_info.setWordWrap(True)
        lay.addWidget(self.model_info)
        lay.addStretch()

    def _ui_data(self):
        lay = QVBoxLayout(self.tw[1])
        row = QHBoxLayout()
        for t, fn in [("Файлы", self.add_files), ("Папка", self.add_folder),
                      ("Очистить", self.clear_data), ("Предпросмотр", self.preview)]:
            b = QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.clean_check = QCheckBox("Чистить JSON/JSONL от системных пометок")
        self.clean_check.setChecked(True)
        lay.addWidget(self.clean_check)
        self.data_list = QListWidget()
        lay.addWidget(self.data_list)
        g = QGroupBox("Tokenizer")
        f = QFormLayout(g)
        self.tok_type = QComboBox()
        self.tok_type.addItems(["numpy_bpe", "sentencepiece"] if HAS_BPE else ["sentencepiece"])
        self.tok_prefix = QLineEdit("models/emoe_tokenizer")
        b1, b2 = QPushButton("Обучить"), QPushButton("Загрузить")
        b1.clicked.connect(self.train_tok)
        b2.clicked.connect(self.load_tok)
        f.addRow("Тип", self.tok_type)
        f.addRow("Prefix", self.tok_prefix)
        f.addRow(b1)
        f.addRow(b2)
        self.tok_info = QLabel("Tokenizer не готов.")
        self.tok_info.setWordWrap(True)
        f.addRow(self.tok_info)
        lay.addWidget(g)

    def _ui_experts(self):
        lay = QVBoxLayout(self.tw[2])
        self.expert_table = QTableWidget(0, 6)
        self.expert_table.setHorizontalHeaderLabels(["№", "Имя", "Источник", "Статус", "Загрузка", "Step"])
        self.expert_table.horizontalHeader().setSectionResizeMode(_HDR_STRETCH)
        self.expert_table.setSelectionBehavior(_SEL_ROWS)
        lay.addWidget(self.expert_table)
        row = QHBoxLayout()
        for t, fn in [("Создать…", self.create_expert), ("Из файла…", self.load_expert),
                      ("В файл", self.save_expert), ("Переименовать", self.rename_expert),
                      ("Freeze/unfreeze", self.toggle_freeze), ("Учить выбранного", self.train_one_expert),
                      ("Удалить", self.remove_expert), ("Обновить", self.refresh_experts)]:
            b = QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        g = QGroupBox("Стресс-тест масштабируемости")
        gl = QVBoxLayout(g)
        fr = QHBoxLayout()
        self.st_n = self.spin(1, 200, 50)
        self.st_block = self.spin(16, 512, 64)
        self.st_steps = self.spin(2, 100, 8)
        fr.addWidget(QLabel("+экспертов:"))
        fr.addWidget(self.st_n)
        fr.addWidget(QLabel("block:"))
        fr.addWidget(self.st_block)
        fr.addWidget(QLabel("steps:"))
        fr.addWidget(self.st_steps)
        self.btn_stress = QPushButton("Запустить")
        self.btn_stress.clicked.connect(self.run_stress)
        b_stop = QPushButton("Стоп")
        b_stop.clicked.connect(lambda: self._req_stop("stress"))
        fr.addWidget(self.btn_stress)
        fr.addWidget(b_stop)
        gl.addLayout(fr)
        sp = QSplitter(Qt_Horizontal)
        self.st_table = QTableWidget(0, 5)
        self.st_table.setHorizontalHeaderLabels(["E", "train tok/s", "infer tok/s", "train %", "infer %"])
        self.st_table.horizontalHeader().setSectionResizeMode(_HDR_STRETCH)
        sp.addWidget(self.st_table)
        if HAS_PG:
            pg.setConfigOptions(antialias=True, background="#111", foreground="#ccc")
            self.plot = pg.PlotWidget(title="Эксперты vs Tok/s")
            self.plot.addLegend()
            self.plot.setLabel("bottom", "Экспертов")
            self.plot.setLabel("left", "tok/s")
            self.c_tr = self.plot.plot([], [], pen=pg.mkPen("#4fc3f7", width=2), name="train")
            self.c_inf = self.plot.plot([], [], pen=pg.mkPen("#aed581", width=2), name="infer")
            sp.addWidget(self.plot)
        sp.setSizes([420, 640])
        gl.addWidget(sp)
        self.st_status = QLabel("—")
        gl.addWidget(self.st_status)
        lay.addWidget(g)

    def _ui_curr(self):
        lay = QVBoxLayout(self.tw[3])
        lay.addWidget(QLabel("Этапы идут последовательно. Двойной клик — редактировать."))
        self.curr_list = QListWidget()
        self.curr_list.itemDoubleClicked.connect(self.edit_stage)
        lay.addWidget(self.curr_list)
        row = QHBoxLayout()
        for t, fn in [("Добавить…", self.add_stage), ("Изменить", self.edit_stage),
                      ("Удалить", self.rm_stage), ("↑", lambda: self.move_stage(-1)),
                      ("↓", lambda: self.move_stage(1)), ("Сохранить план", self.save_plan),
                      ("Загрузить план", self.load_plan), ("Запустить всё", self.run_curr),
                      ("Стоп", lambda: self._req_stop("curr"))]:
            b = QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.curr_bar = QProgressBar()
        lay.addWidget(self.curr_bar)
        r2 = QHBoxLayout()
        self.train_mode = QComboBox()
        modes = ["base", "router", "experts_router"]
        if HAS_BUS:
            modes.append("bus_frozen_experts")
        self.train_mode.addItems(modes)
        self.btn_train = QPushButton("Быстрый старт (все данные)")
        self.btn_train.clicked.connect(self.start_train)
        b_stop = QPushButton("Стоп")
        b_stop.clicked.connect(lambda: self._req_stop("train"))
        r2.addWidget(QLabel("Режим:"))
        r2.addWidget(self.train_mode)
        r2.addWidget(self.btn_train)
        r2.addWidget(b_stop)
        lay.addLayout(r2)
        self.train_status = QLabel("—")
        self.train_status.setWordWrap(True)
        lay.addWidget(self.train_status)
        lay.addStretch()

    def _ui_chat(self):
        lay = QVBoxLayout(self.tw[4])
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        c = QWidget()
        self.chat_layout = QVBoxLayout(c)
        self.chat_layout.addStretch()
        self.chat_scroll.setWidget(c)
        lay.addWidget(self.chat_scroll)
        g = QGroupBox("Генерация")
        gf = QFormLayout(g)
        self.max_new = self.spin(16, 4096, 256)
        self.temp = self.dspin(0.0, 5.0, 0.8, 0.05, 3)
        self.top_p = self.dspin(0.01, 1.0, 0.95, 0.01, 3)
        self.sample_k = self.spin(0, 200000, 0)
        self.stop_seqs = QLineEdit(DEFAULT_STOP_SEQS)
        for lb, w in [("Max tokens", self.max_new), ("Temperature", self.temp),
                      ("Top-p", self.top_p), ("Sample top-k", self.sample_k),
                      ("Стоп-маркеры (|)", self.stop_seqs)]:
            gf.addRow(lb, w)
        lay.addWidget(g)
        self.prompt_edit = QTextEdit()
        self.prompt_edit.setMaximumHeight(70)
        self.prompt_edit.setPlainText("Привет! Как дела?")
        lay.addWidget(self.prompt_edit)
        row = QHBoxLayout()
        self.btn_send = QPushButton("Отправить")
        self.btn_send.clicked.connect(self.send_chat)
        b1 = QPushButton("Стоп")
        b1.clicked.connect(lambda: self._req_stop("gen"))
        b2 = QPushButton("Очистить")
        b2.clicked.connect(self.clear_chat)
        for b in (self.btn_send, b1, b2):
            row.addWidget(b)
        lay.addLayout(row)
        self.gen_stats = QLabel("—")
        lay.addWidget(self.gen_stats)

    def _ui_sp(self):
        lay = QVBoxLayout(self.tw[5])
        f = QFormLayout()
        self.sp_mode = QComboBox()
        self.sp_mode.addItems(["seeded", "free"])
        self.sp_seed = QLineEdit("Расскажи что-нибудь интересное.")
        self.sp_turns = self.spin(2, 40, 6)
        self.sp_tokens = self.spin(10, 512, 80)
        self.sp_temp = self.dspin(0.0, 5.0, 0.8, 0.05, 3)
        f.addRow("Режим", self.sp_mode)
        f.addRow("Затравка", self.sp_seed)
        f.addRow("Реплик", self.sp_turns)
        f.addRow("Токенов/реплику", self.sp_tokens)
        f.addRow("Temperature", self.sp_temp)
        lay.addLayout(f)
        self.sp_scroll = QScrollArea()
        self.sp_scroll.setWidgetResizable(True)
        c = QWidget()
        self.sp_layout = QVBoxLayout(c)
        self.sp_layout.addStretch()
        self.sp_scroll.setWidget(c)
        lay.addWidget(self.sp_scroll)
        row = QHBoxLayout()
        self.btn_sp = QPushButton("Запустить")
        self.btn_sp.clicked.connect(self.start_sp)
        b = QPushButton("Стоп")
        b.clicked.connect(lambda: self._req_stop("sp"))
        row.addWidget(self.btn_sp)
        row.addWidget(b)
        lay.addLayout(row)
        self.sp_status = QLabel("—")
        lay.addWidget(self.sp_status)

    def _ui_rlhf(self):
        lay = QVBoxLayout(self.tw[6])
        self.rlhf_stats = QLabel("Оценок: 0 | одобрено: 0")
        lay.addWidget(self.rlhf_stats)
        self.rating_table = QTableWidget(0, 5)
        self.rating_table.setHorizontalHeaderLabels(["Источник", "Оценка", "Prompt", "Ответ", "Коммент"])
        self.rating_table.horizontalHeader().setSectionResizeMode(_HDR_STRETCH)
        self.rating_table.setSelectionBehavior(_SEL_ROWS)
        lay.addWidget(self.rating_table)
        row = QHBoxLayout()
        for t, fn in [("Обновить", self.refresh_rlhf), ("Удалить", self.del_ratings),
                      ("Экспорт", self.export_ratings), ("Дообучить на 👍", self.train_chosen)]:
            b = QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)

    def _ui_tests(self):
        lay = QVBoxLayout(self.tw[7])
        self.tests_out = QTextEdit()
        self.tests_out.setReadOnly(True)
        lay.addWidget(self.tests_out)
        row = QHBoxLayout()
        for t, fn in [("Паритет градиентов", self.t_parity), ("Round-trip", self.t_roundtrip),
                      ("База заморожена", self.t_frozen), ("BPE без spm", self.t_bpe),
                      ("Диагностика окружения", self.t_env)]:
            b = QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)

    # ---------- утилиты ----------
    def log(self, m):
        self.log_edit.append(str(m))

    def _start(self, key, worker, on_done=None, on_error=None, extra=()):
        th = QThread()
        worker.moveToThread(th)
        th.started.connect(worker.run)
        if on_done:
            worker.done.connect(on_done)
        worker.error.connect(on_error or (lambda e: self.log(e)))
        worker.done.connect(th.quit)
        worker.error.connect(th.quit)
        th.finished.connect(lambda: self.threads.pop(key, None))
        self.threads[key] = (th, worker)
        th.start()
        return th

    def _req_stop(self, key):
        pair = self.threads.get(key)
        if pair and hasattr(pair[1], "request_stop"):
            pair[1].request_stop()

    def _busy(self):
        return any(th.isRunning() for th, _ in self.threads.values())

    def require(self, need_tok=True):
        if self.model is None:
            QMessageBox.warning(self, "Нет модели", "Создай или загрузи модель.")
            return False
        if need_tok and not self.tokenizer.ready:
            QMessageBox.warning(self, "Нет tokenizer", "Обучи или загрузи tokenizer.")
            return False
        return True

    def update_info(self):
        if self.model is None:
            self.model_info.setText("Модель не создана.")
            return
        if self.backend == "numpy":
            tot = sum(p.data.size for p in self.model.all_params())
            tr = sum(p.data.size for p in self.model.trainable_params())
        else:
            tot = sum(p.numel() for p in self.model.parameters())
            tr = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.model_info.setText(f"Backend: {self.backend} | Experts: {self.model.cfg.num_experts} | "
                                f"params {tot/1e6:.2f}M | trainable {tr/1e6:.2f}M | ckpt {self.checkpoint_path}")

    # ---------- модель ----------
    def create_model(self):
        if self._busy():
            QMessageBox.warning(self, "Занято", "Дождись окончания процесса.")
            return
        try:
            vocab = self.tokenizer.vocab_size if self.tokenizer.ready else self.vocab_spin.value()
            cfg = EMoEConfig(vocab_size=vocab, max_seq_len=self.seq_spin.value(),
                             n_layers=self.layers_spin.value(), d_model=self.dim_spin.value(),
                             n_heads=self.heads_spin.value(), ffn_mult=self.ffn_spin.value(),
                             expert_depth=self.depth_spin.value(), assoc_rank=self.rank_spin.value(),
                             drift_scale=self.drift_spin.value(),
                             initial_experts=self.experts_spin.value(),
                             num_experts=self.experts_spin.value(), top_k=self.topk_spin.value(),
                             backend=self.backend_combo.currentText())
            self.model, self.backend = make_model(cfg)
            if self.backend == "torch":
                d = self.device_combo.currentText()
                dev = "cuda" if (d == "auto" and torch.cuda.is_available()) else ("cpu" if d == "auto" else d)
                if dev == "cuda" and not torch.cuda.is_available():
                    dev = "cpu"
                self.model.to(dev)
            self.checkpoint_path = None
            self.update_info()
            self.refresh_experts()
            self.log(f"Создана [{self.backend}] {cfg.n_layers}L/{cfg.d_model}d/{cfg.num_experts}E")
        except Exception:
            QMessageBox.critical(self, "Ошибка", traceback.format_exc())

    def load_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "Загрузить", "", "Model (*.npz *.pt);;All (*)")
        if not p:
            return
        try:
            if p.endswith(".npz"):
                self.model, meta = NumpyEMoE.load(p)
                self.backend = "numpy"
                tp = meta.get("tokenizer_path")
            else:
                if not HAS_TORCH:
                    QMessageBox.warning(self, "—", "torch недоступен.")
                    return
                ck = torch.load(p, map_location="cpu", weights_only=False)
                cfg = EMoEConfig.from_dict(ck["config"])
                cfg.backend = "torch"
                self.model = TorchEMoE(cfg)
                self.model.load_state_dict(ck["state_dict"], strict=False)
                self.backend = "torch"
                tp = ck.get("tokenizer_path")
            if tp and Path(tp).exists():
                self._load_tok(tp)
            self.checkpoint_path = p
            self.update_info()
            self.refresh_experts()
            self.log(f"Загружено: {p}")
        except Exception:
            QMessageBox.critical(self, "Ошибка загрузки", traceback.format_exc())

    def save_model(self):
        if not self.require(False):
            return
        ext = "npz" if self.backend == "numpy" else "pt"
        p, _ = QFileDialog.getSaveFileName(self, "Сохранить", f"models/emoe_model.{ext}", f"*.{ext}")
        if not p:
            return
        try:
            tp = getattr(self.tokenizer, "model_path", None)
            if self.backend == "numpy":
                self.model.save(p, tp)
            elif hasattr(self.model, "save"):
                self.model.save(p, tp)
            else:
                torch.save({"format": "emoe_torch_v6", "config": self.model.cfg.to_dict(),
                            "state_dict": self.model.state_dict(), "tokenizer_path": tp}, p)
            self.checkpoint_path = p
            self.update_info()
            self.log(f"Сохранено: {p}")
        except Exception:
            QMessageBox.critical(self, "Ошибка", traceback.format_exc())

    def convert(self):
        if not HAS_CONV:
            QMessageBox.information(self, "—", "Конвертеры отсутствуют в текущем emoe_core.py.")
            return
        if not HAS_TORCH:
            QMessageBox.warning(self, "—", "Нужен torch.")
            return
        src, _ = QFileDialog.getOpenFileName(self, "Источник", "", "Model (*.npz *.pt)")
        if not src:
            return
        try:
            if src.endswith(".npz"):
                dst, _ = QFileDialog.getSaveFileName(self, "Результат", "models/converted.pt", "*.pt")
                if dst:
                    core.convert_numpy_to_torch(src, dst)
                    self.log(f"numpy→torch: {dst}")
            else:
                dst, _ = QFileDialog.getSaveFileName(self, "Результат", "models/converted.npz", "*.npz")
                if dst:
                    core.convert_torch_to_numpy(src, dst)
                    self.log(f"torch→numpy: {dst}")
        except Exception:
            QMessageBox.critical(self, "Конвертация", traceback.format_exc())

    def benchmark(self):
        if not self.require(False) or self._busy():
            return
        w = BenchWorker(self.model, self.backend,
                        min(self.seq_spin.value(), 128 if self.backend == "numpy" else 256), 20)
        self._start("bench", w, self._bench_done)
        self.log("Benchmark...")

    def _bench_done(self, r):
        tr = r["train"]
        m = (f"{r['backend']} | block={tr['block_size']} | train {tr['tok_per_sec']:.0f} tok/s | "
             f"{tr['ms_per_step']:.1f} ms/step")
        if r.get("infer"):
            m += f" | infer {r['infer']['tok_per_sec']:.0f} tok/s"
        self.log("Benchmark: " + m)
        QMessageBox.information(self, "Benchmark", m)

    def test_gpu(self):
        if not HAS_TORCH or not torch.cuda.is_available():
            QMessageBox.warning(self, "—", "CUDA недоступна.")
            return
        try:
            self.log(f"GPU {torch.cuda.get_device_name(0)} — 8 сек...")
            QApplication.processEvents()
            a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
            b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
            t0, it = time.time(), 0
            while time.time() - t0 < 8.0:
                a = (a @ b) * 0.0001 + 1.0
                it += 1
            torch.cuda.synchronize()
            el = time.time() - t0
            self.log(f"GPU: {it} matmul / {el:.1f}s | ~{2*4096**3*it/el/1e12:.1f} TFLOPS")
            del a, b
            torch.cuda.empty_cache()
        except Exception:
            QMessageBox.critical(self, "GPU", traceback.format_exc())

    # ---------- данные ----------
    def add_files(self):
        ps, _ = QFileDialog.getOpenFileNames(self, "Файлы", "",
                                             "Text (*.txt *.md *.json *.jsonl);;All (*)")
        for p in ps:
            if p not in self.data_paths:
                self.data_paths.append(p)
                self.data_list.addItem(p)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Папка")
        if d and d not in self.data_paths:
            self.data_paths.append(d)
            self.data_list.addItem(d)

    def clear_data(self):
        self.data_paths.clear()
        self.data_list.clear()

    def preview(self):
        ps, _ = QFileDialog.getOpenFileNames(self, "JSON", "", "JSON (*.json *.jsonl)")
        for p in ps[:3]:
            try:
                self.log(f"=== {Path(p).name} ===\n{clean_file_for_training(p)[:500]}")
            except Exception as e:
                self.log(str(e))

    def train_tok(self):
        if not self.data_paths:
            QMessageBox.warning(self, "—", "Добавь данные.")
            return
        w = TokWorker(self.tok_type.currentText(), self.data_paths, self.vocab_spin.value(),
                      self.tok_prefix.text().strip() or "models/emoe_tokenizer",
                      self.clean_check.isChecked())
        w.log.connect(self.log)
        self._start("tok", w, self._tok_done,
                    lambda e: QMessageBox.critical(self, "Tokenizer", e))

    def _tok_done(self, p):
        self._load_tok(p)
        self.log(f"Tokenizer готов: {p} | vocab={self.tokenizer.vocab_size}")

    def _load_tok(self, p):
        if str(p).endswith(".json") and HAS_BPE:
            self.tokenizer = core.NumpyBPETokenizer().load(p)
            kind = "numpy_bpe"
        else:
            self.tokenizer = SentencePieceTokenizer(p)
            kind = "sentencepiece"
        self.tok_info.setText(f"[{kind}] {p} | vocab={self.tokenizer.vocab_size}")
        self.vocab_spin.setValue(self.tokenizer.vocab_size)

    def load_tok(self):
        p, _ = QFileDialog.getOpenFileName(self, "Tokenizer", "", "Tokenizer (*.json *.model);;All (*)")
        if p:
            try:
                self._load_tok(p)
            except Exception:
                QMessageBox.critical(self, "Tokenizer", traceback.format_exc())

    # ---------- эксперты ----------
    def _sel_expert(self):
        r = self.expert_table.currentRow()
        if r < 0:
            QMessageBox.warning(self, "—", "Выбери эксперта.")
            return None
        return int(self.expert_table.item(r, 0).text())

    def refresh_experts(self):
        if self.model is None:
            self.expert_table.setRowCount(0)
            return
        reg = self.model.registry
        if self.backend == "numpy":
            reg.rebuild_from_numpy(self.model)
        else:
            try:
                reg.rebuild_from_torch(self.model)
            except AttributeError:
                reg.records = {}
                for ei in range(self.model.num_experts):
                    from emoe_core import ExpertRecord
                    frozen = all(not p.requires_grad for l in self.model.layers
                                 for p in l.experts[ei].parameters())
                    reg.records[ei] = ExpertRecord(index=ei, name=f"expert_{ei}", frozen=frozen)
        rows = reg.to_list()
        self.expert_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            self.expert_table.setItem(i, 0, QTableWidgetItem(str(r["index"])))
            self.expert_table.setItem(i, 1, QTableWidgetItem(r["name"]))
            self.expert_table.setItem(i, 2, QTableWidgetItem(r["source"]))
            it = QTableWidgetItem("frozen" if r["frozen"] else "trainable")
            it.setForeground(Qt_Red if r["frozen"] else Qt_Green)
            self.expert_table.setItem(i, 3, it)
            self.expert_table.setItem(i, 4, QTableWidgetItem(f"{r['usage']*100:.1f}%"))
            self.expert_table.setItem(i, 5, QTableWidgetItem(str(r["created_step"])))

    def create_expert(self):
        if not self.require(False):
            return
        n, ok = QInputDialog.getText(self, "Новый эксперт", "Имя:")
        if ok:
            try:
                i = self.model.create_expert(name=n.strip(), step=0)
                self.update_info()
                self.refresh_experts()
                self.log(f"Создан #{i} '{n.strip()}'")
            except Exception:
                QMessageBox.critical(self, "Ошибка", traceback.format_exc())

    def _expert_lines(self, layer, idx):
        e = layer.experts[idx]
        out = []
        for bi, b in enumerate(e.blocks):
            names = [("coeff", getattr(b, "coeff_proj", None)),
                     ("blend1", getattr(b, "blend1", None)),
                     ("blend2", getattr(b, "blend2", None)),
                     ("w1", getattr(b, "w1", None)), ("w3", getattr(b, "w3", None)),
                     ("w2", getattr(b, "w2", None))]
            for nm, lin in names:
                if lin is not None:
                    out.append((bi, nm, lin))
        return out

    def save_expert(self):
        if not self.require(False):
            return
        idx = self._sel_expert()
        if idx is None:
            return
        name = self.model.registry.records[idx].name or f"expert_{idx}"
        p, _ = QFileDialog.getSaveFileName(self, "Сохранить эксперта", f"experts/{name}.npz", "*.npz")
        if not p:
            return
        try:
            sd = {}
            for li, l in enumerate(self.model.layers):
                for bi, nm, lin in self._expert_lines(l, idx):
                    if self.backend == "numpy":
                        sd[f"L{li}_B{bi}_{nm}_base"] = lin.base.data
                        sd[f"L{li}_B{bi}_{nm}_drift"] = lin.drift.data
                    else:
                        w = lin.base.weight if hasattr(lin.base, "weight") else lin.base
                        sd[f"L{li}_B{bi}_{nm}_base"] = w.detach().cpu().numpy()
                        sd[f"L{li}_B{bi}_{nm}_drift"] = lin.drift.detach().cpu().numpy()
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, **sd)
            Path(p).with_suffix(".meta.json").write_text(json.dumps(
                {"index": idx, "name": name, "n_layers": self.model.cfg.n_layers,
                 "expert_depth": self.model.cfg.expert_depth, "d_model": self.model.cfg.d_model,
                 "assoc_rank": self.model.cfg.assoc_rank, "ffn_mult": self.model.cfg.ffn_mult},
                ensure_ascii=False), encoding="utf-8")
            self.log(f"Эксперт #{idx} → {p}")
        except Exception:
            QMessageBox.critical(self, "Ошибка", traceback.format_exc())

    def load_expert(self):
        if not self.require(False):
            return
        p, _ = QFileDialog.getOpenFileName(self, "Эксперт", "experts", "*.npz")
        if not p:
            return
        try:
            meta = json.loads(Path(p).with_suffix(".meta.json").read_text(encoding="utf-8"))
            for k in ("n_layers", "expert_depth", "d_model", "assoc_rank", "ffn_mult"):
                if meta[k] != getattr(self.model.cfg, k):
                    raise ValueError(f"Несовместимо: {k}={meta[k]} ≠ {getattr(self.model.cfg, k)}")
            idx = self.model.create_expert(name=meta.get("name", "loaded"), source="file", step=0)
            data = np.load(p, allow_pickle=False)
            for li, l in enumerate(self.model.layers):
                for bi, nm, lin in self._expert_lines(l, idx):
                    kb, kd = f"L{li}_B{bi}_{nm}_base", f"L{li}_B{bi}_{nm}_drift"
                    if kb not in data.files:
                        continue
                    b, d = data[kb].astype(np.float32), data[kd].astype(np.float32)
                    if self.backend == "numpy":
                        lin.base.data = b
                        lin.drift.data = d
                        if hasattr(lin, "refresh"):
                            lin.refresh()
                    else:
                        with torch.no_grad():
                            w = lin.base.weight if hasattr(lin.base, "weight") else lin.base
                            w.copy_(torch.from_numpy(b).to(w))
                            lin.drift.copy_(torch.from_numpy(d).to(lin.drift))
            self.update_info()
            self.refresh_experts()
            self.log(f"Эксперт из {p} → #{idx}")
        except Exception:
            QMessageBox.critical(self, "Ошибка", traceback.format_exc())

    def rename_expert(self):
        if not self.require(False):
            return
        i = self._sel_expert()
        if i is None:
            return
        t, ok = QInputDialog.getText(self, "Имя", f"Эксперт #{i}:")
        if ok:
            self.model.registry.rename(i, t.strip() or f"expert_{i}")
            self.refresh_experts()

    def toggle_freeze(self):
        if not self.require(False):
            return
        i = self._sel_expert()
        if i is None:
            return
        rec = self.model.registry.records.get(i)
        self.model.set_expert_frozen(i, not rec.frozen)
        self.refresh_experts()
        self.update_info()

    def train_one_expert(self):
        if not self.require(False):
            return
        i = self._sel_expert()
        if i is None:
            return
        self.model.train_single_expert(i)
        self.update_info()
        self.log(f"Режим single_expert #{i}. Жми «Быстрый старт».")

    def remove_expert(self):
        if not self.require(False):
            return
        i = self._sel_expert()
        if i is None:
            return
        if QMessageBox.question(self, "Удалить", f"Удалить #{i}?") != _MB_YES:
            return
        try:
            self.model.remove_expert(i)
            self.update_info()
            self.refresh_experts()
        except Exception:
            QMessageBox.critical(self, "Ошибка", traceback.format_exc())

    # ---------- стресс ----------
    def run_stress(self):
        if not self.require(False) or self._busy():
            return
        if QMessageBox.question(self, "Стресс-тест",
                                f"Добавить до {self.st_n.value()} экспертов в текущую модель? "
                                f"Сохрани чекпоинт, если нужен откат.") != _MB_YES:
            return
        self._stress_pts = []
        self.st_table.setRowCount(0)
        if HAS_PG:
            self.c_tr.setData([], [])
            self.c_inf.setData([], [])
        w = StressWorker(self.model, self.backend, self.st_n.value(),
                         self.st_block.value(), self.st_steps.value())
        w.point.connect(self._stress_point)
        w.log.connect(self.log)
        self._start("stress", w, self._stress_done,
                    lambda e: QMessageBox.critical(self, "Стресс", e))
        self.btn_stress.setEnabled(False)

    def _stress_point(self, n, tr, inf):
        self._stress_pts.append((n, tr, inf))
        tr0, inf0 = self._stress_pts[0][1], self._stress_pts[0][2]
        r = self.st_table.rowCount()
        self.st_table.insertRow(r)
        for c, v in enumerate([str(n), f"{tr:.0f}", f"{inf:.0f}",
                               f"{tr/tr0*100:.1f}" if tr0 else "—",
                               f"{inf/inf0*100:.1f}" if inf0 else "—"]):
            self.st_table.setItem(r, c, QTableWidgetItem(v))
        if HAS_PG:
            xs = [p[0] for p in self._stress_pts]
            self.c_tr.setData(xs, [p[1] for p in self._stress_pts])
            self.c_inf.setData(xs, [p[2] for p in self._stress_pts])

    def _stress_done(self, r):
        self.btn_stress.setEnabled(True)
        self.update_info()
        self.refresh_experts()
        vt = "ПРОЙДЕН" if abs(r["train_delta_pct"]) < 5 else "НЕ ПРОЙДЕН"
        vi = "ПРОЙДЕН" if abs(r["infer_delta_pct"]) < 5 else "НЕ ПРОЙДЕН"
        m = (f"+{r['added']} | Δtrain {r['train_delta_pct']:+.1f}% ({vt}) | "
             f"Δinfer {r['infer_delta_pct']:+.1f}% ({vi})")
        self.st_status.setText(m)
        self.log("Стресс-тест: " + m)

    # ---------- curriculum ----------
    def _stage_text(self, s):
        mode = getattr(s, "mode", "—")
        return f"{s.name} | mode={mode} | путей:{len(s.paths)} | шагов:{s.steps} | lr={s.lr}"

    def _stages(self):
        return [self.curr_list.item(i).data(Qt_UserRole) for i in range(self.curr_list.count())]

    def add_stage(self):
        d = StageDialog(lambda: self.data_paths, parent=self)
        if _exec(d) == _DLG_ACCEPTED:
            s = d.result_stage()
            if not s.paths:
                QMessageBox.warning(self, "—", "Этап без путей.")
                return
            it = QListWidgetItem(self._stage_text(s))
            it.setData(Qt_UserRole, s)
            self.curr_list.addItem(it)

    def edit_stage(self, item=None):
        item = item or self.curr_list.currentItem()
        if item is None:
            return
        d = StageDialog(lambda: self.data_paths, stage=item.data(Qt_UserRole), parent=self)
        if _exec(d) == _DLG_ACCEPTED:
            s = d.result_stage()
            item.setData(Qt_UserRole, s)
            item.setText(self._stage_text(s))

    def rm_stage(self):
        r = self.curr_list.currentRow()
        if r >= 0:
            self.curr_list.takeItem(r)

    def move_stage(self, d):
        r = self.curr_list.currentRow()
        n = r + d
        if 0 <= r < self.curr_list.count() and 0 <= n < self.curr_list.count():
            it = self.curr_list.takeItem(r)
            self.curr_list.insertItem(n, it)
            self.curr_list.setCurrentRow(n)

    def save_plan(self):
        st = self._stages()
        if not st:
            return
        p, _ = QFileDialog.getSaveFileName(self, "План", "curriculum/plan.json", "*.json")
        if p:
            from dataclasses import asdict
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            Path(p).write_text(json.dumps([asdict(s) for s in st], ensure_ascii=False, indent=2),
                               encoding="utf-8")
            self.log(f"План: {p}")

    def load_plan(self):
        p, _ = QFileDialog.getOpenFileName(self, "План", "curriculum", "*.json")
        if not p:
            return
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            self.curr_list.clear()
            allowed = set(CurriculumStage.__dataclass_fields__.keys())
            for d in data:
                s = CurriculumStage(**{k: v for k, v in d.items() if k in allowed})
                if "mode" in allowed and "mode" in d:
                    s.mode = d["mode"]
                it = QListWidgetItem(self._stage_text(s))
                it.setData(Qt_UserRole, s)
                self.curr_list.addItem(it)
        except Exception:
            QMessageBox.critical(self, "План", traceback.format_exc())

    def run_curr(self):
        if not self.require() or self._busy():
            return
        st = self._stages()
        if not st:
            QMessageBox.warning(self, "—", "Добавь этапы.")
            return
        self.curr_bar.setMaximum(len(st))
        self.curr_bar.setValue(0)
        w = CurrWorker(self.model, self.backend, self.tokenizer, st,
                       min(self.seq_spin.value(), 256), self.clean_check.isChecked())
        w.stage_start.connect(lambda i, n: (self.curr_bar.setValue(i),
                                            self.train_status.setText(f"Этап {i+1}/{len(st)}: {n}")))
        w.log.connect(self.log)
        self._start("curr", w, self._curr_done, lambda e: QMessageBox.critical(self, "Curriculum", e))
        self.btn_train.setEnabled(False)

    def _curr_done(self, r):
        self.btn_train.setEnabled(True)
        self.curr_bar.setValue(self.curr_bar.maximum())
        self.train_status.setText(f"Curriculum: {r['stages_done']} этапов")
        self.log(str(r))
        self.update_info()
        self.refresh_experts()

    def start_train(self):
        if not self.require() or self._busy():
            return
        if not self.data_paths:
            QMessageBox.warning(self, "—", "Добавь данные.")
            return
        try:
            texts = load_texts(self.data_paths, clean_json=self.clean_check.isChecked())
            if not texts:
                raise RuntimeError("Тексты не прочитаны.")
            steps, ok = QInputDialog.getInt(self, "Шаги", "Число шагов:", 1000, 1, 1000000)
            if not ok:
                return
            lr, ok = QInputDialog.getDouble(self, "LR", "Learning rate:", 3e-4, 1e-8, 1.0, 7)
            if not ok:
                return
            self.model.set_train_mode(self.train_mode.currentText())
            self.update_info()
            w = TrainWorker(self.model, self.backend, self.tokenizer, texts,
                            dict(steps=steps, block_size=min(self.seq_spin.value(), 256), lr=lr))
            w.log.connect(self.log)
            self._start("train", w, self._train_done,
                        lambda e: (self.btn_train.setEnabled(True), QMessageBox.critical(self, "Ошибка", e)))
            self.btn_train.setEnabled(False)
            self.train_status.setText(f"{self.backend}: {steps} шагов, lr={lr}")
        except Exception:
            QMessageBox.critical(self, "Ошибка", traceback.format_exc())

    def _train_done(self, r):
        self.btn_train.setEnabled(True)
        self.train_status.setText(f"Готово: steps={r.get('steps_done')} | loss={r.get('last_loss')}")
        self.log(str(r))
        self.update_info()
        self.refresh_experts()

    # ---------- чат ----------
    def _bubble(self, layout, role, text="", prompt="", source="chat"):
        b = Bubble(role, text, prompt=prompt, source=source)
        b.rated.connect(self._rated)
        layout.insertWidget(layout.count() - 1, b)
        return b

    def _rated(self, prompt, resp, rating, comment, source):
        self.ratings.add(prompt, resp, rating, comment, source)
        self.refresh_rlhf()

    def _hist(self):
        return "\n".join(f"{r}: {t}" for r, t in self.chat_history)

    def _gen_params(self):
        return dict(max_new_tokens=self.max_new.value(), temperature=self.temp.value(),
                    top_p=self.top_p.value(), sample_top_k=self.sample_k.value(),
                    stop_sequences=[s.replace("\\n", "\n")
                                    for s in self.stop_seqs.text().split("|") if s])

    def send_chat(self):
        if not self.require():
            return
        txt = self.prompt_edit.toPlainText().strip()
        if not txt:
            return
        self._bubble(self.chat_layout, "Пользователь", txt, prompt=self._hist())
        self.chat_history.append(("Пользователь", txt))
        prefix = self._hist() + "\nАссистент: "
        b = self._bubble(self.chat_layout, "Ассистент", "...", prompt=prefix)
        b.prefix = prefix
        b.continue_btn = QPushButton("Продолжить")
        b.continue_btn.setVisible(False)
        b.continue_btn.clicked.connect(lambda: self._continue(b))
        b.layout().addWidget(b.continue_btn)
        self._launch_gen(b, prefix, "", True)

    def _continue(self, b):
        b.continue_btn.setVisible(False)
        self._launch_gen(b, b.prefix + b.text, b.text, False)

    def _launch_gen(self, b, prompt, base, upd):
        w = GenerateWorker(self.model, self.tokenizer, prompt, base, self._gen_params())
        w.token.connect(lambda g, s, t: b.set_text(t))
        w.token.connect(lambda g, s, t: self.gen_stats.setText(f"tok {g} | {s} tok/s"))
        self._start("gen", w, lambda r: self._gen_done(r, b, upd),
                    lambda e: (self.btn_send.setEnabled(True), QMessageBox.critical(self, "Генерация", e)))
        self.btn_send.setEnabled(False)

    def _gen_done(self, r, b, upd):
        self.btn_send.setEnabled(True)
        b.set_text(r["text"])
        reason = r.get("stop_reason", "max_tokens")
        self.gen_stats.setText(f"{r['generated']} ток | {r['tokens_per_sec']:.1f} tok/s | {reason}")
        if reason == "max_tokens":
            b.continue_btn.setVisible(True)
        if upd:
            self.chat_history.append(("Ассистент", r["text"]))

    def clear_chat(self):
        self.chat_history.clear()
        while self.chat_layout.count() > 1:
            it = self.chat_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

    # ---------- самообучение ----------
    def start_sp(self):
        if not self.require() or self._busy():
            return
        loop = SelfPlayLoop(self.model, self.tokenizer, max_turns=self.sp_turns.value(),
                            turn_tokens=self.sp_tokens.value(), temperature=self.sp_temp.value())
        seed = "" if self.sp_mode.currentText() == "free" else self.sp_seed.text()
        w = SelfPlayWorker(loop, seed)
        w.message.connect(self._sp_msg)
        self._start("sp", w, self._sp_done,
                    lambda e: (self.btn_sp.setEnabled(True), QMessageBox.critical(self, "Ошибка", e)))
        self.btn_sp.setEnabled(False)
        self.sp_status.setText("Идёт...")

    def _sp_msg(self, turn, role, msg, tr):
        prompt = "\n".join(f"{t['role']}: {t['content']}" for t in tr[:-1])
        self._bubble(self.sp_layout, role, msg, prompt=prompt, source="selfplay")

    def _sp_done(self, tr):
        self.btn_sp.setEnabled(True)
        self.sp_status.setText(f"Готово: {len(tr)} реплик")
        self.refresh_rlhf()

    # ---------- RLHF ----------
    def refresh_rlhf(self):
        allr = self.ratings.load_all()
        ch = self.ratings.build_chosen_only()
        self.rlhf_stats.setText(f"Оценок: {len(allr)} | одобрено: {len(ch)}")
        self.rating_table.setRowCount(len(allr))
        for i, r in enumerate(allr):
            self.rating_table.setItem(i, 0, QTableWidgetItem(r.get("source", "")))
            sign = "+" if r["rating"] > 0 else "-" if r["rating"] < 0 else "0"
            it = QTableWidgetItem(sign)
            it.setForeground(Qt_Green if r["rating"] > 0 else Qt_Red if r["rating"] < 0 else Qt_Gray)
            self.rating_table.setItem(i, 1, it)
            self.rating_table.setItem(i, 2, QTableWidgetItem(r["prompt"][:80]))
            self.rating_table.setItem(i, 3, QTableWidgetItem(r["response"][:80]))
            self.rating_table.setItem(i, 4, QTableWidgetItem(r.get("comment", "")[:60]))

    def del_ratings(self):
        rows = sorted({i.row() for i in self.rating_table.selectedIndexes()})
        if rows and QMessageBox.question(self, "Удалить", f"{len(rows)}?") == _MB_YES:
            self.ratings.delete(rows)
            self.refresh_rlhf()

    def export_ratings(self):
        p, _ = QFileDialog.getSaveFileName(self, "Экспорт", "ratings/export.jsonl", "*.jsonl")
        if p:
            self.log(f"Экспорт: {self.ratings.export(p)} → {p}")

    def train_chosen(self):
        if not self.require() or self._busy():
            return
        ch = self.ratings.build_chosen_only()
        if not ch:
            QMessageBox.warning(self, "—", "Нет 👍 ответов.")
            return
        steps, ok = QInputDialog.getInt(self, "Дообучение", f"Пар: {len(ch)}. Шагов:",
                                        max(50, len(ch) * 10), 1, 1000000)
        if not ok:
            return
        texts = [f"{c['prompt']}{c['response']}" for c in ch]
        self.model.set_train_mode("experts_router")
        w = TrainWorker(self.model, self.backend, self.tokenizer, texts,
                        dict(steps=steps, block_size=min(self.seq_spin.value(), 256), lr=1e-4))
        w.log.connect(self.log)
        self._start("train", w, self._train_done,
                    lambda e: (self.btn_train.setEnabled(True), QMessageBox.critical(self, "Ошибка", e)))
        self.btn_train.setEnabled(False)

    # ---------- тесты ----------
    def t_parity(self):
        if not HAS_PARITY:
            self.tests_out.append("Паритет: функция check_gradient_parity отсутствует в core.")
            return
        try:
            r = core.check_gradient_parity()
            self.tests_out.append(f"Паритет: {'ПРОЙДЕН' if r['ok'] else 'НЕ ПРОЙДЕН'} | "
                                  f"loss_diff={r['loss_diff']:.3e} | grad_diff={r['max_grad_diff']:.3e}")
        except Exception:
            self.tests_out.append(traceback.format_exc())

    def t_roundtrip(self):
        if not (HAS_CONV and self.require(False)):
            self.tests_out.append("Round-trip: нужны конвертеры в core и модель.")
            return
        try:
            import tempfile
            tmp = Path(tempfile.mkdtemp(prefix="emoe_rt_"))
            rng = np.random.default_rng(3)
            V = self.model.cfg.vocab_size
            x = rng.integers(0, V, (1, 16)).astype(np.int64)
            y = rng.integers(0, V, (1, 16)).astype(np.int64)

            def L(m, t):
                if t:
                    with torch.no_grad():
                        return float(m(torch.from_numpy(x), targets=torch.from_numpy(y))["loss"].item())
                return float(m.forward(x, targets=y)["loss"])
            if self.backend == "torch":
                l0 = L(self.model, True)
                self.model.save(tmp / "a.pt") if hasattr(self.model, "save") else torch.save(
                    {"config": self.model.cfg.to_dict(), "state_dict": self.model.state_dict()}, tmp / "a.pt")
                core.convert_torch_to_numpy(tmp / "a.pt", tmp / "b.npz")
                m1, _ = NumpyEMoE.load(tmp / "b.npz")
                l1 = L(m1, False)
                core.convert_numpy_to_torch(tmp / "b.npz", tmp / "c.pt")
                ck = torch.load(tmp / "c.pt", map_location="cpu", weights_only=False)
                m2 = TorchEMoE(EMoEConfig.from_dict(ck["config"]))
                m2.load_state_dict(ck["state_dict"], strict=False)
                l2 = L(m2, True)
            else:
                l0 = L(self.model, False)
                self.model.save(tmp / "a.npz")
                core.convert_numpy_to_torch(tmp / "a.npz", tmp / "b.pt")
                ck = torch.load(tmp / "b.pt", map_location="cpu", weights_only=False)
                m1 = TorchEMoE(EMoEConfig.from_dict(ck["config"]))
                m1.load_state_dict(ck["state_dict"], strict=False)
                l1 = L(m1, True)
                core.convert_torch_to_numpy(tmp / "b.pt", tmp / "c.npz")
                m2, _ = NumpyEMoE.load(tmp / "c.npz")
                l2 = L(m2, False)
            d = max(abs(l0 - l1), abs(l1 - l2), abs(l0 - l2))
            self.tests_out.append(f"Round-trip: {'ПРОЙДЕН' if d < 1e-5 else 'НЕ ПРОЙДЕН'} | "
                                  f"{l0:.8f} → {l1:.8f} → {l2:.8f} | Δ={d:.3e}")
        except Exception:
            self.tests_out.append(traceback.format_exc())

    def t_frozen(self):
        if not self.require(False):
            return
        try:
            self.model.set_train_mode("experts_router")
            if self.backend == "numpy":
                exp = sum(p.data.size for l in self.model.layers
                          for e in l.experts for p in e.trainable_params())
                bus = sum(p.data.size for l in self.model.layers
                          for p in getattr(l, "bus", type("X", (), {"trainable_params": lambda s: []})()).trainable_params()) \
                    if HAS_BUS else -1
            else:
                exp = sum(p.numel() for l in self.model.layers
                          for e in l.experts for p in e.parameters() if p.requires_grad)
                bus = sum(p.numel() for l in self.model.layers
                          for p in l.bus.parameters() if p.requires_grad) if HAS_BUS else -1
            self.tests_out.append(f"Заморозка: experts trainable={exp}"
                                  + (f" | bus trainable={bus} (ожидается 0)" if bus >= 0
                                     else " | bus отсутствует в старой архитектуре"))
            self.update_info()
        except Exception:
            self.tests_out.append(traceback.format_exc())

    def t_bpe(self):
        if not HAS_BPE:
            self.tests_out.append("BPE: класс отсутствует в текущем core.")
            return
        try:
            import tempfile
            t = core.NumpyBPETokenizer()
            t.train(["Привет мир, проверка токенизатора. " * 40,
                     "The quick brown fox jumps over the lazy dog. " * 40], vocab_size=400)
            s = "Привет мир! Проверка."
            ids = t.encode(s)
            p = Path(tempfile.mkdtemp()) / "t.json"
            t.save(p)
            t2 = core.NumpyBPETokenizer().load(p)
            ok = t.decode(ids) == s and t2.encode(s) == ids
            self.tests_out.append(f"BPE без spm: {'ПРОЙДЕН' if ok else 'НЕ ПРОЙДЕН'} | vocab={t.vocab_size}")
        except Exception:
            self.tests_out.append(traceback.format_exc())

    def t_env(self):
        lines = [f"Qt binding: {QT_BINDING}", f"python: {sys.version.split()[0]}",
                 f"exe: {sys.executable}", f"cwd: {os.getcwd()}"]
        try:
            from importlib.metadata import version
            for pkg in ("PySide6", "PySide6-Essentials", "PySide6-Addons", "shiboken6",
                        "PyQt6", "PyQt6-Qt6", "pyqtgraph", "numpy", "torch"):
                try:
                    lines.append(f"  {pkg:20s} {version(pkg)}")
                except Exception:
                    lines.append(f"  {pkg:20s} —")
        except Exception:
            pass
        here = Path(__file__).parent
        for n in ("PySide6", "shiboken6", "PyQt6", "numpy", "torch", "emoe_core"):
            for c in (here / f"{n}.py", here / n):
                if c.exists() and n != "emoe_core":
                    lines.append(f"  [!] затенение: {c}")
        lines.append(f"core: BPE={HAS_BPE} conv={HAS_CONV} parity={HAS_PARITY} bus={HAS_BUS}")
        if _qt_err:
            lines.append("Предупреждения загрузки: " + "; ".join(_qt_err))
        self.tests_out.append("\n".join(lines))


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(_exec(app))


if __name__ == "__main__":
    main()
