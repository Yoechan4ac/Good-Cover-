"""Japanese desktop front end for the same checked file operations as the CLI."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from tkinter import filedialog, ttk

from .arrays import save_bytes
from .files import compress_file, decompress_file, train_file

INK = "#172f38"
TEAL = "#006e66"
MUTED = "#49646d"
LINE = "#cddbdc"
BG = "#f2f6f6"
WHITE = "#ffffff"
RED = "#9f382c"
FONT = "Yu Gothic UI" if sys.platform == "win32" else "sans-serif"
MODES = ("モデル学習", "圧縮", "復元")
ACTIONS = ("学習してモデルを保存", "圧縮して精度を確認", "復元して保存")
FILE_TYPES = {
    "array": [("数値配列", "*.npy *.csv")],
    "model": [("モデル", "*.gcm *.pt")],
    "archive": [("圧縮ファイル", "*.gcz")],
}


def demo_folder():
    root = (
        Path(sys.executable).parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[1]
    )
    for path in (root / "sample", root / "demo_run", Path.cwd() / "demo_run"):
        if (path / "features.npy").is_file() and (path / "model.gcm").is_file():
            return path
    return None


def suggest(source, mode):
    path = Path(source)
    name = path.stem + (".restored" if mode == 2 else "")
    ext = (".gcm", ".gcz", ".npy")[mode]
    return available(path.with_name(name + ext))


def available(path):
    candidate = path
    n = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}-{n}{path.suffix}")
        n += 1
    return str(candidate)


def readable(size):
    for unit in ["B", "KiB", "MiB", "GiB"]:
        if size < 1024 or unit == "GiB":
            return f"{size:,.0f} B" if unit == "B" else f"{size:,.2f} {unit}"
        size /= 1024


def message(exc):
    text = str(exc)
    for marker, hint in [
        ("output already exists", "同名のファイルがあります。別の保存先を指定してください。"),
        ("model expects", "モデルの特徴量数と配列の最後の軸が一致しません。"),
        ("CSV names", "学習時の列名と順番を確認してください。"),
        ("external model required", "圧縮に使用したモデルを選んでください。"),
        ("wrong model", "モデルが一致しません。圧縮に使用したモデルを選んでください。"),
        ("checksum", "ファイルが破損しています。元のファイルを再確認してください。"),
        ("expected GC", "ファイル形式が違います。拡張子と形式を確認してください。"),
        ("distinct vectors", "学習には異なる値を持つベクトルが12件以上必要です。"),
        ("NaN", "欠損値または無限大があります。入力データを確認してください。"),
        ("could not convert", "数値を読み取れません。CSVの見出しと各列の値を確認してください。"),
        ("max_error", "指定した誤差を満たせません。数値の単位と許容誤差を確認してください。"),
        ("CSV requires", "多次元配列の復元先には .npy を選んでください。"),
        ("latent must", "潜在次元は1以上で、特徴量数と学習件数の範囲内にしてください。"),
        ("No module named", "必要なライブラリがありません。セットアップ手順を確認してください。"),
    ]:
        if marker in text:
            return hint
    return text[:400] or type(exc).__name__


def label(parent, text, size=14, color=INK, bold=False, **kwargs):
    return tk.Label(
        parent,
        text=text,
        font=(FONT, -size, "bold" if bold else "normal"),
        fg=color,
        bg=parent["bg"],
        bd=0,
        anchor="w",
        justify="left",
        **kwargs,
    )


def button(parent, text, action, *, primary=False, **kwargs):
    bg, fg = (TEAL, WHITE) if primary else ("#e5eeee", INK)
    return tk.Button(
        parent,
        text=text,
        command=action,
        bg=bg,
        fg=fg,
        cursor="hand2",
        activebackground="#09534f" if primary else "#d2e6e3",
        activeforeground=fg,
        relief="flat",
        bd=0,
        font=(FONT, -14, "bold"),
        padx=14,
        pady=8,
        **kwargs,
    )


def field(parent, var, width=12):
    return tk.Entry(
        parent,
        textvariable=var,
        bg=WHITE,
        fg=INK,
        relief="flat",
        highlightthickness=1,
        highlightbackground=LINE,
        highlightcolor=TEAL,
        width=width,
        font=(FONT, -14),
        insertbackground=TEAL,
        selectbackground=TEAL,
    )


class Desktop:
    def __init__(self, root):
        self.root = root
        root.title("Good Cover  |  特徴量の圧縮と復元")
        root.configure(bg=BG)
        root.geometry("982x682")
        root.minsize(900, 645)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.mode, self.running = 1, False
        self.events = Queue()
        self.paths = [[tk.StringVar() for _ in range(3)] for _ in MODES]
        self.headers = [tk.BooleanVar() for _ in range(2)]
        self.bits = tk.StringVar(value="10")
        self.bound = tk.StringVar()
        self.embed = tk.BooleanVar(value=True)
        self.latent = tk.StringVar()
        self.standard = tk.BooleanVar()
        self.method = tk.StringVar(value="局所 PCA")
        self.demo = demo_folder()
        self.last = None
        self._header()
        main = tk.Frame(root, bg=BG)
        main.pack(fill="both", expand=True, padx=28, pady=(0, 23))
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, minsize=343)
        main.rowconfigure(0, weight=1)
        self.form = tk.Frame(main, bg=WHITE, padx=23, pady=18)
        self.form.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        self.result = tk.Frame(main, bg=WHITE, padx=21, pady=18, width=343)
        self.result.grid(row=0, column=1, sticky="nsew")
        self.result.pack_propagate(False)
        self.show(1)

    def _header(self):
        head = tk.Frame(self.root, bg=INK)
        head.pack(fill="x")
        glyph = tk.Canvas(head, width=52, height=50, bg=INK, highlightthickness=0)
        glyph.pack(side="left", padx=(25, 9), pady=10)
        for x, y, color in ((8, 16, "#4bada5"), (21, 16, "#e8faf6"), (14, 5, "#84e4c2")):
            glyph.create_oval(x, y, x + 23, y + 23, width=2, outline=color)
        label(head, "Good Cover", 23, WHITE, True).pack(side="left")
        label(head, "特徴量の圧縮と復元", 15, "#c4dcdb").pack(side="left", padx=18)
        label(head, "ローカル処理", 13, "#9ee3d5", True).pack(side="right", padx=30)
        nav = tk.Frame(self.root, bg=BG)
        nav.pack(fill="x", padx=28, pady=(16, 15))
        self.tabs = []
        for i, name in enumerate(MODES):
            b = button(nav, f"{i + 1}    {name}", lambda i=i: self.show(i), width=13)
            b.pack(side="left", padx=(0, 6))
            self.tabs.append(b)
        if self.demo is not None:
            button(nav, "128次元の例を使う", self.use_demo).pack(side="right")

    def _path(self, title, index, file_type):
        var = self.paths[self.mode][index]
        label(self.form, title, 13, MUTED, True).pack(fill="x", pady=(9, 4))
        row = tk.Frame(self.form, bg=WHITE)
        row.pack(fill="x")
        entry = field(row, var, 1)
        entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))
        entry.xview_moveto(1)

        def choose():
            if index == 2:
                ext = (".gcm", ".gcz", ".npy")[self.mode]
                opts = [("保存ファイル", "*" + ext)]
                if self.mode == 2:
                    opts.append(("2次元のCSV", "*.csv"))
                path = filedialog.asksaveasfilename(
                    parent=self.root,
                    title=title,
                    defaultextension=ext,
                    filetypes=opts,
                    initialfile=Path(var.get()).name,
                )
            else:
                path = filedialog.askopenfilename(
                    parent=self.root, title=title, filetypes=FILE_TYPES[file_type]
                )
            if not path:
                return
            var.set(str(Path(path)))
            entry.xview_moveto(1)
            if index == 0:
                self.paths[self.mode][2].set(suggest(path, self.mode))
                if self.mode < 2 and path.lower().endswith(".npy"):
                    self.headers[self.mode].set(False)
                if self.mode == 2:
                    self.paths[2][1].set("")

        button(row, "参照…", choose).pack(side="right")

    def show(self, mode):
        if self.running:
            return
        self.mode = mode
        for i, b in enumerate(self.tabs):
            b.configure(
                bg=INK if i == mode else "#e2ebeb",
                fg=WHITE if i == mode else MUTED,
                activeforeground=WHITE if i == mode else INK,
                activebackground=TEAL if i == mode else "#d2e6e3",
            )
        for w in self.form.winfo_children():
            w.destroy()
        title = ("特徴量からモデルを作る", "配列を圧縮する", "配列を復元する")[mode]
        label(self.form, title, 20, INK, True).pack(fill="x", pady=(0, 3))
        action = tk.Frame(self.form, bg=WHITE)
        action.pack(side="bottom", fill="x", pady=(8, 0))
        self.progress = ttk.Progressbar(action, mode="indeterminate", length=120)
        self.submit = button(action, ACTIONS[mode], self.start, primary=True)
        self.submit.pack(side="right")
        if mode < 2:
            self._path("入力データ   .npy / .csv", 0, "array")
        else:
            self._path("圧縮ファイル   .gcz", 0, "archive")
        if mode == 1:
            self._path("学習済みモデル   .gcm / .pt", 1, "model")
        elif mode == 2:
            self._path("外部モデル   同梱済みの場合は空欄", 1, "model")
        self._path(("保存先   .gcm", "保存先   .gcz", "保存先   .npy / .csv")[mode], 2, None)
        if mode < 2:
            self._check("CSVの先頭行を列名として読む", self.headers[mode])
        if mode == 0:
            row = tk.Frame(self.form, bg=WHITE)
            row.pack(fill="x", pady=(8, 4))
            label(row, "方式", 14, MUTED, True).pack(side="left", padx=(0, 9))
            methods = ["局所 PCA"] + (["チャート AE"] if importlib.util.find_spec("torch") else [])
            ttk.Combobox(
                row,
                state="readonly",
                values=methods,
                textvariable=self.method,
                width=13,
                font=(FONT, -14),
            ).pack(side="left")
            label(row, "潜在次元", 14, MUTED, True).pack(side="left", padx=(20, 9))
            field(row, self.latent, 7).pack(side="left", ipady=4)
            label(row, "空欄で自動", 13, MUTED).pack(side="left", padx=8)
            self._check("特徴量ごとに標準化する", self.standard)
            label(
                self.form, "単位の異なる列を同じ重みで扱いたいときに選択します。", 13, MUTED
            ).pack(fill="x", pady=4)
        if mode == 1:
            row = tk.Frame(self.form, bg=WHITE)
            row.pack(fill="x", pady=(8, 1))
            label(row, "ビット数", 14, MUTED, True).pack(side="left", padx=(0, 9))
            ttk.Combobox(
                row,
                textvariable=self.bits,
                state="readonly",
                values=(4, 6, 8, 10, 12, 14, 16),
                width=4,
                font=(FONT, -14),
            ).pack(side="left")
            label(row, "最大絶対誤差", 14, MUTED, True).pack(side="left", padx=(19, 8))
            field(row, self.bound, 9).pack(side="left", ipady=4)
            label(row, "空欄で制限なし", 13, MUTED).pack(side="left", padx=8)
            self._check("復元用の重みを同梱する（推奨）", self.embed)
        if mode == 2:
            label(self.form, "3軸以上の配列は .npy で保存してください。", 14, MUTED).pack(
                fill="x", pady=(18, 6)
            )
            label(
                self.form, "モデルを別に保存した場合は、圧縮に使ったものを指定します。", 14, MUTED
            ).pack(fill="x", pady=4)
        self.reset_result()

    def _check(self, title, variable):
        tk.Checkbutton(
            self.form,
            text=title,
            variable=variable,
            font=(FONT, -14),
            bg=WHITE,
            activebackground=WHITE,
            selectcolor=WHITE,
            fg=INK,
            cursor="hand2",
            bd=0,
            anchor="w",
        ).pack(fill="x", pady=(8, 0))

    def use_demo(self):
        if self.running:
            return
        if self.mode == 0 and (self.demo / "train.npy").is_file():
            self.paths[0][0].set(str(self.demo / "train.npy"))
            self.paths[0][2].set(suggest(self.demo / "train.npy", 0))
            self.headers[0].set(False)
            self.show(0)
            return
        if self.mode == 2 and (self.demo / "example.gcz").is_file():
            self.paths[2][0].set(str(self.demo / "example.gcz"))
            self.paths[2][1].set("")
            self.paths[2][2].set(suggest(self.demo / "example.gcz", 2))
            self.show(2)
            return
        self.paths[1][0].set(str(self.demo / "features.npy"))
        self.paths[1][1].set(str(self.demo / "model.gcm"))
        self.paths[1][2].set(suggest(self.demo / "features.npy", 1))
        self.headers[1].set(False)
        self.bits.set("10")
        self.bound.set("")
        self.embed.set(True)
        self.show(1)

    def reset_result(self, title="使い方", body=None, color=TEAL):
        for w in self.result.winfo_children():
            w.destroy()
        label(self.result, title, 17, color, True).pack(fill="x", pady=(0, 16))
        if body is not None:
            if body:
                label(self.result, body, 15, INK, wraplength=289).pack(fill="x")
            return
        notes = [
            ("学習データ", "最後の軸が特徴量です。異なるベクトルが12件以上必要です。"),
            (
                "モデル",
                "初めてのデータは「モデル学習」で作成します。既存の .pt は信頼できるものだけを開いてください。",
            ),
            ("復元ファイル", "重みを同梱した .gcz は、元の配列やモデルがなくても復元できます。"),
        ]
        for heading, content in (
            notes[self.mode],
            (
                (
                    "方式の選択",
                    "局所 PCA は短時間で試せます。チャート AE はニューラルネットで学習します。",
                ),
                (
                    "誤差の指定",
                    "空欄なら誤差の上限を設けません。上限を入力すると各数値の誤差を補正し、保存前に確認します。",
                ),
                (
                    "配列の形",
                    "元の軸の順とサイズを維持します。CSVの列名は入力時に指定した場合のみ復元します。",
                ),
            )[self.mode],
            (
                "元データの保管",
                "非可逆圧縮です。用途に合う精度か確認するまで元データを保管してください。",
            ),
        ):
            label(self.result, heading, 14, INK, True).pack(fill="x")
            label(self.result, content, 14, MUTED, wraplength=289).pack(fill="x", pady=(4, 19))

    def start(self):
        if self.running:
            return
        mode = self.mode
        src, model, output = (v.get().strip() for v in self.paths[mode])
        try:
            if not src or not output or (mode == 1 and not model):
                raise ValueError("入力、必要なモデル、保存先を選んでください。")
            if self.last and output == self.last[2] and Path(output).is_file():
                output = available(Path(output))
                self.paths[mode][2].set(output)
            opts = {}
            if mode < 2:
                opts["header"] = self.headers[mode].get()
            if mode == 0:
                text = self.latent.get().strip()
                opts.update(
                    method="linear" if self.method.get() == "局所 PCA" else "cae",
                    latent=int(text) if text else None,
                    standardize=self.standard.get(),
                )
            else:
                opts["model"] = model or None
            if mode == 1:
                bound = self.bound.get().strip()
                opts.update(
                    bits=int(self.bits.get()),
                    max_error=float(bound) if bound else None,
                    embed=self.embed.get(),
                )
        except ValueError as exc:
            msg = str(exc) if not str(exc).isascii() else "設定欄には数値を入力してください。"
            self.reset_result("設定を確認してください", msg, RED)
            return
        self.running = True
        for panel in self.form.winfo_children():
            for widget in (panel, *panel.winfo_children()):
                if isinstance(widget, (tk.Button, tk.Entry, tk.Checkbutton, ttk.Combobox)):
                    widget.configure(state="disabled")
        self.submit.config(state="disabled", text="処理中…")
        self.progress.pack(side="left", fill="x", expand=True, padx=(0, 20))
        self.progress.start(10)
        self.reset_result("処理しています", "この画面を開いたままお待ちください。")

        def worker():
            try:
                data = (train_file, compress_file, decompress_file)[mode](src, output, **opts)
                self.events.put((data, src, output, opts))
            except Exception as exc:
                self.events.put(exc)

        Thread(target=worker, daemon=True).start()
        self.root.after(100, self.poll)

    def poll(self):
        try:
            result = self.events.get_nowait()
        except Empty:
            self.root.after(100, self.poll)
            return
        self.progress.stop()
        self.running = False
        self.show(self.mode)
        if isinstance(result, Exception):
            self.reset_result("処理できませんでした", message(result), RED)
            return
        self.last = result
        stats, src, output, opts = result
        if self.mode == 0:
            for var, val in zip(self.paths[1], (src, output, suggest(src, 1)), strict=True):
                var.set(val)
            self.headers[1].set(opts["header"])
        if self.mode == 1:
            self.paths[2][0].set(output)
            self.paths[2][1].set(opts["model"] if not opts["embed"] else "")
            self.paths[2][2].set(suggest(output, 2))
        self.render_stats(stats, output)

    def render_stats(self, stats, output):
        self.reset_result(
            ("モデルを保存しました", "圧縮・検証が完了しました", "復元しました")[self.mode], ""
        )
        data = stats.get("test", stats)
        shape = " × ".join(map(str, data["shape"]))
        if self.mode != 2:
            ratio = data["compression_ratio"]
            label(self.result, f"{ratio:.2f} 倍", 30, TEAL if ratio > 1 else RED, True).pack(
                fill="x"
            )
            label(
                self.result,
                "テスト配列の圧縮率" if self.mode == 0 else "配列のバイト数 ÷ 保存容量",
                13,
                MUTED,
            ).pack(fill="x", pady=(0, 7))
            pair = f"{readable(data['array_bytes'])} → {readable(data['archive_bytes'])}"
            sim = data["mean_cosine"]
            rows = [
                ("容量", pair),
                ("潜在次元", str(data["latent"])),
                ("RMSE", f"{data['rmse']:.5g}"),
                ("最大絶対誤差", f"{data['max_abs']:.5g}"),
                ("平均コサイン", "—" if sim is None else f"{sim:.6f}"),
            ]
            if "lossless_npz_bytes" in data:
                rows.insert(1, ("可逆 NPZ の容量", readable(data["lossless_npz_bytes"])))
        else:
            rows = [
                ("配列の形", shape),
                ("データ型", data["dtype"]),
                ("復元後の容量", readable(data["output_file_bytes"])),
            ]
        for title, value in rows:
            row = tk.Frame(self.result, bg=WHITE)
            row.pack(fill="x", pady=3)
            label(row, title, 13, MUTED).pack(side="left")
            label(row, value, 14, INK, True, wraplength=207).pack(side="right")
        notes = []
        if self.mode == 1 and data.get("lossless_npz_bytes", float("inf")) <= data["archive_bytes"]:
            notes.append("この配列は可逆 NPZ の方が小さくなります。")
        if (data.get("relative_l2") or 0) > 0.10:
            notes.append("相対誤差が10%を超えました。精度を要確認。")
        if data["model_required"]:
            notes.append("復元には外部モデルが必要です。")
        if self.mode == 0 and not stats["training"].get(
            "target_met", stats["training"].get("test_ok", True)
        ):
            notes.append("誤差の目標を超過しました。詳細を確認してください。")
        if notes:
            label(self.result, "\n".join(notes), 13, RED, wraplength=289).pack(
                fill="x", pady=(7, 0)
            )
        else:
            name = Path(output).name
            label(
                self.result,
                name if len(name) <= 33 else "…" + name[-32:],
                13,
                MUTED,
                wraplength=289,
            ).pack(fill="x", pady=(10, 0))
        if self.mode < 2:
            button(
                self.result,
                ("このモデルで圧縮", "このファイルを復元")[self.mode],
                lambda: self.show(self.mode + 1),
                primary=True,
            ).pack(side="bottom", fill="x")
        actions = tk.Frame(self.result, bg=WHITE)
        actions.pack(side="bottom", fill="x", pady=7)
        if sys.platform == "win32":
            button(
                actions, "保存先を開く", lambda: os.startfile(str(Path(output).resolve().parent))
            ).pack(side="right", fill="x", expand=True, padx=(6, 0))
        button(actions, "詳細を JSON 保存", self.save_report).pack(
            side="left", fill="x", expand=True
        )

    def save_report(self):
        if not self.last or self.running:
            return
        stats, src, output, opts = self.last
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="検証結果を保存",
            initialfile=Path(output).name + ".json",
            defaultextension=".json",
            filetypes=[("検証結果", "*.json")],
        )
        if path:
            try:
                data = json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False).encode()
                save_bytes(path, data, inputs=(src, output, opts.get("model")))
            except (ValueError, OSError) as exc:
                from tkinter import messagebox

                messagebox.showerror("保存できません", message(exc), parent=self.root)

    def close(self):
        if not self.running:
            self.root.destroy()
        else:
            self.reset_result("処理中です", "ファイルの保存が終わってから閉じてください。")


def main():
    root = tk.Tk()
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        try:
            root.iconbitmap(sys.executable)
        except tk.TclError:
            pass
    Desktop(root)
    root.mainloop()
    return 0
