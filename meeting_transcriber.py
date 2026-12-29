"""Meeting Transcriber - rekam audio meeting (mic + suara speaker) lalu buat transkrip, semua lokal.

Mic        -> dilabeli "Saya"
Speaker    -> dilabeli "Lawan bicara" (suara peserta Zoom / Meet dari speaker/headset)
"""
import difflib
import os
import queue
import re
import threading
import time
import wave
import warnings
import tkinter as tk
from datetime import datetime
from tkinter import ttk, messagebox, filedialog

import numpy as np

warnings.filterwarnings("ignore")  # soundcard cerewet soal data discontinuity

SR = 16000
CHUNK = 1600  # 0.1 detik
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "Rekaman")
MODEL_NAME = "small"
MODELS = {"Cepat (small)": "small", "Akurat (medium)": "medium"}
MODEL_SIZE = {"small": "460 MB", "medium": "1,5 GB"}


def model_cached(name):
    try:
        from faster_whisper.utils import download_model
        download_model(name, local_files_only=True)
        return True
    except Exception:  # noqa: BLE001
        return False
LANGS = {"Indonesia": "id", "English": "en", "Otomatis": None}
LABELS = {"mic": "Saya", "spk": "Lawan bicara"}


MIN_LOGPROB = -1.0       # segmen dengan keyakinan di bawah ini dibuang
ECHO_OVERLAP = 0.5       # >= 50% kata segmen mic juga ada di speaker pada waktu yang sama -> dianggap gema
ECHO_MARGIN = 3.0        # detik toleransi selisih waktu mic vs speaker


def _words(text):
    return re.findall(r"\w+", text.lower())


def remove_echo(segs):
    """Buang segmen mic yang hanya mengulang suara speaker (suara lawan bicara yang tertangkap mic)."""
    spk = [s for s in segs if s[2] == "spk"]
    kept = []
    for seg in segs:
        start, end, kind, text = seg
        if kind != "mic":
            kept.append(seg)
            continue
        mine = _words(text)
        near = {w for s in spk if s[0] - ECHO_MARGIN <= end and s[1] + ECHO_MARGIN >= start
                for w in _words(s[3])}
        if mine and near:
            hit = sum(1 for w in mine if w in near or difflib.get_close_matches(w, near, n=1, cutoff=0.8))
            if hit / len(mine) >= ECHO_OVERLAP:
                continue  # gema, buang
        kept.append(seg)
    return kept


def fmt(t):
    t = int(t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class TrackRecorder(threading.Thread):
    """Merekam satu sumber audio ke file WAV 16 kHz mono. Jeda sunyi diisi nol agar waktu tetap sinkron."""

    def __init__(self, kind, path, t0, stop_evt):
        super().__init__(daemon=True)
        self.kind, self.path, self.t0, self.stop_evt = kind, path, t0, stop_evt
        self.level = 0.0
        self.error = None
        self.active = False
        self.samples = 0

    def _open(self):
        """Kembalikan (fungsi_baca, fungsi_tutup). Mic via sounddevice, speaker via WASAPI loopback."""
        if self.kind == "mic":
            import sounddevice as sd
            stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=CHUNK)
            stream.start()
            return (lambda: stream.read(CHUNK)[0][:, 0]), (lambda: (stream.stop(), stream.close()))
        # speaker: soundcard butuh COM per-thread
        try:
            from soundcard import mediafoundation as mf
            self._com = mf._COMLibrary()  # dijaga hidup selama thread berjalan
        except Exception as e:  # noqa: BLE001
            if "0x100000001" not in str(e):  # S_FALSE = COM sudah aktif, aman
                raise
        import soundcard as sc
        spk = sc.default_speaker()
        if spk is None:
            raise RuntimeError("Speaker tidak ditemukan")
        dev = sc.get_microphone(id=str(spk.name), include_loopback=True)
        try:
            ctx = dev.recorder(samplerate=SR, channels=[0, 1], blocksize=CHUNK)
            rec = ctx.__enter__()
        except Exception:
            ctx = dev.recorder(samplerate=SR, channels=[0], blocksize=CHUNK)
            rec = ctx.__enter__()
        return (lambda: rec.record(numframes=CHUNK)), (lambda: ctx.__exit__(None, None, None))

    def run(self):
        try:
            read, close = self._open()
            wf = wave.open(self.path, "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            try:
                self.active = True
                while not self.stop_evt.is_set():
                    data = read()
                    if data.ndim > 1:
                        data = data.mean(axis=1)
                    n = len(data)
                    # isi jeda (loopback tidak mengirim data saat sunyi)
                    expected = int((time.monotonic() - self.t0) * SR) - n
                    if expected > self.samples + SR // 5:
                        gap = expected - self.samples
                        wf.writeframes(np.zeros(gap, dtype=np.int16).tobytes())
                        self.samples += gap
                    pcm = (np.clip(data, -1, 1) * 32767).astype(np.int16)
                    wf.writeframes(pcm.tobytes())
                    self.samples += n
                    self.level = float(np.abs(data).max())
            finally:
                wf.close()
                try:
                    close()
                except Exception:
                    pass
        except Exception as e:  # noqa: BLE001
            self.error = str(e) or repr(e)
        finally:
            self.active = False


def load_wav(path):
    with wave.open(path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Meeting Transcriber")
        self.geometry("460x375")
        self.resizable(False, False)
        self.q = queue.Queue()
        self.recorders = []
        self.stop_evt = None
        self.t0 = 0.0
        self.session_dir = None
        self.recording = False
        self.busy = False

        pad = {"padx": 14}
        ttk.Label(self, text="Meeting Transcriber", font=("Segoe UI", 15, "bold")).pack(pady=(12, 0), **pad, anchor="w")
        ttk.Label(self, text="Merekam mic + suara speaker, lalu transkrip offline.",
                  foreground="#666").pack(**pad, anchor="w")

        row = ttk.Frame(self)
        row.pack(fill="x", pady=(10, 0), **pad)
        ttk.Label(row, text="Bahasa:").pack(side="left")
        self.lang = ttk.Combobox(row, values=list(LANGS), state="readonly", width=12)
        self.lang.set("Indonesia")
        self.lang.pack(side="left", padx=6)
        ttk.Label(row, text="Model:").pack(side="left", padx=(8, 0))
        self.model = ttk.Combobox(row, values=list(MODELS), state="readonly", width=15)
        self.model.set("Cepat (small)")
        self.model.pack(side="left", padx=6)
        self.model.bind("<<ComboboxSelected>>", self.on_model_change)
        self.keep_audio = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="Simpan file audio", variable=self.keep_audio).pack(anchor="w", padx=14, pady=(4, 0))

        self.btn = ttk.Button(self, text="●  Mulai rekam", command=self.toggle)
        self.btn.pack(fill="x", pady=(12, 4), ipady=8, **pad)
        self.btn_file = ttk.Button(self, text="Transkrip file audio...", command=self.import_audio)
        self.btn_file.pack(fill="x", pady=(0, 6), **pad)

        self.timer = ttk.Label(self, text="00:00", font=("Segoe UI", 20))
        self.timer.pack()

        meters = ttk.Frame(self)
        meters.pack(fill="x", pady=6, **pad)
        ttk.Label(meters, text="Mic").grid(row=0, column=0, sticky="w")
        ttk.Label(meters, text="Speaker").grid(row=1, column=0, sticky="w")
        self.bar_mic = ttk.Progressbar(meters, maximum=100, length=330)
        self.bar_spk = ttk.Progressbar(meters, maximum=100, length=330)
        self.bar_mic.grid(row=0, column=1, padx=8, pady=2)
        self.bar_spk.grid(row=1, column=1, padx=8, pady=2)

        self.status = ttk.Label(self, text="Siap.", wraplength=430, justify="left")
        self.status.pack(fill="x", pady=(4, 0), **pad)
        self.prog = ttk.Progressbar(self, maximum=100)
        self.link = ttk.Button(self, text="Buka folder hasil", command=self.open_folder)

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.tick)

    # ---------- rekam ----------
    def toggle(self):
        if self.busy:
            return
        if not self.recording:
            self.start()
        else:
            self.stop()

    def start(self):
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        self.session_dir = os.path.join(OUT_DIR, stamp)
        os.makedirs(self.session_dir, exist_ok=True)
        self.stop_evt = threading.Event()
        self.t0 = time.monotonic()
        self.recorders = [
            TrackRecorder("mic", os.path.join(self.session_dir, "mic.wav"), self.t0, self.stop_evt),
            TrackRecorder("spk", os.path.join(self.session_dir, "speaker.wav"), self.t0, self.stop_evt),
        ]
        for r in self.recorders:
            r.start()
        self.recording = True
        self.btn.config(text="■  Stop & buat transkrip")
        self.lang.config(state="disabled")
        self.model.config(state="disabled")
        self.link.pack_forget()
        self.prog.pack_forget()
        self.status.config(text="Merekam... Beri tahu peserta bahwa meeting direkam.")
        self.after(1500, self.check_recorders)

    def check_recorders(self):
        if not self.recording:
            return
        errs = [f"{LABELS[r.kind]}: {r.error}" for r in self.recorders if r.error]
        if errs:
            self.status.config(text="Peringatan - " + "; ".join(errs))

    def on_model_change(self, _evt=None):
        name = MODELS[self.model.get()]
        if model_cached(name):
            return
        if not messagebox.askyesno(
                "Unduh model",
                f"Model '{name}' belum ada di PC ini.\nUkuran unduhan sekitar {MODEL_SIZE[name]} (sekali saja, dari Hugging Face).\n\nUnduh sekarang?"):
            self.model.set("Cepat (small)")
            return
        self.btn.config(state="disabled")
        self.model.config(state="disabled")
        self.status.config(text=f"Mengunduh model {name} ({MODEL_SIZE[name]}), mohon tunggu...")

        def work():
            try:
                from faster_whisper.utils import download_model
                download_model(name)
                self.q.put(("model_ok", f"Model {name} siap dipakai."))
            except Exception as e:  # noqa: BLE001
                self.q.put(("model_fail", f"Gagal mengunduh model: {e}"))

        threading.Thread(target=work, daemon=True).start()

    def stop(self):
        self.model_name = MODELS[self.model.get()]
        self.recording = False
        self.stop_evt.set()
        self.btn.config(state="disabled", text="Memproses...")
        self.status.config(text="Menyelesaikan rekaman...")
        threading.Thread(target=self.finish, daemon=True).start()

    # ---------- transkrip ----------
    def finish(self):
        try:
            for r in self.recorders:
                r.join(timeout=3)
            tracks = []
            for r in self.recorders:
                if os.path.exists(r.path) and r.samples > SR:
                    audio = load_wav(r.path)
                    if np.abs(audio).max() > 0.01:
                        tracks.append((r.kind, audio))
            if not tracks:
                self.q.put(("done", None, "Tidak ada suara terekam (cek mic/speaker dan level meter)."))
                return
            self.q.put(("status", "Memuat model Whisper (pertama kali bisa lebih lama)..."))
            from faster_whisper import WhisperModel
            model = WhisperModel(getattr(self, "model_name", MODEL_NAME), device="cpu", compute_type="int8",
                                 cpu_threads=os.cpu_count() or 4)
            lang = LANGS[self.lang.get()]
            total = sum(len(a) for _, a in tracks) / SR
            done_before = 0.0
            segs = []
            for kind, audio in tracks:
                self.q.put(("status", f"Transkrip: {LABELS[kind]}..."))
                it, _info = model.transcribe(audio, language=lang, vad_filter=True,
                                             beam_size=1, condition_on_previous_text=False)
                for s in it:
                    text = s.text.strip()
                    # keyakinan sangat rendah = biasanya halusinasi Whisper pada derau/hening
                    if text and s.avg_logprob > MIN_LOGPROB:
                        segs.append((s.start, s.end, kind, text))
                    self.q.put(("progress", (done_before + s.end) / total * 100))
                done_before += len(audio) / SR
            segs = remove_echo(segs)
            segs.sort(key=lambda x: x[0])
            path = self.write_transcript(segs)
            if not self.keep_audio.get():
                for r in self.recorders:
                    try:
                        os.remove(r.path)
                    except OSError:
                        pass
            self.q.put(("done", path, f"Selesai. Transkrip: {path}"))
        except Exception as e:  # noqa: BLE001
            self.q.put(("done", None, f"Gagal: {e}. File audio tetap tersimpan di {self.session_dir}"))

    def import_audio(self):
        if self.recording or self.busy:
            return
        path = filedialog.askopenfilename(
            title="Pilih file audio / video",
            filetypes=[("Audio & video", "*.mp3 *.m4a *.wav *.aac *.ogg *.opus *.flac *.amr *.3gp *.mp4 *.mkv *.webm *.wma"),
                       ("Semua file", "*.*")])
        if not path:
            return
        name = MODELS[self.model.get()]
        lang = LANGS[self.lang.get()]
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        base = re.sub(r"[^\w\-]+", "_", os.path.splitext(os.path.basename(path))[0])[:40]
        self.session_dir = os.path.join(OUT_DIR, f"{stamp}_{base}")
        self.busy = True
        self.btn.config(state="disabled")
        self.btn_file.config(state="disabled")
        self.lang.config(state="disabled")
        self.model.config(state="disabled")
        self.link.pack_forget()
        self.status.config(text="Membaca file audio...")
        self.prog["value"] = 0
        self.prog.pack(fill="x", padx=14, pady=4)
        threading.Thread(target=self.run_import, args=(path, name, lang), daemon=True).start()

    def run_import(self, path, name, lang):
        try:
            from faster_whisper import WhisperModel
            from faster_whisper.audio import decode_audio
            audio = decode_audio(path, sampling_rate=SR)
            if len(audio) < SR:
                raise RuntimeError("Audio terlalu pendek atau tidak bisa dibaca")
            total = len(audio) / SR
            os.makedirs(self.session_dir, exist_ok=True)
            self.q.put(("status", f"Memuat model Whisper ({name})... Durasi audio {fmt(total)}."))
            model = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
            self.q.put(("status", "Transkrip berjalan..."))
            it, _info = model.transcribe(audio, language=lang, vad_filter=True,
                                         beam_size=1, condition_on_previous_text=False)
            segs = []
            for s in it:
                text = s.text.strip()
                if text and s.avg_logprob > MIN_LOGPROB:
                    segs.append((s.start, s.end, "file", text))
                self.q.put(("progress", min(100, s.end / total * 100)))
            if not segs:
                self.q.put(("done", None, "Tidak ada ucapan yang terdeteksi di file ini."))
                return
            out = self.write_transcript(segs, source=os.path.basename(path))
            self.q.put(("done", out, f"Selesai. Transkrip: {out}"))
        except Exception as e:  # noqa: BLE001
            self.q.put(("done", None, f"Gagal membaca/transkrip file: {e}"))

    def write_transcript(self, segs, source=None):
        path = os.path.join(self.session_dir, "transkrip.md")
        title = os.path.basename(self.session_dir)
        lines = [f"# Transkrip {'file ' + source if source else 'meeting ' + title}", "",
                 "_Dibuat otomatis oleh Whisper; mungkin ada salah dengar._", ""]
        if source:
            lines.insert(2, "_Satu sumber audio: pembicara tidak dipisahkan._")
        last = None
        for start, _end, kind, text in segs:
            if kind == "file":  # file tunggal: satu baris per segmen, tanpa label pembicara
                lines.append("")
                lines.append(f"**[{fmt(start)}]** {text}")
                last = kind
                continue
            if kind != last:
                lines.append("")
                lines.append(f"**[{fmt(start)}] {LABELS[kind]}:** {text}")
            else:
                lines[-1] += " " + text
            last = kind
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines).strip() + "\n")
        return path

    # ---------- UI ----------
    def tick(self):
        if self.recording:
            self.timer.config(text=fmt(time.monotonic() - self.t0))
            for r, bar in zip(self.recorders, (self.bar_mic, self.bar_spk)):
                bar["value"] = min(100, r.level * 300)
        else:
            self.bar_mic["value"] = self.bar_spk["value"] = 0
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "status":
                    self.status.config(text=msg[1])
                    self.prog.pack(fill="x", padx=14, pady=4)
                elif msg[0] in ("model_ok", "model_fail"):
                    self.status.config(text=msg[1])
                    self.btn.config(state="normal")
                    self.model.config(state="readonly")
                    if msg[0] == "model_fail":
                        self.model.set("Cepat (small)")
                elif msg[0] == "progress":
                    self.prog["value"] = msg[1]
                elif msg[0] == "done":
                    self.last_path = msg[1]
                    self.status.config(text=msg[2])
                    self.prog.pack_forget()
                    self.busy = False
                    self.btn.config(state="normal", text="●  Mulai rekam")
                    self.btn_file.config(state="normal")
                    self.lang.config(state="readonly")
                    self.model.config(state="readonly")
                    self.link.pack(pady=4)
        except queue.Empty:
            pass
        self.after(100, self.tick)

    def open_folder(self):
        if self.session_dir and os.path.isdir(self.session_dir):
            os.startfile(self.session_dir)

    def on_close(self):
        if self.recording or self.busy:
            if not messagebox.askyesno("Keluar", "Rekaman masih berjalan. Keluar dan hentikan?"):
                return
            if self.stop_evt:
                self.stop_evt.set()
        self.destroy()


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    App().mainloop()
