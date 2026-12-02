import sys, os, threading, heapq, wave, struct, time
from collections import Counter
from pathlib import Path

# ── GUI ──────────────────────────────────────────────────────
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ── Science ───────────────────────────────────────────────────
import numpy as np
from scipy.fft import fft, fftfreq
from scipy.io import wavfile
from scipy.fft import dct as scipy_dct, idct as scipy_idct
import cv2
from skimage import filters, feature, exposure
from PIL import Image, ImageTk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False

# ══════════════════════════════════════════════════════════════
#  THEME
# ══════════════════════════════════════════════════════════════
BG0   = "#0d1117"
BG1   = "#161b22"
BG2   = "#1f2937"
BG3   = "#273244"
ACC1  = "#38bdf8"
ACC2  = "#a78bfa"
ACC3  = "#fbbf24"
ACC4  = "#34d399"
RED   = "#f87171"
TXT   = "#e2e8f0"
MUTED = "#64748b"

TYPE_COLOR = {"TEXT": ACC1, "IMAGE": ACC3, "AUDIO": ACC2, "VIDEO": ACC4}
TYPE_ICON  = {"TEXT": "TXT", "IMAGE": "IMG", "AUDIO": "AUD", "VIDEO": "VID"}

plt_params = {
    "figure.facecolor": BG1, "axes.facecolor": BG0,
    "axes.edgecolor": MUTED, "axes.labelcolor": TXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TXT, "grid.color": BG3,
    "grid.linestyle": "--", "grid.alpha": 0.5,
    "font.family": "monospace",
}
import matplotlib
for k, v in plt_params.items():
    matplotlib.rcParams[k] = v

# ══════════════════════════════════════════════════════════════
#  ALGORITHM IMPLEMENTATIONS
# ══════════════════════════════════════════════════════════════

class HuffNode:
    def __init__(self, ch, freq): self.ch=ch; self.freq=freq; self.l=self.r=None
    def __lt__(self, o): return self.freq < o.freq

def huffman_codes(text):
    freq = Counter(text)
    heap = [HuffNode(c,f) for c,f in freq.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        a,b = heapq.heappop(heap), heapq.heappop(heap)
        n = HuffNode(None, a.freq+b.freq); n.l=a; n.r=b
        heapq.heappush(heap, n)
    codes = {}
    def walk(node, pfx=""):
        if node.ch is not None: codes[node.ch] = pfx or "0"; return
        walk(node.l, pfx+"0"); walk(node.r, pfx+"1")
    walk(heap[0])
    return codes, freq

def run_huffman(text):
    codes, freq = huffman_codes(text)
    encoded = "".join(codes[c] for c in text)
    orig  = len(text)*8
    comp  = len(encoded)
    ratio = (1 - comp/orig)*100
    return codes, freq, encoded, orig, comp, ratio

def run_rle(text):
    if not text: return [], ""
    result, i = [], 0
    while i < len(text):
        count, ch = 1, text[i]
        while i+count < len(text) and text[i+count]==ch: count+=1
        result.append((count, ch)); i += count
    encoded = "".join(f"{c}{ch}" for c,ch in result)
    return result, encoded

def dct2(block):
    return scipy_dct(scipy_dct(block.T, norm='ortho').T, norm='ortho')
def idct2(block):
    return scipy_idct(scipy_idct(block.T, norm='ortho').T, norm='ortho')

def run_dct(img_gray, quality=20):
    h,w = img_gray.shape
    bh,bw = (h//8)*8, (w//8)*8
    img = img_gray[:bh,:bw].astype(float)
    recon = np.zeros_like(img)
    kept = 0
    for i in range(0,bh,8):
        for j in range(0,bw,8):
            B = img[i:i+8,j:j+8]
            D = dct2(B)
            thr = np.percentile(np.abs(D), 100-quality)
            Dq  = np.where(np.abs(D)>=thr, D, 0)
            kept += np.count_nonzero(Dq)
            recon[i:i+8,j:j+8] = idct2(Dq)
    recon = np.clip(recon,0,255).astype(np.uint8)
    mse   = np.mean((img - recon)**2) + 1e-8
    psnr  = 10*np.log10(255**2/mse)
    cr    = (bh*bw) / max(kept,1)
    return recon, psnr, cr

def run_histeq(img_gray):
    eq = exposure.equalize_hist(img_gray)
    return (eq*255).astype(np.uint8)

def run_edges(img_gray):
    g = img_gray.astype(float)
    if g.max() > 1: g /= 255.0
    return (filters.sobel(g), filters.sobel_h(g),
            filters.sobel_v(g), feature.canny(g, sigma=2.0))

def run_fft(audio_data, sr):
    if audio_data.ndim > 1: audio_data = audio_data[:,0]
    N = len(audio_data)
    w = np.hanning(N)
    S = fft(audio_data.astype(float)*w)
    f = fftfreq(N, 1/sr)
    half = N//2
    return f[:half], np.abs(S[:half])*2/N, np.angle(S[:half])

def run_adpcm(audio_data, sr):
    if audio_data.ndim > 1: audio_data = audio_data[:,0]
    sig = audio_data[:min(len(audio_data), sr)].astype(float)
    mx  = np.max(np.abs(sig)) + 1e-8; sig = sig / mx
    predicted, step = 0.0, 0.05
    encoded, recon, errors = [], [], []
    for s in sig:
        diff   = s - predicted
        nibble = int(np.clip(diff/step, -8, 7))
        encoded.append(nibble)
        predicted = np.clip(predicted + nibble*step, -1, 1)
        recon.append(predicted)
        errors.append(abs(s - predicted))
        step = max(step + (abs(nibble)-4)*0.002, 0.005)
    t = np.arange(len(sig)) / sr
    return t, sig, np.array(recon), np.array(errors), len(sig)*16, len(encoded)*4

def run_harris_flow(frames):
    if len(frames) < 2: return None,None,None,None,None
    g0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(frames[-1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    harris = cv2.dilate(cv2.cornerHarris(g0, 4, 3, 0.04), None)
    corners = cv2.goodFeaturesToTrack(g0, 60, 0.01, 7)
    flow_img = frames[0].copy()
    if corners is not None:
        c1, status, _ = cv2.calcOpticalFlowPyrLK(
            g0.astype(np.uint8), g1.astype(np.uint8), corners, None)
        for c0pt, c1pt, st in zip(corners, c1, status):
            if st[0]:
                x0,y0 = c0pt.ravel().astype(int)
                x1,y1 = c1pt.ravel().astype(int)
                cv2.arrowedLine(flow_img,(x0,y0),(x1,y1),(0,255,0),2,tipLength=0.4)
                cv2.circle(flow_img,(x0,y0),4,(0,200,255),-1)
    dense = cv2.calcOpticalFlowFarneback(
        g0.astype(np.uint8), g1.astype(np.uint8),
        None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag, _ = cv2.cartToPolar(dense[...,0], dense[...,1])
    return harris, flow_img, mag, g0, g1

# Audio effects
def apply_echo(audio_data, sr, delay_ms, gain):
    M = int(delay_ms * sr / 1000)
    out = np.copy(audio_data)
    out[M:] += gain * audio_data[:-M]
    return np.clip(out, -1, 1)

def apply_flanger(audio_data, sr, base_delay_ms, depth_ms, lfo_rate):
    N = len(audio_data)
    base_samples = int(base_delay_ms * sr / 1000)
    depth_samples = int(depth_ms * sr / 1000)
    out = np.zeros(N)
    for n in range(N):
        var = base_samples + int(depth_samples * np.sin(2 * np.pi * lfo_rate * n / sr))
        idx = n - var
        if idx >= 0:
            out[n] = audio_data[n] + 0.7 * audio_data[idx]
        else:
            out[n] = audio_data[n]
    return np.clip(out, -1, 1)

def apply_tremolo(audio_data, sr, rate, depth):
    n = np.arange(len(audio_data))
    mod = 1 + depth * np.sin(2 * np.pi * rate * n / sr)
    return mod * audio_data

# ══════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════════════════
class MultimediaApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Akram's MediaLab")
        self.geometry("1380x840")
        self.minsize(1100, 680)
        self.configure(bg=BG0)
        try:
            self.state("zoomed")
        except Exception:
            pass

        self.current_image  = None
        self.current_audio  = None
        self.processed_audio = None   # for playback after processing
        self.video_frames   = []
        self.current_text   = tk.StringVar(value="MULTIMEDIA TECHNOLOGY APPLICATION COURSE PROJECT")
        self.dct_quality    = tk.IntVar(value=20)

        # Audio effect parameters
        self.echo_delay = tk.DoubleVar(value=300)
        self.echo_gain  = tk.DoubleVar(value=0.5)
        self.fl_base    = tk.IntVar(value=10)
        self.fl_depth   = tk.IntVar(value=5)
        self.fl_rate    = tk.DoubleVar(value=0.5)
        self.trem_rate  = tk.DoubleVar(value=5.0)
        self.trem_depth = tk.DoubleVar(value=0.5)

        # Playback control flags
        self.audio_playing = False
        self.video_playing = False
        self._canvas_ref = None

        self._style()
        self._build_ui()
        self._select_algo("Huffman Coding", "TEXT")

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TNotebook",     background=BG0, borderwidth=0, tabmargins=0)
        s.configure("TNotebook.Tab", background=BG2, foreground=MUTED,
                                     padding=[18,9], font=("Courier",9,"bold"))
        s.map("TNotebook.Tab",
              background=[("selected", BG1)],
              foreground=[("selected", TXT)])
        s.configure("TFrame",      background=BG0)
        s.configure("Horizontal.TScale", background=BG2, troughcolor=BG3, sliderlength=18)
        s.configure("Vertical.TScrollbar", background=BG2, troughcolor=BG0, arrowcolor=MUTED)

    def _build_ui(self):
        # ── TOP BAR ──────────────────────────────
        top = tk.Frame(self, bg=BG1, height=54)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="  🎛️MultiMedia Lab",
                 font=("Courier",13,"bold"), fg=ACC1, bg=BG1).pack(side="left",pady=14,padx=8)
        tk.Label(top, text="All your media, one toolkit.",
                 font=("Courier",9), fg=MUTED, bg=BG1).pack(side="left",pady=14)

        # ── BODY ─────────────────────────────────
        body = tk.Frame(self, bg=BG0)
        body.pack(fill="both", expand=True)

        # Sidebar
        self.sidebar = tk.Frame(body, bg=BG1, width=210)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        # Right pane
        right = tk.Frame(body, bg=BG0)
        right.pack(side="left", fill="both", expand=True)

        # Input strip
        self.input_strip = tk.Frame(right, bg=BG1, height=110)
        self.input_strip.pack(fill="x", padx=14, pady=(12,0))
        self.input_strip.pack_propagate(False)

        self.input_title = tk.Label(self.input_strip, text="",
                                    font=("Courier",11,"bold"), fg=ACC1, bg=BG1)
        self.input_title.pack(anchor="w", padx=16, pady=(10,4))
        self.input_ctrl = tk.Frame(self.input_strip, bg=BG1)
        self.input_ctrl.pack(fill="x", padx=16)

        # Notebook (only results tab)
        nb_wrap = tk.Frame(right, bg=BG0)
        nb_wrap.pack(fill="both", expand=True, padx=14, pady=8)
        self.nb = ttk.Notebook(nb_wrap)
        self.nb.pack(fill="both", expand=True)

        # Results tab only
        self.res_frame = tk.Frame(self.nb, bg=BG0)
        self.nb.add(self.res_frame, text="   📊  RESULTS & VISUALISATION   ")
        self.res_inner = tk.Frame(self.res_frame, bg=BG0)
        self.res_inner.pack(fill="both", expand=True)

        # Status bar
        self.status = tk.Label(right, text="Ready — select an algorithm, load a file, and click RUN",
                               font=("Courier",8), fg=MUTED, bg=BG1,
                               anchor="w", padx=14, pady=5)
        self.status.pack(fill="x", padx=14, pady=(0,6))

        self._build_sidebar()

    def _build_sidebar(self):
        
        self._algo_btns = {}
        groups = [
            ("TEXT",  ACC1,  ["Huffman Coding", "Run-Length Encoding"]),
            ("IMAGE", ACC3,  ["DCT Compression", "Histogram Equalization", "Edge Detection"]),
            ("AUDIO", ACC2,  ["FFT Spectrum Analysis", "ADPCM Compression",
                              "Echo", "Flanger", "Tremolo"]),
            ("VIDEO", ACC4,  ["Harris + Optical Flow"]),
        ]
        for dtype, color, algos in groups:
            hf = tk.Frame(self.sidebar, bg=BG1); hf.pack(fill="x", padx=10, pady=(10,2))
            tk.Label(hf, text=f"[{TYPE_ICON[dtype]}] {dtype}",
                     font=("Courier",8,"bold"), fg=color, bg=BG1).pack(side="left")
            for name in algos:
                btn = tk.Button(
                    self.sidebar, text=f"  {name}",
                    font=("Courier",9), fg=TXT, bg=BG1,
                    activebackground=BG3, activeforeground=color,
                    relief="flat", anchor="w", padx=10, pady=7,
                    cursor="hand2",
                    command=lambda n=name, d=dtype: self._select_algo(n,d))
                btn.pack(fill="x", padx=4, pady=1)
                self._algo_btns[name] = (btn, color)

    def _select_algo(self, name, dtype):
        self.current_algo  = name
        self.current_dtype = dtype
        color = TYPE_COLOR[dtype]

        for n,(btn,c) in self._algo_btns.items():
            btn.configure(bg=BG3 if n==name else BG1,
                          fg=c  if n==name else TXT,
                          font=("Courier",9,"bold") if n==name else ("Courier",9))

        self.input_title.configure(text=f"[{TYPE_ICON[dtype]}]  {name}", fg=color)
        for w in self.input_ctrl.winfo_children(): w.destroy()
        self._build_inputs(dtype, color)

        # Clear results
        for w in self.res_inner.winfo_children(): w.destroy()
        tk.Label(self.res_inner, text=f"▶  Click RUN to execute  {name}",
                 font=("Courier",12), fg=MUTED, bg=BG0).pack(expand=True)

        self.status.configure(text=f"Selected: {name}  ({dtype})")

    def _btn(self, parent, text, color, cmd, bold=False, small=False):
        font = ("Courier", 8 if small else 9, "bold" if bold else "normal")
        return tk.Button(parent, text=text, font=font,
                         bg=color, fg=BG0 if bold else TXT,
                         activebackground=BG3, relief="flat",
                         padx=8 if small else 12, pady=3 if small else 5,
                         cursor="hand2", command=cmd)

    def _build_inputs(self, dtype, color):
        f = self.input_ctrl
        if dtype == "TEXT":
            tk.Label(f, text="Text:", fg=MUTED, bg=BG1,
                     font=("Courier",9)).grid(row=0, column=0, sticky="w", padx=4)
            tk.Entry(f, textvariable=self.current_text,
                     width=55, bg=BG0, fg=TXT, font=("Courier",10),
                     relief="flat", insertbackground=TXT
                     ).grid(row=0, column=1, padx=6, pady=2)
            self._btn(f, "📂 Load .txt", BG2, self._load_text
                      ).grid(row=0, column=2, padx=4)
            self._btn(f, "▶  RUN", color, self._run, bold=True
                      ).grid(row=0, column=3, padx=10)

        elif dtype == "IMAGE":
            self._img_lbl = tk.Label(f, text="No image loaded",
                                     fg=MUTED, bg=BG1, font=("Courier",9))
            self._img_lbl.grid(row=0, column=0, sticky="w", padx=4)
            self._btn(f, "📂 Load Image", BG2, self._load_image
                      ).grid(row=0, column=1, padx=4)
            if self.current_algo == "DCT Compression":
                tk.Label(f, text="Quality %:", fg=MUTED, bg=BG1,
                         font=("Courier",9)).grid(row=0, column=2, padx=6)
                ttk.Scale(f, from_=1, to=60, variable=self.dct_quality,
                          orient="horizontal", length=110
                          ).grid(row=0, column=3, padx=2)
                tk.Label(f, textvariable=self.dct_quality, fg=color, bg=BG1,
                         font=("Courier",9), width=3).grid(row=0, column=4)
            self._btn(f, "▶  RUN", color, self._run, bold=True
                      ).grid(row=0, column=5, padx=10)

        elif dtype == "AUDIO":
            self._aud_lbl = tk.Label(f, text="No audio loaded",
                                     fg=MUTED, bg=BG1, font=("Courier",9))
            self._aud_lbl.grid(row=0, column=0, sticky="w", padx=4)
            self._btn(f, "📂 Load WAV", BG2, self._load_audio
                      ).grid(row=0, column=1, padx=4)
            self._btn(f, "🎲 Demo Signal", BG2, self._demo_audio
                      ).grid(row=0, column=2, padx=4)
            # Playback buttons
            self._btn(f, "▶ Play", ACC4, self._play_audio, small=True
                      ).grid(row=0, column=3, padx=4, sticky="w")
            self._btn(f, "⏹ Stop", RED, self._stop_audio, small=True
                      ).grid(row=0, column=4, padx=4, sticky="e")

            # Effect-specific controls on row 1
            if self.current_algo == "Echo":
                tk.Label(f, text="Delay (ms):", fg=MUTED, bg=BG1).grid(row=1, column=0, padx=4, pady=3)
                tk.Spinbox(f, textvariable=self.echo_delay, from_=10, to=2000, width=8,
                           bg=BG0, fg=TXT, relief="flat").grid(row=1, column=1, padx=4)
                tk.Label(f, text="Gain:", fg=MUTED, bg=BG1).grid(row=1, column=2)
                tk.Spinbox(f, textvariable=self.echo_gain, from_=0.0, to=1.0,
                           increment=0.1, width=6).grid(row=1, column=3)
            elif self.current_algo == "Flanger":
                tk.Label(f, text="Base (ms):", fg=MUTED, bg=BG1).grid(row=1, column=0, pady=3)
                tk.Spinbox(f, textvariable=self.fl_base, from_=1, to=50, width=6).grid(row=1, column=1)
                tk.Label(f, text="Depth (ms):", fg=MUTED, bg=BG1).grid(row=1, column=2)
                tk.Spinbox(f, textvariable=self.fl_depth, from_=1, to=20, width=6).grid(row=1, column=3)
                tk.Label(f, text="LFO (Hz):", fg=MUTED, bg=BG1).grid(row=1, column=4)
                tk.Spinbox(f, textvariable=self.fl_rate, from_=0.1, to=5.0,
                           increment=0.1, width=6).grid(row=1, column=5)
            elif self.current_algo == "Tremolo":
                tk.Label(f, text="Rate (Hz):", fg=MUTED, bg=BG1).grid(row=1, column=0, pady=3)
                tk.Spinbox(f, textvariable=self.trem_rate, from_=1.0, to=20.0,
                           increment=0.5, width=7).grid(row=1, column=1)
                tk.Label(f, text="Depth:", fg=MUTED, bg=BG1).grid(row=1, column=2)
                tk.Spinbox(f, textvariable=self.trem_depth, from_=0.0, to=1.0,
                           increment=0.1, width=6).grid(row=1, column=3)
            self._btn(f, "▶  RUN", color, self._run, bold=True).grid(row=0, column=5, padx=10)

        elif dtype == "VIDEO":
            self._vid_lbl = tk.Label(f, text="No video loaded",
                                     fg=MUTED, bg=BG1, font=("Courier",9))
            self._vid_lbl.grid(row=0, column=0, sticky="w", padx=4)
            self._btn(f, "📂 Load Video", BG2, self._load_video
                      ).grid(row=0, column=1, padx=4)
            self._btn(f, "🎲 Demo Video", BG2, self._demo_video
                      ).grid(row=0, column=2, padx=4)
            # Playback buttons for video
            self._btn(f, "▶ Play", ACC4, self._play_video, small=True
                      ).grid(row=0, column=3, padx=4, sticky="w")
            self._btn(f, "⏹ Stop", RED, self._stop_video, small=True
                      ).grid(row=0, column=4, padx=4, sticky="e")
            self._btn(f, "▶  RUN", color, self._run, bold=True
                      ).grid(row=0, column=5, padx=10)

    # ─────────────────────────────────────────────
    #  FILE LOADERS
    # ─────────────────────────────────────────────
    def _load_text(self):
        p = filedialog.askopenfilename(filetypes=[("Text","*.txt"),("All","*.*")])
        if p:
            with open(p,"r",encoding="utf-8",errors="ignore") as f:
                self.current_text.set(f.read()[:3000])
            self.status.configure(text=f"Loaded: {Path(p).name}")

    def _load_image(self):
        p = filedialog.askopenfilename(
            filetypes=[("Images","*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),("All","*.*")])
        if p:
            img = cv2.imread(p)
            if img is None: messagebox.showerror("Error","Cannot read image."); return
            self.current_image = img
            self._img_lbl.configure(text=f"{Path(p).name}  [{img.shape[1]}×{img.shape[0]}]")
            self.status.configure(text=f"Loaded image: {Path(p).name}")

    def _load_audio(self):
        p = filedialog.askopenfilename(filetypes=[("WAV","*.wav"),("All","*.*")])
        if p:
            try:
                sr, data = wavfile.read(p)
                data = data.astype(np.float32)
                mx = np.iinfo(np.int16).max if data.max() > 1 else 1
                data /= mx
                self.current_audio = (data, sr)
                self.processed_audio = None
                self._aud_lbl.configure(text=f"{Path(p).name}  [{sr} Hz, {len(data)/sr:.1f}s]")
                self.status.configure(text=f"Loaded audio: {Path(p).name}")
            except Exception as e:
                messagebox.showerror("Error", str(e))

    def _demo_audio(self):
        sr = 8000; t = np.linspace(0, 2, sr*2, endpoint=False)
        data = (0.6*np.sin(2*np.pi*440*t) +
                0.3*np.sin(2*np.pi*880*t) +
                0.1*np.sin(2*np.pi*1320*t)).astype(np.float32)
        self.current_audio = (data, sr)
        self.processed_audio = None
        self._aud_lbl.configure(text="Demo: A4(440Hz) + A5(880Hz) + E6(1320Hz)")
        self.status.configure(text="Demo audio loaded")

    def _load_video(self):
        p = filedialog.askopenfilename(
            filetypes=[("Video","*.mp4 *.avi *.mov *.mkv"),("All","*.*")])
        if p:
            cap = cv2.VideoCapture(p)
            frames = []
            while len(frames) < 60:
                ret, fr = cap.read()
                if not ret: break
                frames.append(fr)
            cap.release()
            if not frames: messagebox.showerror("Error","Cannot read video."); return
            self.video_frames = frames
            self._vid_lbl.configure(text=f"{Path(p).name}  [{len(frames)} frames]")
            self.status.configure(text=f"Loaded video: {Path(p).name}")

    def _demo_video(self):
        frames = []
        for i in range(25):
            f = np.zeros((240,320,3), dtype=np.uint8); f[:] = (15,20,35)
            x = 20 + i*10
            cv2.rectangle(f,(x,80),(x+60,150),(0,180,255),-1)
            cv2.circle(f,(270,190),25,(255,100,0),-1)
            cv2.putText(f,f"Frame {i:02d}",(8,18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(80,80,80),1)
            f = cv2.add(f, np.random.randint(0,12,f.shape,dtype=np.uint8))
            frames.append(f)
        self.video_frames = frames
        self._vid_lbl.configure(text="Demo: 25 frames, moving rectangle")
        self.status.configure(text="Demo video loaded")

    # ─────────────────────────────────────────────
    #  PLAYBACK
    # ─────────────────────────────────────────────

    def _play_audio(self):
        if self.audio_playing:
            messagebox.showinfo("Playback", "Already playing.")
            return
        audio = self.processed_audio if self.processed_audio is not None else self.current_audio
        if audio is None:
            messagebox.showwarning("No Audio", "Load audio first.")
            return
        data, sr = audio
        # Ensure float32 and convert to int16 for pyaudio
        data = (data * 32767).astype(np.int16)
        self.audio_playing = True
        self.status.configure(text="🔊 Playing audio...")
        threading.Thread(target=self._audio_playback, args=(data, sr), daemon=True).start()

    def _audio_playback(self, data, sr):
        if PYAUDIO_AVAILABLE:
            p = pyaudio.PyAudio()
            stream = p.open(format=pyaudio.paInt16, channels=1 if data.ndim==1 else data.shape[1],
                            rate=sr, output=True)
            # Play in chunks
            chunk = 1024
            pos = 0
            while pos < len(data) and self.audio_playing:
                end = pos + chunk
                if end > len(data): end = len(data)
                stream.write(data[pos:end].tobytes())
                pos = end
            stream.stop_stream()
            stream.close()
            p.terminate()
        else:
            # Fallback using winsound on Windows
            try:
                import winsound
                # Write temporary WAV file
                temp_wav = "temp_playback.wav"
                wavfile.write(temp_wav, sr, data)
                # Play and wait (blocking, so run in thread)
                winsound.PlaySound(temp_wav, winsound.SND_FILENAME)
            except:
                self.after(0, lambda: messagebox.showwarning("Playback",
                    "pyaudio not installed. Please install pyaudio for audio playback."))
        self.audio_playing = False
        self.after(0, lambda: self.status.configure(text="Audio playback finished."))

    def _stop_audio(self):
        self.audio_playing = False
        self.status.configure(text="Audio stopped.")

    def _play_video(self):
        if self.video_playing:
            messagebox.showinfo("Playback", "Video already playing.")
            return
        if not self.video_frames:
            messagebox.showwarning("No Video", "Load video first.")
            return
        self.video_playing = True
        self.status.configure(text="🎬 Playing video...")
        # Create a Toplevel window for video display
        self.video_window = tk.Toplevel(self)
        self.video_window.title("Video Playback")
        self.video_window.configure(bg=BG0)
        self.video_window.protocol("WM_DELETE_WINDOW", self._stop_video)
        # Label to hold current frame
        self.video_label = tk.Label(self.video_window, bg=BG0)
        self.video_label.pack()
        self._video_frame_idx = 0
        self._show_next_frame()

    def _show_next_frame(self):
        if not self.video_playing or not self.video_frames:
            self._stop_video()
            return
        frame = self.video_frames[self._video_frame_idx]
        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)
        self._video_frame_idx = (self._video_frame_idx + 1) % len(self.video_frames)
        # Schedule next frame (approx 30 fps)
        self.video_after_id = self.after(33, self._show_next_frame)

    def _stop_video(self):
        self.video_playing = False
        if hasattr(self, 'video_after_id'):
            self.after_cancel(self.video_after_id)
        if hasattr(self, 'video_window') and self.video_window.winfo_exists():
            self.video_window.destroy()
        self.status.configure(text="Video stopped.")

    # ─────────────────────────────────────────────
    #  RUN
    # ─────────────────────────────────────────────
    def _run(self):
        self.status.configure(text="⏳  Processing…"); self.update()
        threading.Thread(target=self._run_thread, daemon=True).start()

    def _run_thread(self):
        try:
            {
                "Huffman Coding":         self._show_huffman,
                "Run-Length Encoding":    self._show_rle,
                "DCT Compression":        self._show_dct,
                "Histogram Equalization": self._show_histeq,
                "Edge Detection":         self._show_edges,
                "FFT Spectrum Analysis":  self._show_fft,
                "ADPCM Compression":      self._show_adpcm,
                "Echo":                   self._show_echo,
                "Flanger":                self._show_flanger,
                "Tremolo":                self._show_tremolo,
                "Harris + Optical Flow":  self._show_harris,
            }[self.current_algo]()
        except Exception as e:
            import traceback; traceback.print_exc()
            self.after(0, lambda: self.status.configure(text=f"Error: {e}"))

    def _show_fig(self, fig, stats=""):
        def _do():
            for w in self.res_inner.winfo_children(): w.destroy()
            if stats:
                tk.Label(self.res_inner, text=stats, font=("Courier",9),
                         fg=ACC3, bg=BG2, anchor="w", padx=14, pady=5
                         ).pack(fill="x")
            c = FigureCanvasTkAgg(fig, master=self.res_inner)
            c.draw()
            w = c.get_tk_widget(); w.configure(bg=BG0)
            w.pack(fill="both", expand=True)
            self._canvas_ref = c
            self.nb.select(0)
            self.status.configure(text=f"✓  {self.current_algo}  —  complete")
        self.after(0, _do)

    # ─────────────────────────────────────────────
    #  RESULT PLOTS (existing + audio effects)
    # ─────────────────────────────────────────────
    def _show_huffman(self):
        text = self.current_text.get()
        if not text: return
        codes, freq, encoded, orig, comp, ratio = run_huffman(text)
        chars = sorted(codes, key=lambda c: freq[c], reverse=True)[:16]
        clens = [len(codes[c]) for c in chars]; fvals = [freq[c] for c in chars]

        fig = Figure(figsize=(13,5), facecolor=BG1)
        gs  = gridspec.GridSpec(1,3, figure=fig, wspace=0.4)

        ax = fig.add_subplot(gs[0]); ax.set_facecolor(BG0)
        bars = ax.bar([repr(c) for c in chars], fvals, color=ACC1, alpha=0.85, edgecolor=BG0)
        ax.set_title("Character Frequencies", color=ACC1, fontsize=9)
        ax.set_xlabel("Char"); ax.set_ylabel("Count")
        for b,v in zip(bars,fvals):
            ax.text(b.get_x()+b.get_width()/2, v+.05, str(v),
                    ha="center", fontsize=7, color=TXT)

        ax = fig.add_subplot(gs[1]); ax.set_facecolor(BG0)
        x=np.arange(len(chars)); w=0.35
        ax.bar(x-w/2,[8]*len(chars),w,label="Fixed 8-bit",color=RED,  alpha=0.75)
        ax.bar(x+w/2,clens,         w,label="Huffman",    color=ACC4, alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels([repr(c) for c in chars],fontsize=7)
        ax.set_title("Bits per Symbol", color=ACC1, fontsize=9); ax.legend(fontsize=8)

        ax = fig.add_subplot(gs[2]); ax.set_facecolor(BG0); ax.axis("off")
        rows=[("Length",f"{len(text)} chars"),("Symbols",f"{len(codes)}"),
              ("Orig bits",f"{orig}"),("Huff bits",f"{comp}"),
              ("Savings",f"{ratio:.1f}%")]
        rows += [(f"'{c}'", codes[c]) for c in chars[:8]]
        y=0.96
        for k,v in rows:
            ax.text(0.02,y,k+":", color=MUTED, fontsize=8.5, transform=ax.transAxes)
            ax.text(0.48,y,v,     color=ACC1,  fontsize=8.5, transform=ax.transAxes, fontweight="bold")
            y-=0.07
        ax.set_title("Summary", color=ACC1, fontsize=9)
        fig.suptitle("Huffman Coding", color=TXT, fontsize=11, fontweight="bold")
        self._show_fig(fig, f"  Original: {orig} bits  →  Compressed: {comp} bits  |  Savings: {ratio:.1f}%")

    def _show_rle(self):
        text = self.current_text.get()
        runs, encoded = run_rle(text)
        orig = len(text); comp = len(encoded)
        ratio = (1 - comp/max(orig,1))*100
        vis = runs[:22]

        fig = Figure(figsize=(13,5), facecolor=BG1)
        gs  = gridspec.GridSpec(1,2, figure=fig, wspace=0.35)

        ax = fig.add_subplot(gs[0]); ax.set_facecolor(BG0); ax.axis("off")
        palette=[ACC1,ACC2,ACC3,ACC4,RED,"#ec4899","#f97316"]
        uniq = list(dict.fromkeys(ch for _,ch in vis))
        cm   = {ch:palette[i%len(palette)] for i,ch in enumerate(uniq)}
        x=0
        for count,ch in vis:
            w=max(count,0.7)
            from matplotlib.patches import FancyBboxPatch
            ax.add_patch(FancyBboxPatch((x,0.3),w*0.88,0.38,
                boxstyle="round,pad=0.02",facecolor=cm.get(ch,ACC1),edgecolor=BG0,lw=1))
            ax.text(x+w*0.44,0.5,repr(ch),ha="center",va="center",
                    fontsize=min(9,60/max(count,1)),color=BG0,fontweight="bold")
            ax.text(x+w*0.44,0.2,f"×{count}",ha="center",color=cm.get(ch,ACC1),fontsize=7)
            x+=w+0.18
        ax.set_xlim(-0.2,x+0.2); ax.set_ylim(0,1)
        ax.set_title(f"Run Visualization (first {len(vis)} runs)",color=ACC1,fontsize=9)

        ax = fig.add_subplot(gs[1]); ax.set_facecolor(BG0)
        bars=ax.bar(["Original","Compressed"],[orig,comp],
                    color=[RED,ACC4],alpha=0.85,edgecolor=BG0,width=0.4)
        for b,v in zip(bars,[orig,comp]):
            ax.text(b.get_x()+b.get_width()/2,v+0.3,str(v),
                    ha="center",fontsize=13,color=TXT,fontweight="bold")
        ax.set_ylabel("Characters"); ax.set_title(f"Size Comparison  ({ratio:.1f}% savings)",color=ACC1,fontsize=9)
        fig.suptitle("Run-Length Encoding (RLE)", color=TXT, fontsize=11, fontweight="bold")
        self._show_fig(fig, f"  Encoded: '{encoded[:70]}{'…' if len(encoded)>70 else ''}'  |  Savings: {ratio:.1f}%")

    def _show_dct(self):
        if self.current_image is None:
            messagebox.showwarning("No Image","Load an image first."); return
        gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
        q    = self.dct_quality.get()
        recon, psnr, cr = run_dct(gray, q)
        diff = np.abs(gray[:recon.shape[0],:recon.shape[1]].astype(int)-recon.astype(int))

        fig = Figure(figsize=(14,5), facecolor=BG1)
        gs  = gridspec.GridSpec(1,4, figure=fig, wspace=0.28)
        for ax,(im,title,cm) in zip(
            [fig.add_subplot(gs[i]) for i in range(4)],
            [(gray,"Original","gray"),(recon,f"Reconstructed (Q={q}%)","gray"),
             (diff,"Error Map","hot"),(np.log(np.abs(dct2(gray[64:72,64:72].astype(float)))+1),"DCT Block (8×8 log)","plasma")]
        ):
            ax.set_facecolor(BG0); ax.imshow(im,cmap=cm)
            ax.set_title(title,color=ACC3,fontsize=9); ax.axis("off")
        fig.suptitle("DCT Image Compression", color=TXT, fontsize=11, fontweight="bold")
        self._show_fig(fig, f"  Quality: {q}%  |  PSNR: {psnr:.2f} dB  |  Compression ratio: {cr:.1f}x")

    def _show_histeq(self):
        if self.current_image is None:
            messagebox.showwarning("No Image","Load an image first."); return
        gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
        dark = (gray*0.4).astype(np.uint8)
        eq   = run_histeq(dark)

        fig = Figure(figsize=(14,6), facecolor=BG1)
        gs  = gridspec.GridSpec(2,3, figure=fig, hspace=0.42, wspace=0.32)
        for ax,(im,t) in zip([fig.add_subplot(gs[0,i]) for i in range(3)],
            [(dark,"Input (darkened)"),(eq,"After Equalization"),
             (eq.astype(int)-dark.astype(int)+128,"Difference Map")]):
            ax.set_facecolor(BG0); ax.imshow(im,cmap="gray" if "Map" not in t else "RdBu",vmin=0,vmax=255)
            ax.set_title(t,color=ACC4,fontsize=9); ax.axis("off")
        for ax,(im,t,c) in zip([fig.add_subplot(gs[1,i]) for i in range(2)],
            [(dark,"Input Histogram",MUTED),(eq,"Output Histogram",ACC4)]):
            ax.set_facecolor(BG0)
            h,_=np.histogram(im.flatten(),256,[0,256])
            ax.bar(np.arange(256),h,width=1,color=c,alpha=0.8)
            ax.set_title(t,color=ACC4,fontsize=9); ax.set_xlim(0,255)
        ax=fig.add_subplot(gs[1,2]); ax.set_facecolor(BG0)
        for im,c,lb in [(dark,MUTED,"Before"),(eq,ACC4,"After")]:
            cdf=np.cumsum(np.histogram(im.flatten(),256,[0,256])[0])
            ax.plot(cdf/cdf[-1],color=c,lw=2,label=lb)
        ax.plot([0,255],[0,1],"--",color=RED,alpha=0.6,label="Ideal")
        ax.legend(fontsize=8); ax.set_title("CDF",color=ACC4,fontsize=9)
        fig.suptitle("Histogram Equalization", color=TXT, fontsize=11, fontweight="bold")
        self._show_fig(fig, f"  Mean: {dark.mean():.1f} → {eq.mean():.1f}  |  Std: {dark.std():.1f} → {eq.std():.1f}")

    def _show_edges(self):
        if self.current_image is None:
            messagebox.showwarning("No Image","Load an image first."); return
        gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
        sobel,sh,sv,canny = run_edges(gray)
        fig = Figure(figsize=(14,4.5), facecolor=BG1)
        gs  = gridspec.GridSpec(1,5, figure=fig, wspace=0.18)
        for ax,(im,t,cm) in zip([fig.add_subplot(gs[i]) for i in range(5)],
            [(gray.astype(float)/255,"Original","gray"),(sh,"Sobel H","RdBu"),
             (sv,"Sobel V","RdBu"),(sobel,"Sobel |G|","hot"),(canny,"Canny","gray")]):
            ax.set_facecolor(BG0); ax.imshow(im,cmap=cm)
            ax.set_title(t,color=RED if t!="Original" else TXT,fontsize=9); ax.axis("off")
        fig.suptitle("Edge Detection — Sobel & Canny", color=TXT, fontsize=11, fontweight="bold")
        self._show_fig(fig, f"  Canny edge pixels: {canny.mean()*100:.2f}%  |  Sobel max: {sobel.max():.4f}")

    def _show_fft(self):
        if self.current_audio is None:
            messagebox.showwarning("No Audio","Load WAV or use Demo Signal."); return
        data, sr = self.current_audio
        seg = data[:min(len(data),sr*2)]
        freqs,mag,phase = run_fft(seg, sr)
        t = np.arange(len(seg))/sr

        fig = Figure(figsize=(13,6), facecolor=BG1)
        gs  = gridspec.GridSpec(2,2, figure=fig, hspace=0.44, wspace=0.34)

        ax=fig.add_subplot(gs[0,:]); ax.set_facecolor(BG0)
        sh=min(len(t),2000)
        ax.plot(t[:sh],seg[:sh],color=ACC1,lw=0.9,alpha=0.9)
        ax.set_title("Time-Domain Signal",color=ACC1,fontsize=9); ax.set_xlabel("Time (s)"); ax.grid(True)

        ax=fig.add_subplot(gs[1,0]); ax.set_facecolor(BG0)
        ax.plot(freqs,mag,color=ACC4,lw=1.2)
        top5=np.argsort(mag)[-5:]
        for i in top5:
            if mag[i]>mag.max()*0.08:
                ax.annotate(f"{freqs[i]:.0f}Hz",xy=(freqs[i],mag[i]),
                            xytext=(freqs[i]+sr*0.012,mag[i]*0.9),
                            fontsize=7,color=ACC3,
                            arrowprops=dict(arrowstyle="->",color=ACC3,lw=0.8))
        ax.set_title("Magnitude Spectrum |X(f)|",color=ACC4,fontsize=9)
        ax.set_xlabel("Frequency (Hz)"); ax.set_xlim(0,sr//2); ax.grid(True)

        ax=fig.add_subplot(gs[1,1]); ax.set_facecolor(BG0)
        ax.plot(freqs,phase,color=ACC2,lw=0.8,alpha=0.8)
        ax.set_title("Phase Spectrum ∠X(f)",color=ACC2,fontsize=9)
        ax.set_xlabel("Frequency (Hz)"); ax.set_xlim(0,sr//2); ax.grid(True)

        fig.suptitle("FFT Spectrum Analysis", color=TXT, fontsize=11, fontweight="bold")
        pf=freqs[np.argmax(mag)]
        self._show_fig(fig,f"  SR: {sr} Hz  |  Length: {len(seg)/sr:.2f}s  |  Dominant freq: {pf:.1f} Hz")

    def _show_adpcm(self):
        if self.current_audio is None:
            messagebox.showwarning("No Audio","Load WAV or use Demo Signal."); return
        data, sr = self.current_audio
        t,sig,recon,errors,ob,cb = run_adpcm(data, sr)
        ratio = ob/max(cb,1)

        fig = Figure(figsize=(13,6), facecolor=BG1)
        gs  = gridspec.GridSpec(2,2, figure=fig, hspace=0.44, wspace=0.34)

        ax=fig.add_subplot(gs[0,:]); ax.set_facecolor(BG0)
        sh=min(len(t),800)
        ax.plot(t[:sh],sig[:sh],  color=ACC1,lw=1.2,label="Original",alpha=0.9)
        ax.plot(t[:sh],recon[:sh],color=ACC3,lw=1.0,ls="--",label="Reconstructed")
        ax.legend(fontsize=8); ax.grid(True)
        ax.set_title("Original vs ADPCM Reconstructed",color=ACC2,fontsize=9)
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (norm.)")

        ax=fig.add_subplot(gs[1,0]); ax.set_facecolor(BG0)
        ax.fill_between(t,errors,color=RED,alpha=0.7)
        ax.set_title("Quantisation Error",color=RED,fontsize=9)
        ax.set_xlabel("Time (s)"); ax.grid(True)

        ax=fig.add_subplot(gs[1,1]); ax.set_facecolor(BG0); ax.axis("off")
        rows=[("Method","ADPCM 4-bit"),("Input","16-bit PCM"),("Output","4-bit"),
              ("Ratio",f"{ratio:.1f}:1"),("Orig bits",f"{ob:,}"),
              ("Comp bits",f"{cb:,}"),("Mean err",f"{errors.mean():.5f}"),
              ("Max err", f"{errors.max():.5f}")]
        y=0.92
        for k,v in rows:
            ax.text(0.02,y,k+":", color=MUTED, fontsize=9, transform=ax.transAxes)
            ax.text(0.52,y,v,     color=ACC2,  fontsize=9, transform=ax.transAxes, fontweight="bold")
            y-=0.10
        ax.set_title("ADPCM Summary",color=ACC2,fontsize=9)
        fig.suptitle("ADPCM Audio Compression", color=TXT, fontsize=11, fontweight="bold")
        self._show_fig(fig,f"  Compression: {ratio:.1f}:1  |  Mean error: {errors.mean():.5f}  |  Max error: {errors.max():.5f}")

    def _show_harris(self):
        if not self.video_frames:
            messagebox.showwarning("No Video","Load a video or use Demo Video."); return
        harris,flow_img,mag,g0,g1 = run_harris_flow(self.video_frames)
        if harris is None: return

        fig = Figure(figsize=(14,6), facecolor=BG1)
        gs  = gridspec.GridSpec(2,3, figure=fig, hspace=0.36, wspace=0.22)

        ax=fig.add_subplot(gs[0,0]); ax.set_facecolor(BG0)
        ax.imshow(cv2.cvtColor(self.video_frames[0],cv2.COLOR_BGR2RGB))
        ax.set_title("Frame 0",color=TXT,fontsize=9); ax.axis("off")

        ax=fig.add_subplot(gs[0,1]); ax.set_facecolor(BG0)
        im=ax.imshow(harris,cmap="hot")
        ax.set_title("Harris Response R(x,y)",color=ACC3,fontsize=9); ax.axis("off")
        fig.colorbar(im,ax=ax,fraction=0.046,pad=0.02)

        f0c=self.video_frames[0].copy(); f0c[harris>0.01*harris.max()]=[0,0,255]
        ax=fig.add_subplot(gs[0,2]); ax.set_facecolor(BG0)
        ax.imshow(cv2.cvtColor(f0c,cv2.COLOR_BGR2RGB))
        ax.set_title("Corners (red)",color=ACC3,fontsize=9); ax.axis("off")

        ax=fig.add_subplot(gs[1,0]); ax.set_facecolor(BG0)
        ax.imshow(cv2.cvtColor(self.video_frames[-1],cv2.COLOR_BGR2RGB))
        ax.set_title(f"Frame {len(self.video_frames)-1}",color=TXT,fontsize=9); ax.axis("off")

        ax=fig.add_subplot(gs[1,1]); ax.set_facecolor(BG0)
        ax.imshow(cv2.cvtColor(flow_img,cv2.COLOR_BGR2RGB))
        ax.set_title("Lucas-Kanade Flow Vectors",color=ACC4,fontsize=9); ax.axis("off")

        ax=fig.add_subplot(gs[1,2]); ax.set_facecolor(BG0)
        ax.hist(mag.flatten(),bins=60,color=ACC4,alpha=0.85,edgecolor=BG0)
        ax.set_title("Motion Magnitude (Farneback dense)",color=ACC4,fontsize=9)
        ax.set_xlabel("px/frame"); ax.set_ylabel("Pixel count"); ax.grid(True)

        fig.suptitle("Harris Corner Detection + Optical Flow", color=TXT, fontsize=11, fontweight="bold")
        nc=int((harris>0.01*harris.max()).sum())
        self._show_fig(fig,f"  Frames: {len(self.video_frames)}  |  Corners: {nc}  |  Mean motion: {mag.mean():.2f} px/frame")

    # ─────────────────────────────────────────────
    #  NEW AUDIO EFFECT PLOTS
    # ─────────────────────────────────────────────
    def _show_echo(self):
        if self.current_audio is None:
            messagebox.showwarning("No Audio","Load WAV or use Demo Signal."); return
        data, sr = self.current_audio
        delay = self.echo_delay.get()
        gain  = self.echo_gain.get()
        out = apply_echo(data, sr, delay, gain)
        self.processed_audio = (out, sr)
        t = np.arange(len(data)) / sr
        seg = min(len(t), 2000)

        fig = Figure(figsize=(13,4), facecolor=BG1)
        ax = fig.add_subplot(111); ax.set_facecolor(BG0)
        ax.plot(t[:seg], data[:seg], color=ACC1, lw=0.8, label="Original", alpha=0.6)
        ax.plot(t[:seg], out[:seg],   color=ACC4, lw=0.8, label="Echo-processed")
        ax.legend(); ax.grid(True); ax.set_title(f"Echo: delay={delay}ms, gain={gain}", color=ACC2)
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
        fig.suptitle("Echo Effect (FIR Comb Filter)", color=TXT, fontsize=11, fontweight="bold")
        self._show_fig(fig, f"  Delay: {delay} ms | Gain: {gain}")

    def _show_flanger(self):
        if self.current_audio is None:
            messagebox.showwarning("No Audio","Load WAV or use Demo Signal."); return
        data, sr = self.current_audio
        base = self.fl_base.get()
        depth = self.fl_depth.get()
        rate = self.fl_rate.get()
        out = apply_flanger(data, sr, base, depth, rate)
        self.processed_audio = (out, sr)
        t = np.arange(len(data)) / sr
        seg = min(len(t), 2000)

        fig = Figure(figsize=(13,4), facecolor=BG1)
        ax = fig.add_subplot(111); ax.set_facecolor(BG0)
        ax.plot(t[:seg], data[:seg], color=ACC1, lw=0.8, label="Original", alpha=0.6)
        ax.plot(t[:seg], out[:seg],   color=ACC4, lw=0.8, label="Flanger")
        ax.legend(); ax.grid(True)
        ax.set_title(f"Flanger: base={base}ms, depth={depth}ms, LFO={rate}Hz", color=ACC2)
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
        fig.suptitle("Flanger Effect (Modulated Delay)", color=TXT, fontsize=11, fontweight="bold")
        self._show_fig(fig, f"  Base delay: {base} ms | Depth: {depth} ms | LFO rate: {rate} Hz")

    def _show_tremolo(self):
        if self.current_audio is None:
            messagebox.showwarning("No Audio","Load WAV or use Demo Signal."); return
        data, sr = self.current_audio
        rate = self.trem_rate.get()
        depth = self.trem_depth.get()
        out = apply_tremolo(data, sr, rate, depth)
        self.processed_audio = (out, sr)
        t = np.arange(len(data)) / sr
        seg = min(len(t), 2000)

        fig = Figure(figsize=(13,4), facecolor=BG1)
        ax = fig.add_subplot(111); ax.set_facecolor(BG0)
        ax.plot(t[:seg], data[:seg], color=ACC1, lw=0.8, label="Original", alpha=0.6)
        ax.plot(t[:seg], out[:seg],   color=ACC4, lw=0.8, label="Tremolo")
        ax.legend(); ax.grid(True)
        ax.set_title(f"Tremolo: rate={rate}Hz, depth={depth}", color=ACC2)
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
        fig.suptitle("Tremolo Effect (Amplitude Modulation)", color=TXT, fontsize=11, fontweight="bold")
        self._show_fig(fig, f"  Modulation rate: {rate} Hz | Depth: {depth}")

# ══════════════════════════════════════════════════════════════
def main():
    app = MultimediaApp()
    app.mainloop()

if __name__ == "__main__":
    main()