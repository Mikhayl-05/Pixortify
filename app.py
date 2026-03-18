"""
Pixortify — GUI v3.3
===================
Fixes in this version:
  • Reset/Cancel benar-benar memutus thread dan mengembalikan UI ke state awal
    - _running dijaga dengan threading.Event, bukan bool biasa
    - Reset/Cancel tidak pernah memanggil configure(image=None)
    - Semua CTkImage disimpan di dict self._imgs{} agar tidak di-GC
  • Real-time preview ukuran aspek rasio sesuai output
  • Output preview di panel kiri tetap muncul & ter-reset
  • Panel kanan: diagram statistik (bar chart MSE/PSNR/SSIM) setelah slider
"""
from __future__ import annotations

import sys, threading, datetime, math
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk

try:
    import customtkinter as ctk
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    HAS_CTK = True
except ImportError:
    HAS_CTK = False

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.pipeline import run, Config, CancelToken, calc_work_size
from core.matcher  import GPU_BACKEND

# ════════════════════════════════════════════════════════════════
# Theme
# ════════════════════════════════════════════════════════════════
BG      = "#0d1117"; CARD  = "#161b22"; PANEL = "#21262d"; BORDER = "#30363d"
ACCENT  = "#00BFFF"; GREEN = "#3fb950"; YELLOW= "#d29922"; RED    = "#f85149"
PURPLE  = "#6e40c9"; TXT   = "#e6edf3"; MUTED = "#8b949e"; LOG_TXT= "#7ee787"

PRV_SM   = (170, 170)
PRV_LG   = (250, 250)
RT_W, RT_H = 760, 240   # real-time preview canvas size

MODES = {"⚡ Fast":"fast","⚖ Balanced":"balanced","🔥 Insane":"insane","🧩 Patch":"patch"}
SIDES = {"128 px":128,"256 px":256,"400 px":400,"512 px":512,"768 px":768}
PATCH_SIZES = {"8 × 8":8,"16 × 16":16}

# ════════════════════════════════════════════════════════════════
# PIL helpers (no CTk dependency)
# ════════════════════════════════════════════════════════════════

def _pil_placeholder(w, h, text=""):
    img  = Image.new("RGB", (max(w,1), max(h,1)), PANEL)
    if text:
        d  = ImageDraw.Draw(img)
        tw = max(1, int(len(text)*5.5))
        d.text(((w-tw)//2, h//2-8), text, fill=MUTED)
    return img

def _pil_to_ctk(pil: Image.Image, box: tuple[int,int]) -> "ctk.CTkImage":
    c = pil.copy(); c.thumbnail(box, Image.LANCZOS)
    return ctk.CTkImage(light_image=c, dark_image=c, size=c.size)

def _pil_to_ctk_exact(pil: Image.Image) -> "ctk.CTkImage":
    """No thumbnail — use exact size."""
    return ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)

def _make_slider_composite(left: Image.Image, right: Image.Image,
                            split: float, cw: int, ch: int) -> "ctk.CTkImage":
    """Before/after slider composite respecting actual image AR."""
    W, H  = left.size
    scale = min(cw / W, ch / H)
    rw, rh = max(1, int(W*scale)), max(1, int(H*scale))
    l_r = left.resize((rw,rh), Image.LANCZOS)
    r_r = right.resize((rw,rh), Image.LANCZOS)
    canvas = Image.new("RGB", (cw, ch), PANEL)
    ox, oy = (cw-rw)//2, (ch-rh)//2
    xs = max(0, min(rw, int(rw*split)))
    canvas.paste(l_r.crop((0,0,xs,rh)), (ox,oy))
    canvas.paste(r_r.crop((xs,0,rw,rh)), (ox+xs,oy))
    d  = ImageDraw.Draw(canvas)
    lx = ox+xs
    d.line([(lx,oy),(lx,oy+rh)], fill="#ffffff", width=2)
    cy = oy+rh//2
    d.ellipse([lx-8,cy-8,lx+8,cy+8], fill="#ffffff")
    if split>0.06: d.text((ox+5,oy+5), "Target", fill="#ffffff99")
    if split<0.94: d.text((lx+5,oy+5), "Output", fill="#ffffff99")
    return ctk.CTkImage(light_image=canvas, dark_image=canvas, size=(cw,ch))

def _draw_stat_chart(mse:float, psnr:float, ssim:float, w:int, h:int) -> "ctk.CTkImage":
    """Draw a small bar-chart image for MSE, PSNR, SSIM."""
    img  = Image.new("RGB", (w, h), CARD)
    draw = ImageDraw.Draw(img)

    bars = [
        ("MSE",  min(mse/10000, 1.0),  "#f85149", f"{mse:.0f}"),
        ("PSNR", min(psnr/50,   1.0),  "#00BFFF", f"{psnr:.1f} dB"),
        ("SSIM", max(0, ssim),         "#3fb950", f"{ssim:.3f}"),
    ]
    pad  = 14
    bw   = (w - pad*2 - 12) // 3
    base = h - 36

    for i,(label, val, color, valstr) in enumerate(bars):
        x0   = pad + i*(bw+6)
        bh   = max(4, int((base-28)*val))
        y0   = base - bh
        # bar
        draw.rectangle([x0, y0, x0+bw, base], fill=color)
        # label below bar
        lw = int(len(label)*5.5)
        draw.text((x0+(bw-lw)//2, base+4), label, fill=MUTED)
        # value above bar
        vw = int(len(valstr)*5)
        vx = max(x0, x0+(bw-vw)//2)
        draw.text((vx, max(2, y0-14)), valstr, fill=TXT)

    # Title
    draw.text((pad, 4), "Quality Metrics", fill=MUTED)
    return ctk.CTkImage(light_image=img, dark_image=img, size=(w,h))


# ════════════════════════════════════════════════════════════════
# App
# ════════════════════════════════════════════════════════════════
class PRIRApp(ctk.CTk if HAS_CTK else tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Pixortify  —  Pixel Rearrangement Image Reconstruction")
        self.geometry("1360x920"); self.minsize(1020,700)
        self.resizable(True,True); self.configure(fg_color=BG)

        # ── App state ──────────────────────────────────────────
        self.src_path: str|None = None
        self.tgt_path: str|None = None
        self.src_img:  Image.Image|None = None
        self.tgt_img:  Image.Image|None = None
        self.result_img: Image.Image|None = None
        self.out_dir  = str(Path.home()/"Pictures")
        self._slider_val = 0.5

        # Thread control — Event is safer than a plain bool:
        # .set() = running, .clear() = stopped
        self._running_evt = threading.Event()
        self._cancel_tok: CancelToken|None = None

        # ── CTkImage store (key → CTkImage) prevents GC ────────
        # Rule: NEVER store CTkImage only in a local variable.
        # Always put it here AND in label._img.
        self._imgs: dict[str, "ctk.CTkImage"] = {}

        self._build_ui()
        self._refresh_outdir()
        self._log(f"[Init] Pixortify  GPU: {GPU_BACKEND}")

    # ──────────────────────────────────────────────────────────
    # Image store helpers
    # ──────────────────────────────────────────────────────────

    def _store(self, key:str, ctk_img:"ctk.CTkImage") -> "ctk.CTkImage":
        """Save CTkImage in the store and return it."""
        self._imgs[key] = ctk_img
        return ctk_img

    def _ph_ctk(self, w:int, h:int, text:str="") -> "ctk.CTkImage":
        pil = _pil_placeholder(w, h, text)
        return ctk.CTkImage(light_image=pil, dark_image=pil, size=(w,h))

    def _set_img(self, label:"ctk.CTkLabel", key:str,
                 pil:Image.Image, box:tuple[int,int]):
        """Set label image safely; store CTkImage to prevent GC."""
        ctk_img  = _pil_to_ctk(pil, box)
        stored   = self._store(key, ctk_img)
        label._img = stored          # also on label itself
        label.configure(image=stored, text="")

    def _set_img_exact(self, label:"ctk.CTkLabel", key:str, pil:Image.Image):
        ctk_img  = _pil_to_ctk_exact(pil)
        stored   = self._store(key, ctk_img)
        label._img = stored
        label.configure(image=stored, text="")

    def _clear_img(self, label:"ctk.CTkLabel", key:str,
                   w:int, h:int, text:str=""):
        """Reset label to placeholder — never configure(image=None)."""
        ctk_img  = self._ph_ctk(w, h, text)
        stored   = self._store(key, ctk_img)
        label._img = stored
        label.configure(image=stored, text="")

    # ──────────────────────────────────────────────────────────
    # Build UI
    # ──────────────────────────────────────────────────────────

    def _build_ui(self):
        # Title bar
        bar = ctk.CTkFrame(self, fg_color=CARD, corner_radius=0, height=54)
        bar.pack(fill="x"); bar.pack_propagate(False)
        ctk.CTkLabel(bar,text="Pixortify",font=ctk.CTkFont("Courier",20,"bold"),
                     text_color=ACCENT).pack(side="left",padx=18)
        ctk.CTkLabel(bar,text="Pixel Rearrangement  •  Bijective Mapping",
                     font=ctk.CTkFont("Courier",11),text_color=MUTED).pack(side="left")
        ctk.CTkLabel(bar,text=f"GPU: {GPU_BACKEND.upper()}",
                     font=ctk.CTkFont("Courier",11,"bold"),
                     text_color=GREEN if GPU_BACKEND!="cpu" else MUTED
                     ).pack(side="right",padx=18)

        body = ctk.CTkFrame(self,fg_color=BG)
        body.pack(fill="both",expand=True,padx=10,pady=8)

        # Left panel — fixed 390px
        lw = ctk.CTkFrame(body,fg_color=BG,width=390)
        lw.pack(side="left",fill="y",padx=(0,8)); lw.pack_propagate(False)
        ls = ctk.CTkScrollableFrame(lw,fg_color="transparent",
                                    scrollbar_button_color=PANEL,
                                    scrollbar_button_hover_color=ACCENT)
        ls.pack(fill="both",expand=True)

        # Right panel — fills rest
        rw = ctk.CTkFrame(body,fg_color=BG)
        rw.pack(side="left",fill="both",expand=True)
        rs = ctk.CTkScrollableFrame(rw,fg_color="transparent",
                                    scrollbar_button_color=PANEL,
                                    scrollbar_button_hover_color=ACCENT)
        rs.pack(fill="both",expand=True)

        self._build_left(ls)
        self._build_right(rs)

    # ──────────────────────────────────────────────────────────
    # LEFT
    # ──────────────────────────────────────────────────────────

    def _build_left(self, p):
        # Source
        self._sec(p,"📥  Input 1 — Source Image")
        self.src_slot = self._make_slot(p, PRV_SM, "src_slot_ph",
                                        "Klik untuk\nmemuat Source")
        self.src_slot.bind("<Button-1>", lambda e: self._pick("source"))
        self._hint(p,"Sumber semua pixel  •  warna tidak berubah")
        self.src_info = self._sublabel(p,""); self._div(p)

        # Target
        self._sec(p,"🎯  Input 2 — Target Image")
        self.tgt_slot = self._make_slot(p, PRV_SM, "tgt_slot_ph",
                                        "Klik untuk\nmemuat Target")
        self.tgt_slot.bind("<Button-1>", lambda e: self._pick("target"))
        self._hint(p,"Aspek rasio output mengikuti gambar ini")
        self.tgt_info = self._sublabel(p,""); self._div(p)

        # Output folder
        self._sec(p,"📁  Output Folder")
        fr = ctk.CTkFrame(p,fg_color="transparent"); fr.pack(fill="x",padx=6,pady=2)
        self.outdir_lbl = ctk.CTkLabel(fr,text="",font=ctk.CTkFont("Courier",10),
                                       text_color=MUTED,anchor="w",wraplength=250)
        self.outdir_lbl.pack(side="left",fill="x",expand=True,padx=(2,4))
        ctk.CTkButton(fr,text="Pilih",width=60,height=26,
                      font=ctk.CTkFont("Courier",11),
                      fg_color=PANEL,hover_color=CARD,text_color=TXT,
                      corner_radius=6,command=self._pick_outdir).pack(side="right")
        self._div(p)

        # Settings
        self._sec(p,"⚙  Settings")
        self._lbl(p,"Mode Matching")
        self.mode_var = ctk.StringVar(value="⚖ Balanced")
        self.mode_seg = ctk.CTkSegmentedButton(
            p,values=list(MODES.keys()),variable=self.mode_var,
            font=ctk.CTkFont("Courier",10),
            fg_color=PANEL,selected_color=ACCENT,selected_hover_color="#009ACC",
            unselected_color=PANEL,text_color=TXT,command=self._on_mode_change)
        self.mode_seg.pack(fill="x",padx=6,pady=(2,6))

        self.patch_frame = ctk.CTkFrame(p,fg_color="transparent")
        self.patch_frame.pack(fill="x")
        self._lbl(self.patch_frame,"Ukuran Patch")
        self.patch_var = ctk.StringVar(value="8 × 8")
        ctk.CTkOptionMenu(self.patch_frame,values=list(PATCH_SIZES.keys()),
                          variable=self.patch_var,
                          font=ctk.CTkFont("Courier",11),fg_color=PANEL,
                          button_color=PURPLE,dropdown_fg_color=PANEL
                          ).pack(fill="x",padx=6,pady=(2,6))
        self.patch_frame.pack_forget()

        self._lbl(p,"Resolusi Output  (sisi terpanjang)")
        self.side_var = ctk.StringVar(value="256 px")
        ctk.CTkOptionMenu(p,values=list(SIDES.keys()),variable=self.side_var,
                          font=ctk.CTkFont("Courier",11),fg_color=PANEL,
                          button_color=ACCENT,dropdown_fg_color=PANEL,
                          command=lambda _: self._update_res_hint()
                          ).pack(fill="x",padx=6,pady=(2,2))
        self.res_hint = ctk.CTkLabel(p,text="Muat target untuk preview resolusi",
                                     font=ctk.CTkFont("Courier",9),
                                     text_color=MUTED,anchor="w")
        self.res_hint.pack(fill="x",padx=8,pady=(0,6))

        self._lbl(p,"Color Space")
        self.cs_var = ctk.StringVar(value="LAB")
        ctk.CTkSegmentedButton(p,values=["LAB","RGB","HSV"],variable=self.cs_var,
                               font=ctk.CTkFont("Courier",11),fg_color=PANEL,
                               selected_color=PURPLE,unselected_color=PANEL,
                               text_color=TXT).pack(fill="x",padx=6,pady=(2,6))

        self._lbl(p,"CPU Threads")
        self.thread_var = ctk.IntVar(value=4)
        trow = ctk.CTkFrame(p,fg_color="transparent"); trow.pack(fill="x",padx=6,pady=(0,6))
        ctk.CTkSlider(trow,from_=1,to=16,number_of_steps=15,variable=self.thread_var,
                      button_color=ACCENT,progress_color=ACCENT,
                      command=lambda v: self.thread_lbl.configure(text=f"{int(v)} threads")
                      ).pack(side="left",fill="x",expand=True)
        self.thread_lbl = ctk.CTkLabel(trow,text="4 threads",width=80,
                                       font=ctk.CTkFont("Courier",10),text_color=MUTED)
        self.thread_lbl.pack(side="right")
        self._div(p)

        # Buttons
        self.run_btn = ctk.CTkButton(p,text="▶  RUN",
                                     font=ctk.CTkFont("Courier",14,"bold"),
                                     fg_color=ACCENT,hover_color="#009ACC",text_color="#000000",
                                     height=44,corner_radius=8,command=self._run)
        self.run_btn.pack(fill="x",padx=6,pady=(8,3))

        self.cancel_btn = ctk.CTkButton(p,text="⏹  Batalkan",
                                        font=ctk.CTkFont("Courier",11),
                                        fg_color="#2d1515",hover_color="#3d1f1f",text_color=RED,
                                        height=32,corner_radius=8,command=self._cancel,
                                        state="disabled")
        self.cancel_btn.pack(fill="x",padx=6,pady=3)

        self.reset_btn = ctk.CTkButton(p,text="🔄  Reset Semua",
                                       font=ctk.CTkFont("Courier",11),
                                       fg_color=PANEL,hover_color=CARD,text_color=MUTED,
                                       height=32,corner_radius=8,command=self._reset)
        self.reset_btn.pack(fill="x",padx=6,pady=3)

        self.save_btn = ctk.CTkButton(p,text="💾  Simpan Hasil",
                                      font=ctk.CTkFont("Courier",11),
                                      fg_color=PANEL,hover_color=CARD,text_color=TXT,
                                      height=32,corner_radius=8,command=self._save,
                                      state="disabled")
        self.save_btn.pack(fill="x",padx=6,pady=3)
        self._div(p)

        # Output preview left-bottom
        self._sec(p,"🖼  Output Preview")
        self.out_slot = self._make_slot(p, PRV_SM, "out_slot_ph",
                                        "Hasil akan\nmuncul di sini")
        self.out_detail = ctk.CTkLabel(p,text="",font=ctk.CTkFont("Courier",10),
                                       text_color=MUTED,anchor="center",wraplength=350)
        self.out_detail.pack(pady=(0,8))
        ctk.CTkLabel(p,text="",height=20,fg_color="transparent").pack()

    # ──────────────────────────────────────────────────────────
    # RIGHT
    # ──────────────────────────────────────────────────────────

    def _build_right(self, p):
        # Three preview images
        prev_card = ctk.CTkFrame(p,fg_color=CARD,corner_radius=10)
        prev_card.pack(fill="x",pady=(0,8))
        prev_card.columnconfigure((0,1,2),weight=1)

        for col,(lbl,attr) in enumerate([
            ("📥 Source","pv_src"),("🎯 Target","pv_tgt"),("✨ Output","pv_out")]):
            cf = ctk.CTkFrame(prev_card,fg_color="transparent")
            cf.grid(row=0,column=col,padx=10,pady=10,sticky="ew")
            ctk.CTkLabel(cf,text=lbl,font=ctk.CTkFont("Courier",11,"bold"),
                         text_color=ACCENT).pack()
            slot = self._make_slot(cf, PRV_LG, f"{attr}_ph", "—", pack_padx=4, pack_pady=4)
            setattr(self, attr, slot)
            info = ctk.CTkLabel(cf,text="",font=ctk.CTkFont("Courier",9),text_color=MUTED)
            info.pack(); setattr(self, attr+"_info", info)

        # Real-time preview
        rt_card = ctk.CTkFrame(p,fg_color=CARD,corner_radius=10)
        rt_card.pack(fill="x",pady=(0,8))
        ctk.CTkLabel(rt_card,text="🎬  Real-Time Preview",
                     font=ctk.CTkFont("Courier",12,"bold"),text_color=ACCENT
                     ).pack(anchor="w",padx=10,pady=(8,2))
        ctk.CTkLabel(rt_card,text="Diperbarui setiap batch saat proses berjalan",
                     font=ctk.CTkFont("Courier",10),text_color=MUTED
                     ).pack(anchor="w",padx=10)
        self.rt_lbl = self._make_slot(rt_card, (RT_W, RT_H), "rt_ph",
                                      "Menunggu proses…", pack_padx=10, pack_pady=(4,10))

        # Before/After + Statistics side-by-side
        ba_stat_row = ctk.CTkFrame(p,fg_color="transparent")
        ba_stat_row.pack(fill="x",pady=(0,8))
        ba_stat_row.columnconfigure(0,weight=3)
        ba_stat_row.columnconfigure(1,weight=1,minsize=180)

        # Before/After card
        ba_card = ctk.CTkFrame(ba_stat_row,fg_color=CARD,corner_radius=10)
        ba_card.grid(row=0,column=0,sticky="nsew",padx=(0,6))
        ctk.CTkLabel(ba_card,text="↔  Before / After Slider",
                     font=ctk.CTkFont("Courier",11,"bold"),text_color=ACCENT
                     ).pack(anchor="w",padx=10,pady=(8,4))
        self._ba_hint = ctk.CTkLabel(ba_card,
                                     text="Jalankan proses untuk mengaktifkan slider",
                                     font=ctk.CTkFont("Courier",10),text_color=MUTED)
        self._ba_hint.pack(padx=10,pady=(0,4))
        self.slider_img_lbl = self._make_slot(ba_card,(600,180),"slider_ph","",
                                              pack_padx=10,pack_pady=(0,6))
        self.ba_slider = ctk.CTkSlider(ba_card,from_=0,to=1,number_of_steps=200,
                                       button_color=TXT,progress_color=ACCENT,
                                       command=self._on_ba_slider)
        self.ba_slider.set(0.5)
        self.ba_slider.pack(fill="x",padx=10,pady=(0,10))

        # Statistics card
        stat_card = ctk.CTkFrame(ba_stat_row,fg_color=CARD,corner_radius=10)
        stat_card.grid(row=0,column=1,sticky="nsew")
        ctk.CTkLabel(stat_card,text="📊  Statistics",
                     font=ctk.CTkFont("Courier",11,"bold"),text_color=ACCENT
                     ).pack(anchor="w",padx=10,pady=(8,4))
        self.stat_lbl = self._make_slot(stat_card,(180,200),"stat_ph","",
                                        pack_padx=8,pack_pady=(0,8))

        # Metrics row
        info_card = ctk.CTkFrame(p,fg_color=CARD,corner_radius=10)
        info_card.pack(fill="x",pady=(0,8))
        ctk.CTkLabel(info_card,text="📋  Info & Metrik",
                     font=ctk.CTkFont("Courier",12,"bold"),text_color=ACCENT
                     ).pack(anchor="w",padx=10,pady=(8,4))
        mrow = ctk.CTkFrame(info_card,fg_color=PANEL,corner_radius=8)
        mrow.pack(fill="x",padx=8,pady=(0,8))
        self.m_mse  = self._met(mrow,"MSE","—")
        self.m_psnr = self._met(mrow,"PSNR","—")
        self.m_ssim = self._met(mrow,"SSIM","—")
        self.m_time = self._met(mrow,"Waktu","—")
        self.m_size = self._met(mrow,"Resolusi","—")
        self.m_gpu  = self._met(mrow,"GPU",GPU_BACKEND.upper())
        self.m_bij  = self._met(mrow,"Bijeksi","—")

        # Progress
        pc = ctk.CTkFrame(p,fg_color=CARD,corner_radius=10)
        pc.pack(fill="x",pady=(0,8))
        ctk.CTkLabel(pc,text="⏳  Progress",font=ctk.CTkFont("Courier",12,"bold"),
                     text_color=ACCENT).pack(anchor="w",padx=10,pady=(8,2))
        self.status_lbl = ctk.CTkLabel(pc,text="Siap",font=ctk.CTkFont("Courier",11),
                                       text_color=MUTED,anchor="w")
        self.status_lbl.pack(anchor="w",padx=10)
        self.pbar = ctk.CTkProgressBar(pc,fg_color=PANEL,progress_color=ACCENT,height=14)
        self.pbar.set(0); self.pbar.pack(fill="x",padx=10,pady=(4,10))

        # Console log
        log_card = ctk.CTkFrame(p,fg_color=CARD,corner_radius=10)
        log_card.pack(fill="x",pady=(0,8))
        hdr = ctk.CTkFrame(log_card,fg_color="transparent")
        hdr.pack(fill="x",padx=10,pady=(8,2))
        ctk.CTkLabel(hdr,text="📋  Console Log",font=ctk.CTkFont("Courier",12,"bold"),
                     text_color=ACCENT).pack(side="left")
        for txt,cmd in [("📋 Copy",self._copy_log),("🗑 Clear",self._clear_log)]:
            ctk.CTkButton(hdr,text=txt,width=72,height=24,
                          font=ctk.CTkFont("Courier",10),
                          fg_color=PANEL,hover_color=BG,text_color=MUTED,
                          corner_radius=6,command=cmd).pack(side="right",padx=2)
        self.log_box = ctk.CTkTextbox(log_card,font=ctk.CTkFont("Courier",11),
                                      fg_color=PANEL,text_color=LOG_TXT,
                                      wrap="word",state="disabled",height=280)
        self.log_box.pack(fill="x",padx=8,pady=(0,8))
        ctk.CTkLabel(p,text="",height=12,fg_color="transparent").pack()

    # ──────────────────────────────────────────────────────────
    # Widget factories
    # ──────────────────────────────────────────────────────────

    def _make_slot(self, parent, size:tuple, store_key:str, text:str="",
                   pack_padx:int|tuple=6, pack_pady:int|tuple=4,
                   do_pack:bool=True) -> "ctk.CTkLabel":
        """
        Create a CTkLabel slot with a placeholder image, store the CTkImage,
        and optionally pack it. Returns the label.
        """
        ph  = self._ph_ctk(size[0], size[1], text)
        self._imgs[store_key] = ph
        lbl = ctk.CTkLabel(parent, image=ph, text="",
                           width=size[0], height=size[1],
                           fg_color=PANEL, corner_radius=8, cursor="hand2")
        lbl._img = ph
        if do_pack:
            lbl.pack(padx=pack_padx, pady=pack_pady)
        return lbl

    def _sec(self,p,t):
        ctk.CTkLabel(p,text=t,font=ctk.CTkFont("Courier",12,"bold"),
                     text_color=ACCENT,anchor="w").pack(fill="x",padx=6,pady=(10,2))

    def _lbl(self,p,t):
        ctk.CTkLabel(p,text=t,font=ctk.CTkFont("Courier",11),text_color=MUTED,
                     anchor="w").pack(fill="x",padx=6,pady=(4,0))

    def _hint(self,p,t):
        ctk.CTkLabel(p,text=t,font=ctk.CTkFont("Courier",10),text_color=MUTED,
                     anchor="center",wraplength=330).pack(pady=(0,2))

    def _sublabel(self,p,t):
        lbl = ctk.CTkLabel(p,text=t,font=ctk.CTkFont("Courier",9),
                           text_color=MUTED,anchor="center")
        lbl.pack(pady=(0,4)); return lbl

    def _div(self,p):
        ctk.CTkFrame(p,height=1,fg_color=BORDER).pack(fill="x",padx=6,pady=6)

    def _met(self,p,name,val):
        col = ctk.CTkFrame(p,fg_color="transparent")
        col.pack(side="left",expand=True,padx=6,pady=6)
        ctk.CTkLabel(col,text=name,font=ctk.CTkFont("Courier",10),text_color=MUTED).pack()
        lbl = ctk.CTkLabel(col,text=val,font=ctk.CTkFont("Courier",12,"bold"),text_color=TXT)
        lbl.pack(); return lbl

    # ──────────────────────────────────────────────────────────
    # Image set/clear helpers
    # ──────────────────────────────────────────────────────────

    def _show(self, label:"ctk.CTkLabel", key:str, pil:Image.Image, box:tuple):
        ci = _pil_to_ctk(pil, box)
        self._imgs[key] = ci; label._img = ci
        label.configure(image=ci, text="")

    def _clear(self, label:"ctk.CTkLabel", key:str, w:int, h:int, text:str=""):
        ci = self._ph_ctk(w, h, text)
        self._imgs[key] = ci; label._img = ci
        label.configure(image=ci, text="")

    # ──────────────────────────────────────────────────────────
    # Events
    # ──────────────────────────────────────────────────────────

    def _on_mode_change(self, val):
        if "Patch" in val: self.patch_frame.pack(fill="x", after=self.mode_seg)
        else:              self.patch_frame.pack_forget()

    def _on_ba_slider(self, val):
        self._slider_val = float(val)
        self._refresh_slider()

    def _refresh_slider(self):
        if self.tgt_img is None: return
        right = self.result_img if self.result_img else self.tgt_img
        # Fit slider area: 600 wide, adaptive height preserving AR
        W,H   = self.tgt_img.size
        sw    = 600
        sh    = max(100, int(H * sw / max(W,1)))
        ci    = _make_slider_composite(self.tgt_img, right, self._slider_val, sw, sh)
        self._imgs["slider"] = ci
        self.slider_img_lbl._img = ci
        self.slider_img_lbl.configure(image=ci, text="",
                                      width=sw, height=sh)

    # ──────────────────────────────────────────────────────────
    # Output folder
    # ──────────────────────────────────────────────────────────

    def _pick_outdir(self):
        d = filedialog.askdirectory(title="Pilih folder output",initialdir=self.out_dir)
        if d: self.out_dir=d; self._refresh_outdir(); self._log(f"[Output] → {d}")

    def _refresh_outdir(self):
        path=Path(self.out_dir); parts=path.parts
        disp = str(Path(*parts[-2:])) if len(parts)>=2 else str(path)
        self.outdir_lbl.configure(text=f"…/{disp}")

    # ──────────────────────────────────────────────────────────
    # Image load
    # ──────────────────────────────────────────────────────────

    def _pick(self, which:str):
        path = filedialog.askopenfilename(
            title=f"Pilih {which} image",
            filetypes=[("Gambar","*.png *.jpg *.jpeg *.bmp *.webp *.tiff"),("Semua","*")])
        if path: self._load(which, path)

    def _load(self, which:str, path:str):
        try:
            img=Image.open(path).convert("RGB"); W,H=img.size
            if which=="source":
                self.src_path=path; self.src_img=img
                self._show(self.src_slot, "src_slot", img, PRV_SM)
                self._show(self.pv_src,   "pv_src",   img, PRV_LG)
                self.pv_src_info.configure(text=f"{W}×{H} px")
                self.src_info.configure(text=f"{Path(path).name}  {W}×{H}")
            else:
                self.tgt_path=path; self.tgt_img=img
                self._show(self.tgt_slot, "tgt_slot", img, PRV_SM)
                self._show(self.pv_tgt,   "pv_tgt",   img, PRV_LG)
                self.pv_tgt_info.configure(text=f"{W}×{H} px")
                self.tgt_info.configure(text=f"{Path(path).name}  {W}×{H}")
                self._update_res_hint()
                self._refresh_slider()
            self._log(f"[Load] {which}: {Path(path).name}  ({W}×{H})")
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def _update_res_hint(self):
        if not self.tgt_path: return
        try:
            max_s=SIDES[self.side_var.get()]
            w,h=calc_work_size(self.tgt_path,max_s)
            self.res_hint.configure(
                text=f"→ Output: {w}×{h} px  (aspek rasio dijaga)",
                text_color=ACCENT)
        except Exception: pass

    # ──────────────────────────────────────────────────────────
    # Run
    # ──────────────────────────────────────────────────────────

    def _run(self):
        if self._running_evt.is_set():
            return
        if not self.src_path or not self.tgt_path:
            messagebox.showwarning("Gambar Belum Dimuat",
                                   "Harap muat Source dan Target Image terlebih dahulu.")
            return

        self._running_evt.set()
        self._cancel_tok = CancelToken()

        self.run_btn.configure(state="disabled", text="⏳  Running…")
        self.cancel_btn.configure(state="normal")
        self.save_btn.configure(state="disabled")
        self.pbar.set(0)
        self.status_lbl.configure(text="Memulai…", text_color=MUTED)
        self.m_bij.configure(text="—", text_color=TXT)

        self._clear(self.pv_out,   "pv_out",   *PRV_LG, "Memproses…")
        self._clear(self.out_slot, "out_slot", *PRV_SM, "Memproses…")
        self.pv_out_info.configure(text="")
        self.out_detail.configure(text="")
        self._clear(self.rt_lbl, "rt_ph", RT_W, RT_H, "Memulai…")
        self._clear_log()
        self._update_res_hint()

        cfg = Config(
            max_side    = SIDES[self.side_var.get()],
            color_space = self.cs_var.get(),
            mode        = MODES[self.mode_var.get()],
            batch_size  = 3000,
            n_threads   = int(self.thread_var.get()),
            patch_size  = PATCH_SIZES[self.patch_var.get()],
            run_eval    = True,
        )
        tok = self._cancel_tok

        def _live_log(msg:str):
            self.after(0, self._log, msg)

        def _frame(img:Image.Image):
            self.after(0, self._on_rt_frame, img)

        def worker():
            try:
                result = run(self.src_path, self.tgt_path, cfg,
                             self._on_progress, _live_log, _frame, tok)
                self.after(0, self._on_done, result)
            except InterruptedError:
                self.after(0, self._on_cancel)
            except Exception as exc:
                self.after(0, self._on_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    # ──────────────────────────────────────────────────────────
    # Cancel
    # ──────────────────────────────────────────────────────────

    def _cancel(self):
        if self._cancel_tok:
            self._cancel_tok.cancel()
        self._log("[Cancel] Pembatalan diminta…")
        self.cancel_btn.configure(state="disabled")
        self.status_lbl.configure(text="⏹  Membatalkan…", text_color=YELLOW)

    # ──────────────────────────────────────────────────────────
    # Reset — safe full reset, works whether running or not
    # ──────────────────────────────────────────────────────────

    def _reset(self):
        # 1. Stop any running process
        if self._running_evt.is_set():
            if self._cancel_tok:
                self._cancel_tok.cancel()
            # Don't wait — the worker thread will call _on_cancel via .after()
            # We just force the UI state right now
            self._running_evt.clear()

        # 2. Clear state
        self.src_path = self.tgt_path = None
        self.src_img  = self.tgt_img  = self.result_img = None

        # 3. Reset all image slots (no None, always placeholder)
        self._clear(self.src_slot, "src_slot", *PRV_SM, "Klik untuk\nmemuat Source")
        self._clear(self.tgt_slot, "tgt_slot", *PRV_SM, "Klik untuk\nmemuat Target")
        self._clear(self.out_slot, "out_slot", *PRV_SM, "Hasil akan\nmuncul di sini")
        self._clear(self.pv_src,   "pv_src",   *PRV_LG, "—")
        self._clear(self.pv_tgt,   "pv_tgt",   *PRV_LG, "—")
        self._clear(self.pv_out,   "pv_out",   *PRV_LG, "—")
        self._clear(self.rt_lbl,   "rt_ph",    RT_W, RT_H, "Menunggu proses dimulai…")
        self._clear(self.slider_img_lbl, "slider_ph", 600, 180, "")
        self._clear(self.stat_lbl, "stat_ph", 180, 200, "")

        # 4. Reset text labels
        for lbl in [self.pv_src_info, self.pv_tgt_info, self.pv_out_info,
                    self.src_info, self.tgt_info, self.out_detail]:
            lbl.configure(text="")

        # 5. Reset progress + status
        self.pbar.set(0)
        self.status_lbl.configure(text="Siap", text_color=MUTED)

        # 6. Reset metrics
        for m in [self.m_mse,self.m_psnr,self.m_ssim,
                  self.m_time,self.m_size,self.m_bij]:
            m.configure(text="—", text_color=TXT)

        # 7. Reset buttons
        self.run_btn.configure(state="normal", text="▶  RUN")
        self.cancel_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled")

        # 8. Reset hints
        self.res_hint.configure(text="Muat target untuk preview resolusi",
                                text_color=MUTED)
        self._ba_hint.configure(text="Jalankan proses untuk mengaktifkan slider")
        self.slider_img_lbl.configure(width=600, height=180)

        self._clear_log()
        self._log("[Reset] ✅  Siap untuk gambar baru")

    # ──────────────────────────────────────────────────────────
    # Progress / callbacks
    # ──────────────────────────────────────────────────────────

    def _on_progress(self, p:float, msg:str):
        self.after(0, self._set_progress, p, msg)

    def _set_progress(self, p:float, msg:str):
        self.pbar.set(p)
        self.status_lbl.configure(text=msg or f"{int(p*100)}%")

    def _on_rt_frame(self, img:Image.Image):
        """Real-time frame callback — called on main thread via .after()."""
        if not self._running_evt.is_set():
            return   # ignore frames after cancel/reset
        try:
            W, H = img.size
            # Scale to fit RT_W × RT_H keeping AR
            scale = min(RT_W / max(W,1), RT_H / max(H,1))
            rw = max(1, int(W*scale)); rh = max(1, int(H*scale))
            scaled = img.resize((rw, rh), Image.LANCZOS)
            ci = ctk.CTkImage(light_image=scaled, dark_image=scaled, size=(rw, rh))
            self._imgs["rt_frame"] = ci
            self.rt_lbl._img = ci
            self.rt_lbl.configure(image=ci, text="", width=rw, height=rh)

            # Also update output previews during processing
            self._show(self.pv_out,   "pv_out_rt",  img, PRV_LG)
            self._show(self.out_slot, "out_slot_rt", img, PRV_SM)
        except Exception:
            pass

    def _on_done(self, result):
        self._running_evt.clear()
        self.result_img = result.image
        W, H = result.image.size

        # Update all output previews
        self._show(self.pv_out,   "pv_out",   result.image, PRV_LG)
        self._show(self.out_slot, "out_slot", result.image, PRV_SM)
        self.pv_out_info.configure(text=f"{W}×{H} px")

        # Final real-time preview at correct AR
        scale = min(RT_W/max(W,1), RT_H/max(H,1))
        rw,rh = max(1,int(W*scale)), max(1,int(H*scale))
        scaled = result.image.resize((rw,rh), Image.LANCZOS)
        ci = ctk.CTkImage(light_image=scaled, dark_image=scaled, size=(rw,rh))
        self._imgs["rt_final"] = ci; self.rt_lbl._img = ci
        self.rt_lbl.configure(image=ci, text="", width=rw, height=rh)

        # Metrics
        m = result.metrics
        self.m_mse.configure( text=str(m.get("mse","—")))
        self.m_psnr.configure(text=f"{m.get('psnr','—')} dB")
        self.m_ssim.configure(text=str(m.get("ssim","—")))
        self.m_time.configure(text=f"{result.elapsed:.2f}s")
        self.m_size.configure(text=f"{W}×{H}")
        self.m_gpu.configure( text=result.gpu_used.upper(),
                              text_color=GREEN if result.gpu_used!="cpu" else MUTED)
        self.m_bij.configure( text="✅ Bijektif", text_color=GREEN)

        # Draw statistics chart
        try:
            mse_v  = float(m.get("mse",0))
            psnr_v = float(m.get("psnr",0))
            ssim_v = float(m.get("ssim",0))
            ci_stat = _draw_stat_chart(mse_v, psnr_v, ssim_v, 180, 200)
            self._imgs["stat"] = ci_stat; self.stat_lbl._img = ci_stat
            self.stat_lbl.configure(image=ci_stat, text="")
        except Exception: pass

        self.status_lbl.configure(
            text=f"✅  Selesai dalam {result.elapsed:.2f}s", text_color=GREEN)
        self.run_btn.configure(state="normal", text="▶  RUN")
        self.cancel_btn.configure(state="disabled")
        self.save_btn.configure(state="normal")

        self._refresh_slider()
        self._ba_hint.configure(text="← drag untuk membandingkan Target vs Output")
        self._auto_save(result)

    def _on_cancel(self):
        self._running_evt.clear()
        self.run_btn.configure(state="normal", text="▶  RUN")
        self.cancel_btn.configure(state="disabled")
        self.status_lbl.configure(text="⏹  Dibatalkan", text_color=YELLOW)
        self._log("[Cancel] Proses dibatalkan.")

    def _on_error(self, msg:str):
        self._running_evt.clear()
        self.run_btn.configure(state="normal", text="▶  RUN")
        self.cancel_btn.configure(state="disabled")
        self.status_lbl.configure(text="❌  Error", text_color=RED)
        self._log(f"[ERROR] {msg}")
        messagebox.showerror("Pipeline Error", f"{msg}\n\nLihat Console Log.")

    # ──────────────────────────────────────────────────────────
    # Save
    # ──────────────────────────────────────────────────────────

    def _auto_save(self, result):
        try:
            ss = Path(self.src_path).stem if self.src_path else "src"
            ts = Path(self.tgt_path).stem if self.tgt_path else "tgt"
            md = MODES[self.mode_var.get()]
            W,H = result.image.size
            fn  = f"prir_{ss}_x_{ts}_{md}_{W}x{H}.png"
            out = Path(self.out_dir)/fn
            result.image.save(str(out))
            m   = result.metrics
            self.out_detail.configure(
                text=f"{W}×{H}  •  PSNR {m.get('psnr','?')} dB"
                     f"  •  SSIM {m.get('ssim','?')}\n💾 {fn}")
            self._log(f"[Auto-Save] ✅ → {out}")
        except Exception as e:
            self._log(f"[Auto-Save] ❌ {e}")

    def _save(self):
        if not self.result_img: return
        path = filedialog.asksaveasfilename(
            title="Simpan hasil", initialdir=self.out_dir,
            defaultextension=".png",
            filetypes=[("PNG","*.png"),("JPEG","*.jpg"),("Semua","*")])
        if path:
            self.result_img.save(path); self._log(f"[Save] ✅ → {path}")

    # ──────────────────────────────────────────────────────────
    # Log
    # ──────────────────────────────────────────────────────────

    def _log(self, text:str):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"[{ts}] {text}\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _clear_log(self):
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0","end")
        self.log_box.configure(state="disabled")

    def _copy_log(self):
        try:
            self.log_box.configure(state="normal")
            c = self.log_box.get("1.0","end")
            self.log_box.configure(state="disabled")
            self.clipboard_clear(); self.clipboard_append(c)
            self._log("[Copy] Log disalin ✅")
        except Exception as e:
            self._log(f"[Copy] Gagal: {e}")


# ════════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════════

def main():
    if not HAS_CTK:
        print("ERROR: customtkinter belum terinstall.")
        print("Jalankan:  pip install customtkinter")
        sys.exit(1)
    PRIRApp().mainloop()

if __name__ == "__main__":
    main()
