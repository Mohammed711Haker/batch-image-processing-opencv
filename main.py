import os
import sys
import subprocess
import threading
import queue
import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ==============================================================================
# BAGIAN 1: FUNGSI-FUNGSI PEMROSESAN GAMBAR MODULAR (IMAGE PROCESSING ARCHITECTURE)
# ==============================================================================
# Catatan Akademik:
# Semua 9 teknik wajib diimplementasikan dalam fungsi terpisah yang modular,
# mudah dibaca, dan menggunakan kembali hasil antara (intermediate results)
# tanpa memodifikasi atau merusak gambar asli (menggunakan .copy()).

SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')

OUTPUT_SUBFOLDERS = {
    "grayscale": ("grayscale", "_gray"),
    "resized": ("resized", "_resized"),
    "gaussian_blur": ("gaussian_blur", "_blur"),
    "thresholding": ("thresholding", "_threshold"),
    "canny": ("canny", "_canny"),
    "contours": ("contours", "_contours"),
    "draw_contours": ("draw_contours", "_draw_contours"),
    "bounding_box": ("bounding_box", "_bounding_box"),
    "text_label": ("text_label", "_label"),
}


def load_image(filepath):
    """
    Membaca file gambar dari disk secara aman (mendukung path Unicode / karakter non-ASCII).
    Mengembalikan tuple: (image_array, error_message)
    """
    if not os.path.exists(filepath):
        return None, "File tidak ditemukan (File not found)."
    if os.path.getsize(filepath) == 0:
        return None, "File kosong / 0 byte (Empty file)."

    try:
        # Menggunakan numpy.fromfile dan cv2.imdecode agar aman terhadap path Unicode
        raw_bytes = np.fromfile(filepath, dtype=np.uint8)
        if raw_bytes.size == 0:
            return None, "Data file tidak dapat dibaca (Unreadable byte stream)."
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if image is None:
            return None, "Format gambar rusak atau tidak didukung (Corrupted or unsupported image)."
        return image, None
    except Exception as e:
        return None, f"Gagal memuat gambar: {str(e)}"


def save_image_unicode(filepath, image):
    """
    Menyimpan gambar ke disk secara aman (mendukung path Unicode) dan memverifikasi hasilnya.
    Mengembalikan tuple: (berhasil_boolean, pesan_error)
    """
    try:
        ext = os.path.splitext(filepath)[1].lower()
        if not ext or ext not in SUPPORTED_EXTENSIONS:
            ext = ".jpg"
            filepath = filepath + ext

        success, encoded_img = cv2.imencode(ext, image)
        if not success:
            return False, f"Gagal melakukan encoding gambar ke format {ext}."

        encoded_img.tofile(filepath)
        if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
            return False, "File output gagal ditulis ke penyimpanan."
        return True, None
    except Exception as e:
        return False, f"Gagal menyimpan file {os.path.basename(filepath)}: {str(e)}"


def create_output_directories(base_output_dir):
    """
    Membuat struktur folder output_images/ beserta 9 subfolder wajib secara otomatis.
    Jika pengguna sudah memilih folder bernama 'output_images', subfolder dibuat di dalamnya.
    Jika belum, sistem membuat folder 'output_images' di dalam direktori yang dipilih.
    """
    folder_name = os.path.basename(os.path.normpath(base_output_dir))
    if folder_name.lower() == "output_images":
        root_out = base_output_dir
    else:
        root_out = os.path.join(base_output_dir, "output_images")

    os.makedirs(root_out, exist_ok=True)

    directories = {}
    for key, (subfolder_name, _) in OUTPUT_SUBFOLDERS.items():
        sub_path = os.path.join(root_out, subfolder_name)
        os.makedirs(sub_path, exist_ok=True)
        directories[key] = sub_path

    return root_out, directories


# --- 4.1 Teknik 1: Grayscale ---
def process_grayscale(image):
    """
    Mengonversi gambar berwarna (BGR) menjadi gambar skala keabuan (Grayscale).
    Wajib menggunakan cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# --- 4.2 Teknik 2: Resize (Mempertahankan Aspect Ratio) ---
def process_resize(image, target_width=600):
    """
    Mengubah ukuran gambar ke lebar target yang konsisten (target_width)
    sambil mempertahankan rasio aspek asli (aspect ratio) agar objek tidak terdistorsi.
    """
    if target_width <= 0:
        target_width = 600
    orig_h, orig_w = image.shape[:2]
    if orig_w == 0 or orig_h == 0:
        raise ValueError("Dimensi gambar tidak valid (0 piksel).")

    aspect_ratio = orig_h / float(orig_w)
    target_height = max(1, int(round(target_width * aspect_ratio)))

    # Gunakan INTER_AREA saat memperkecil gambar, atau INTER_LINEAR saat memperbesar
    interp = cv2.INTER_AREA if target_width < orig_w else cv2.INTER_LINEAR
    resized_image = cv2.resize(image, (target_width, target_height), interpolation=interp)
    return resized_image


# --- 4.3 Teknik 3: Gaussian Blur ---
def process_gaussian_blur(image, kernel_size=5):
    """
    Menerapkan filter Gaussian Blur untuk mengurangi noise dan detail kecil.
    Ukuran kernel harus bilangan ganjil positif, misal (5, 5).
    """
    k = int(kernel_size)
    if k < 1:
        k = 5
    if k % 2 == 0:
        k += 1  # Pastikan selalu ganjil sesuai syarat OpenCV
    return cv2.GaussianBlur(image, (k, k), 0)


# --- 4.4 Teknik 4: Thresholding ---
def process_thresholding(blurred_gray_image, thresh_value=127):
    """
    Mengonversi gambar grayscale yang telah di-blur menjadi gambar biner menggunakan cv2.threshold().
    Menggunakan cv2.THRESH_BINARY dengan nilai ambang (threshold) yang dapat dikonfigurasi (default 127).
    """
    t_val = max(0, min(255, int(thresh_value)))
    _, binary_img = cv2.threshold(blurred_gray_image, t_val, 255, cv2.THRESH_BINARY)
    return binary_img


# --- 4.5 Teknik 5: Canny Edge Detection ---
def process_canny(blurred_gray_image, lower_thresh=50, upper_thresh=150):
    """
    Mendeteksi tepi objek menggunakan algoritma Canny (cv2.Canny).
    Diterapkan pada gambar grayscale yang telah dihaluskan (Gaussian Blur).
    """
    low = max(0, min(255, int(lower_thresh)))
    high = max(0, min(255, int(upper_thresh)))
    if low >= high:
        low = max(0, high - 50)
    return cv2.Canny(blurred_gray_image, low, high)


# --- 4.6 Teknik 6: Contour Detection ---
def detect_contours(binary_image, canny_image=None, min_area=300):
    """
    Mendeteksi kontur menggunakan cv2.findContours() dengan metode cv2.RETR_EXTERNAL
    dan cv2.CHAIN_APPROX_SIMPLE.
    Menyaring (filter) kontur berukuran kecil berdasarkan luas minimum (min_area) untuk mengurangi noise.
    Juga menghasilkan visualisasi kontur pada latar belakang hitam untuk disimpan di folder 'contours'.
    """
    work_binary = binary_image.copy()
    h, w = work_binary.shape[:2]
    total_area = h * w
    white_ratio = np.count_nonzero(work_binary) / float(total_area)

    # Jika latar belakang dominan putih (>65% piksel putih), kita inversi salinan kerja
    # agar cv2.RETR_EXTERNAL mendeteksi kontur objek di dalam gambar, bukan bingkai luar gambar.
    if white_ratio > 0.65:
        work_binary = cv2.bitwise_not(work_binary)

    contours_data = cv2.findContours(work_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_contours = contours_data[0] if len(contours_data) == 2 else contours_data[1]

    qualifying_contours = []
    for cnt in raw_contours:
        area = cv2.contourArea(cnt)
        if area >= min_area and area < (0.96 * total_area):
            qualifying_contours.append(cnt)

    # Cadangan menggunakan tepi Canny jika threshold biner tidak menghasilkan kontur yang memenuhi syarat
    if len(qualifying_contours) == 0 and canny_image is not None:
        kernel = np.ones((3, 3), np.uint8)
        closed_edges = cv2.dilate(canny_image, kernel, iterations=1)
        contours_data_fallback = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_fallback = contours_data_fallback[0] if len(contours_data_fallback) == 2 else contours_data_fallback[1]
        for cnt in raw_fallback:
            area = cv2.contourArea(cnt)
            if area >= min_area and area < (0.96 * total_area):
                qualifying_contours.append(cnt)

    # Urutkan kontur dari atas-ke-bawah dan kiri-ke-kanan agar penomoran Object 1, Object 2 rapi
    if len(qualifying_contours) > 0:
        qualifying_contours = sorted(
            qualifying_contours,
            key=lambda c: (cv2.boundingRect(c)[1] // 80, cv2.boundingRect(c)[0])
        )

    # Buat visualisasi kontur di atas kanvas hitam untuk folder 'contours/'
    contour_visualization = np.zeros((h, w, 3), dtype=np.uint8)
    if len(qualifying_contours) > 0:
        cv2.drawContours(contour_visualization, qualifying_contours, -1, (0, 255, 255), 2)

    cv2.putText(
        contour_visualization,
        f"Detected Contours: {len(qualifying_contours)} (Min Area: {min_area}px)",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (200, 200, 200),
        2,
        cv2.LINE_AA
    )

    return qualifying_contours, contour_visualization


# --- 4.7 Teknik 7: Draw Contours ---
def draw_contours(original_image, contours):
    """
    Menggambar kontur yang terdeteksi di atas salinan (copy) gambar asli menggunakan cv2.drawContours().
    Gambar asli tidak dimodifikasi.
    """
    canvas = original_image.copy()
    if contours and len(contours) > 0:
        cv2.drawContours(canvas, contours, -1, (0, 255, 0), 2)
    return canvas


# --- 4.8 Teknik 8: Bounding Box ---
def draw_bounding_boxes(original_image, contours):
    """
    Menghitung kotak pembatas (bounding rectangle) menggunakan cv2.boundingRect()
    dan menggambarnya di atas salinan gambar asli menggunakan cv2.rectangle().
    Catatan: Bounding box berbasis kontur hanya melokalisasi wilayah/region gambar,
    bukan mengenali kategori semantik objek.
    """
    canvas = original_image.copy()
    bounding_boxes = []
    if contours:
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            bounding_boxes.append((x, y, w, h))
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 140, 0), 2)
    return canvas, bounding_boxes


# --- 4.9 Teknik 9: Text Label ---
def draw_text_labels(original_image, contours):
    """
    Memberikan anotasi label teks (seperti 'Object 1 (WxH)') pada setiap region yang terdeteksi
    menggunakan cv2.putText() di atas salinan gambar asli.
    """
    canvas = original_image.copy()
    if contours:
        img_h, img_w = canvas.shape[:2]
        for idx, cnt in enumerate(contours, start=1):
            x, y, w, h = cv2.boundingRect(cnt)
            # Gambar bounding box sebagai referensi visual label
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 200, 255), 2)

            label_text = f"Object {idx} ({w}x{h})"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

            # Pastikan posisi teks tidak keluar dari batas atas atau kanan gambar
            text_x = max(2, min(x, img_w - text_w - 4))
            text_y = y - 8 if (y - text_h - 10) > 0 else (y + text_h + 16)

            # Gambar latar belakang kecil di bawah teks agar selalu mudah dibaca
            bg_top_left = (text_x - 2, text_y - text_h - 4)
            bg_bottom_right = (text_x + text_w + 4, text_y + baseline)
            cv2.rectangle(canvas, bg_top_left, bg_bottom_right, (20, 20, 20), -1)

            # Tulis teks menggunakan cv2.putText()
            cv2.putText(
                canvas,
                label_text,
                (text_x, text_y),
                font,
                font_scale,
                (0, 255, 255),
                thickness,
                cv2.LINE_AA
            )
    return canvas


def save_results(results_dict, output_dirs, base_filename, ext):
    """
    Menyimpan kesembilan hasil pemrosesan gambar ke masing-masing subfolder output
    dengan penamaan file yang konsisten berdasarkan nama gambar asli.
    Contoh: apple_gray.jpg, apple_resized.jpg, dst.
    """
    saved_paths = {}
    for key, (_, suffix) in OUTPUT_SUBFOLDERS.items():
        if key not in results_dict or results_dict[key] is None:
            return False, f"Hasil untuk teknik '{key}' kosong / tidak ditemukan.", saved_paths

        out_filename = f"{base_filename}{suffix}{ext}"
        out_filepath = os.path.join(output_dirs[key], out_filename)
        ok, err_msg = save_image_unicode(out_filepath, results_dict[key])
        if not ok:
            return False, err_msg, saved_paths
        saved_paths[key] = out_filepath

    return True, None, saved_paths


def process_single_image(filepath, output_dirs, config):
    """
    Memproses satu gambar secara mandiri (independen) melalui seluruh 9 tahapan wajib,
    memanfaatkan kembali hasil antara (intermediate results) secara logis,
    dan menyimpan hasilnya ke folder output.
    """
    # 1. Baca gambar asli
    original_img, load_err = load_image(filepath)
    if original_img is None:
        return False, load_err, None

    try:
        filename = os.path.basename(filepath)
        base_name, ext = os.path.splitext(filename)
        if ext.lower() not in SUPPORTED_EXTENSIONS:
            ext = ".jpg"

        # 2. Urutan Pemrosesan (Pipeline Computer Vision):
        # 4.1 Grayscale dari gambar asli
        gray_img = process_grayscale(original_img)

        # 4.2 Resize dengan mempertahankan aspect ratio
        resized_img = process_resize(original_img, target_width=config.get("resize_width", 600))

        # 4.3 Gaussian Blur (versi gambar asli untuk output, dan versi grayscale blur untuk tahapan berikutnya)
        blur_kernel = config.get("blur_kernel", 5)
        gaussian_blur_img = process_gaussian_blur(original_img, kernel_size=blur_kernel)
        blurred_gray = process_gaussian_blur(gray_img, kernel_size=blur_kernel)

        # 4.4 Thresholding (menggunakan urutan: Grayscale -> Gaussian Blur -> Thresholding)
        thresh_val = config.get("threshold_val", 127)
        threshold_img = process_thresholding(blurred_gray, thresh_value=thresh_val)

        # 4.5 Canny Edge Detection (menggunakan Blurred Grayscale)
        canny_low = config.get("canny_low", 50)
        canny_high = config.get("canny_high", 150)
        canny_img = process_canny(blurred_gray, lower_thresh=canny_low, upper_thresh=canny_high)

        # 4.6 Contour Detection (menggunakan gambar biner hasil thresholding)
        min_area = config.get("min_contour_area", 300)
        contours, contours_vis_img = detect_contours(threshold_img, canny_image=canny_img, min_area=min_area)

        # 4.7 Draw Contours pada salinan gambar asli
        draw_contours_img = draw_contours(original_img, contours)

        # 4.8 Bounding Box pada salinan gambar asli
        bounding_box_img, bboxes = draw_bounding_boxes(original_img, contours)

        # 4.9 Text Label pada salinan gambar asli
        text_label_img = draw_text_labels(original_img, contours)

        results = {
            "grayscale": gray_img,
            "resized": resized_img,
            "gaussian_blur": gaussian_blur_img,
            "thresholding": threshold_img,
            "canny": canny_img,
            "contours": contours_vis_img,
            "draw_contours": draw_contours_img,
            "bounding_box": bounding_box_img,
            "text_label": text_label_img,
        }

        # 3. Simpan kesembilan hasil ke folder masing-masing
        save_ok, save_err, saved_paths = save_results(results, output_dirs, base_name, ext)
        if not save_ok:
            return False, save_err, None

        info = {
            "filename": filename,
            "original_path": filepath,
            "contours_count": len(contours),
            "saved_paths": saved_paths,
        }
        return True, None, info

    except Exception as e:
        return False, f"Kesalahan pemrosesan internal: {str(e)}", None


def process_batch(image_paths, base_output_dir, config, progress_callback=None):
    """
    Memproses kumpulan gambar (batch processing) dalam satu operasi.
    Jika satu gambar gagal, program mencatat alasan kegagalannya dan lanjut memproses gambar berikutnya.
    """
    root_out, output_dirs = create_output_directories(base_output_dir)

    total_found = len(image_paths)
    success_list = []
    failed_list = []  # List berisi tuple (nama_file, alasan_gagal)

    for idx, img_path in enumerate(image_paths, start=1):
        fname = os.path.basename(img_path)
        if progress_callback:
            progress_callback("progress", idx, total_found, fname)

        ok, err_reason, info = process_single_image(img_path, output_dirs, config)
        if ok:
            success_list.append(info)
        else:
            failed_list.append((fname, err_reason))

    summary = {
        "root_output_dir": root_out,
        "output_dirs": output_dirs,
        "total_found": total_found,
        "success_count": len(success_list),
        "failed_count": len(failed_list),
        "success_items": success_list,
        "failed_items": failed_list,
    }

    if progress_callback:
        progress_callback("done", total_found, total_found, summary)

    return summary


# ==============================================================================
# BAGIAN 2: ANTARMUKA PENGGUNA GRAFIS (TKINTER DESKTOP GUI)
# ==============================================================================

class BatchImageProcessorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Batch Image Processing & Contour Detection Desktop Application (OpenCV)")
        self.root.geometry("1120x780")
        self.root.minsize(980, 680)

        # Variabel state aplikasi
        self.input_folder_var = tk.StringVar(value="Belum ada folder input yang dipilih.")
        self.output_folder_var = tk.StringVar(value="Belum ada folder output yang dipilih.")
        self.images_count_var = tk.StringVar(value="Supported Images Found: 0")
        self.status_var = tk.StringVar(value="Status: Ready. Silakan pilih Input Folder dan Output Folder.")
        self.summary_var = tk.StringVar(value="Total Found: 0   |   Successfully Processed: 0   |   Failed: 0")

        # Parameter Konfigurasi Pemrosesan (Configurable Settings)
        self.resize_width_var = tk.IntVar(value=600)
        self.blur_kernel_var = tk.IntVar(value=5)
        self.threshold_var = tk.IntVar(value=127)
        self.canny_low_var = tk.IntVar(value=50)
        self.canny_high_var = tk.IntVar(value=150)
        self.min_area_var = tk.IntVar(value=300)

        self.raw_input_dir = ""
        self.raw_output_dir = ""
        self.detected_image_paths = []
        self.processed_items_map = {}  # filename -> info dictionary
        self.last_root_output_dir = ""
        self.is_processing = False

        # Queue untuk komunikasi aman antar worker thread dan main GUI thread
        self.msg_queue = queue.Queue()
        self.preview_photo_orig = None
        self.preview_photo_proc = None

        self._build_gui()
        self._poll_queue()

    def _build_gui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # Header Judul Aplikasi
        header_frame = tk.Frame(self.root, bg="#1e293b", padx=16, pady=10)
        header_frame.pack(fill="x")
        tk.Label(
            header_frame,
            text="Batch Image Processing & Contour Detection Desktop Application",
            font=("Segoe UI", 14, "bold"),
            fg="#f8fafc",
            bg="#1e293b"
        ).pack(anchor="w")
        tk.Label(
            header_frame,
            text="Computer Vision Midterm Examination Project — Python 3, OpenCV, NumPy & Tkinter (9 Mandatory Techniques)",
            font=("Segoe UI", 9),
            fg="#cbd5e1",
            bg="#1e293b"
        ).pack(anchor="w")

        # Kontainer Utama (2 Kolom: Kiri Kontrol & Status, Kanan Preview & Log)
        main_pane = ttk.Frame(self.root, padding=12)
        main_pane.pack(fill="both", expand=True)
        main_pane.columnconfigure(0, weight=5)
        main_pane.columnconfigure(1, weight=6)
        main_pane.rowconfigure(0, weight=1)

        left_col = ttk.Frame(main_pane)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        right_col = ttk.Frame(main_pane)
        right_col.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        # ------------------------------------------------------------------
        # 1. INPUT SECTION
        # ------------------------------------------------------------------
        input_group = ttk.LabelFrame(left_col, text=" 1. Input Section ", padding=10)
        input_group.pack(fill="x", pady=(0, 8))

        btn_in_row = ttk.Frame(input_group)
        btn_in_row.pack(fill="x")
        self.btn_select_input = ttk.Button(
            btn_in_row, text="Select Input Folder", command=self.on_select_input_folder
        )
        self.btn_select_input.pack(side="left")

        ttk.Label(
            btn_in_row, textvariable=self.images_count_var, font=("Segoe UI", 9, "bold"), foreground="#0f766e"
        ).pack(side="right")

        self.ent_input = ttk.Entry(input_group, textvariable=self.input_folder_var, state="readonly")
        self.ent_input.pack(fill="x", pady=(6, 2))
        ttk.Label(
            input_group,
            text="Supported formats: .JPG, .JPEG, .PNG, .BMP",
            font=("Segoe UI", 8),
            foreground="#64748b"
        ).pack(anchor="w")

        # ------------------------------------------------------------------
        # 2. OUTPUT SECTION
        # ------------------------------------------------------------------
        output_group = ttk.LabelFrame(left_col, text=" 2. Output Section ", padding=10)
        output_group.pack(fill="x", pady=(0, 8))

        self.btn_select_output = ttk.Button(
            output_group, text="Select Output Folder", command=self.on_select_output_folder
        )
        self.btn_select_output.pack(anchor="w")

        self.ent_output = ttk.Entry(output_group, textvariable=self.output_folder_var, state="readonly")
        self.ent_output.pack(fill="x", pady=(6, 2))
        ttk.Label(
            output_group,
            text="Automatically creates output_images/ with 9 technique subfolders.",
            font=("Segoe UI", 8),
            foreground="#64748b"
        ).pack(anchor="w")

        # ------------------------------------------------------------------
        # 3. CONFIGURABLE PARAMETERS SECTION
        # ------------------------------------------------------------------
        param_group = ttk.LabelFrame(left_col, text=" 3. Configurable Processing Parameters ", padding=10)
        param_group.pack(fill="x", pady=(0, 8))
        for c in range(4):
            param_group.columnconfigure(c, weight=1)

        ttk.Label(param_group, text="Resize Width (px):").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Spinbox(param_group, from_=100, to=2400, increment=50, textvariable=self.resize_width_var, width=8).grid(row=0, column=1, sticky="w", pady=3)

        ttk.Label(param_group, text="Blur Kernel (odd):").grid(row=0, column=2, sticky="w", pady=3)
        ttk.Spinbox(param_group, from_=3, to=21, increment=2, textvariable=self.blur_kernel_var, width=6).grid(row=0, column=3, sticky="w", pady=3)

        ttk.Label(param_group, text="Threshold (0-255):").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Spinbox(param_group, from_=1, to=254, increment=5, textvariable=self.threshold_var, width=8).grid(row=1, column=1, sticky="w", pady=3)

        ttk.Label(param_group, text="Min Contour Area:").grid(row=1, column=2, sticky="w", pady=3)
        ttk.Spinbox(param_group, from_=10, to=10000, increment=50, textvariable=self.min_area_var, width=6).grid(row=1, column=3, sticky="w", pady=3)

        ttk.Label(param_group, text="Canny Low Thresh:").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Spinbox(param_group, from_=10, to=240, increment=10, textvariable=self.canny_low_var, width=8).grid(row=2, column=1, sticky="w", pady=3)

        ttk.Label(param_group, text="Canny High Thresh:").grid(row=2, column=2, sticky="w", pady=3)
        ttk.Spinbox(param_group, from_=20, to=255, increment=10, textvariable=self.canny_high_var, width=6).grid(row=2, column=3, sticky="w", pady=3)

        # Catatan penting sesuai syarat 4.8
        note_lbl = ttk.Label(
            param_group,
            text="Note: Contour-based bounding boxes & labels identify spatial image regions; "
                 "they do not perform semantic object category recognition.",
            font=("Segoe UI", 8, "italic"),
            foreground="#475569",
            wraplength=430
        )
        note_lbl.grid(row=3, column=0, columnspan=4, sticky="w", pady=(6, 0))

        # ------------------------------------------------------------------
        # 4. PROCESSING SECTION
        # ------------------------------------------------------------------
        proc_group = ttk.LabelFrame(left_col, text=" 4. Processing Section ", padding=10)
        proc_group.pack(fill="x", pady=(0, 8))

        btn_proc_row = ttk.Frame(proc_group)
        btn_proc_row.pack(fill="x", pady=(0, 6))

        self.btn_process_all = ttk.Button(
            btn_proc_row,
            text="Process All Images",
            command=self.on_start_processing,
            state="disabled"
        )
        self.btn_process_all.pack(side="left", expand=True, fill="x", padx=(0, 6))

        self.btn_open_output = ttk.Button(
            btn_proc_row,
            text="Open Output Folder",
            command=self.on_open_output_folder,
            state="disabled"
        )
        self.btn_open_output.pack(side="right", expand=True, fill="x")

        self.progress_bar = ttk.Progressbar(proc_group, orient="horizontal", mode="determinate")
        self.progress_bar.pack(fill="x", pady=(4, 4))

        ttk.Label(proc_group, textvariable=self.status_var, font=("Segoe UI", 9), wraplength=440).pack(anchor="w")

        # ------------------------------------------------------------------
        # 5. RESULTS & LOG SECTION
        # ------------------------------------------------------------------
        res_group = ttk.LabelFrame(left_col, text=" 5. Results Summary & Error Log ", padding=10)
        res_group.pack(fill="both", expand=True)

        ttk.Label(
            res_group, textvariable=self.summary_var, font=("Segoe UI", 9, "bold"), foreground="#1e3a8a"
        ).pack(anchor="w", pady=(0, 6))

        log_frame = ttk.Frame(res_group)
        log_frame.pack(fill="both", expand=True)
        self.txt_log = tk.Text(log_frame, height=7, font=("Consolas", 8), state="disabled", bg="#f8fafc")
        scroll_log = ttk.Scrollbar(log_frame, orient="vertical", command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=scroll_log.set)
        self.txt_log.pack(side="left", fill="both", expand=True)
        scroll_log.pack(side="right", fill="y")

        # ------------------------------------------------------------------
        # 6. OPTIONAL PREVIEW PANEL (RIGHT COLUMN)
        # ------------------------------------------------------------------
        preview_group = ttk.LabelFrame(right_col, text=" 6. Interactive Result Preview Panel ", padding=10)
        preview_group.pack(fill="both", expand=True)

        ctrl_row = ttk.Frame(preview_group)
        ctrl_row.pack(fill="x", pady=(0, 8))

        ttk.Label(ctrl_row, text="Select Image:").pack(side="left", padx=(0, 4))
        self.cmb_images = ttk.Combobox(ctrl_row, state="readonly", width=24)
        self.cmb_images.pack(side="left", padx=(0, 12))
        self.cmb_images.bind("<<ComboboxSelected>>", lambda e: self.update_preview())

        ttk.Label(ctrl_row, text="Select Technique:").pack(side="left", padx=(0, 4))
        self.cmb_technique = ttk.Combobox(
            ctrl_row,
            state="readonly",
            width=20,
            values=[
                "grayscale",
                "resized",
                "gaussian_blur",
                "thresholding",
                "canny",
                "contours",
                "draw_contours",
                "bounding_box",
                "text_label",
            ]
        )
        self.cmb_technique.current(7)  # Default: bounding_box
        self.cmb_technique.pack(side="left")
        self.cmb_technique.bind("<<ComboboxSelected>>", lambda e: self.update_preview())

        # Area tampilan 2 gambar (Atas: Original, Bawah: Processed Result)
        canvases_frame = ttk.Frame(preview_group)
        canvases_frame.pack(fill="both", expand=True)
        canvases_frame.rowconfigure(0, weight=1)
        canvases_frame.rowconfigure(1, weight=1)
        canvases_frame.columnconfigure(0, weight=1)

        orig_box = ttk.LabelFrame(canvases_frame, text=" Original Input Image ", padding=4)
        orig_box.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
        self.lbl_preview_orig = tk.Label(
            orig_box, text="Pilih gambar yang telah diproses untuk melihat pratinjau.", bg="#0f172a", fg="#94a3b8"
        )
        self.lbl_preview_orig.pack(fill="both", expand=True)

        proc_box = ttk.LabelFrame(canvases_frame, text=" Generated Technique Output ", padding=4)
        proc_box.grid(row=1, column=0, sticky="nsew")
        self.lbl_preview_proc = tk.Label(
            proc_box, text="Hasil dari 9 teknik akan tampil di sini setelah pemrosesan selesai.", bg="#0f172a", fg="#94a3b8"
        )
        self.lbl_preview_proc.pack(fill="both", expand=True)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close_window)

    # ------------------------------------------------------------------
    # EVENT HANDLERS & VALIDATION
    # ------------------------------------------------------------------
    def log_message(self, msg):
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", msg + "\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    def on_select_input_folder(self):
        if self.is_processing:
            return
        folder = filedialog.askdirectory(title="Select Input Folder Containing Images")
        if not folder:
            return

        norm_folder = os.path.abspath(folder)
        self.raw_input_dir = norm_folder
        self.input_folder_var.set(norm_folder)

        # Deteksi file gambar dengan ekstensi yang didukung (.jpg, .jpeg, .png, .bmp)
        found = []
        try:
            for entry in sorted(os.listdir(norm_folder)):
                full_p = os.path.join(norm_folder, entry)
                if os.path.isfile(full_p) and entry.lower().endswith(SUPPORTED_EXTENSIONS):
                    found.append(full_p)
        except Exception as e:
            messagebox.showerror("Error Reading Folder", f"Tidak dapat membaca folder input:\n{str(e)}")
            found = []

        self.detected_image_paths = found
        self.images_count_var.set(f"Supported Images Found: {len(found)}")
        self.log_message(f"[INPUT] Selected folder: {norm_folder} ({len(found)} supported images found).")

        if len(found) == 0:
            messagebox.showwarning(
                "No Images Found",
                "Folder yang dipilih tidak mengandung file gambar yang didukung (.jpg, .jpeg, .png, .bmp)."
            )

        self._validate_ready_state()

    def on_select_output_folder(self):
        if self.is_processing:
            return
        folder = filedialog.askdirectory(title="Select Output Folder")
        if not folder:
            return

        norm_folder = os.path.abspath(folder)
        self.raw_output_dir = norm_folder
        self.output_folder_var.set(norm_folder)
        self.log_message(f"[OUTPUT] Selected folder: {norm_folder}")
        self._validate_ready_state()

    def _validate_ready_state(self):
        if self.is_processing:
            self.btn_process_all.configure(state="disabled")
            return

        if not self.raw_input_dir or not os.path.isdir(self.raw_input_dir):
            self.btn_process_all.configure(state="disabled")
            return

        if len(self.detected_image_paths) == 0:
            self.btn_process_all.configure(state="disabled")
            self.status_var.set("Status: Folder input tidak memiliki gambar yang didukung.")
            return

        if not self.raw_output_dir or not os.path.isdir(self.raw_output_dir):
            self.btn_process_all.configure(state="disabled")
            self.status_var.set("Status: Silakan pilih Output Folder terlebih dahulu.")
            return

        # Cegah pemilihan direktori yang sama untuk input dan output
        in_abs = os.path.normcase(os.path.abspath(self.raw_input_dir))
        out_abs = os.path.normcase(os.path.abspath(self.raw_output_dir))
        out_sub_abs = os.path.normcase(os.path.abspath(os.path.join(self.raw_output_dir, "output_images")))

        if in_abs == out_abs or in_abs == out_sub_abs:
            self.btn_process_all.configure(state="disabled")
            self.status_var.set("Status: Error - Input dan Output folder tidak boleh sama!")
            messagebox.showerror(
                "Invalid Folder Selection",
                "Folder Input dan Folder Output tidak boleh sama demi melindungi gambar asli Anda.\n"
                "Silakan pilih folder Output yang berbeda."
            )
            return

        self.btn_process_all.configure(state="normal")
        self.status_var.set(f"Status: Siap memproses {len(self.detected_image_paths)} gambar.")

    def _read_validated_config(self):
        try:
            rw = max(50, int(self.resize_width_var.get()))
        except Exception:
            rw = 600
        try:
            bk = max(3, int(self.blur_kernel_var.get()))
            if bk % 2 == 0:
                bk += 1
        except Exception:
            bk = 5
        try:
            tv = max(0, min(255, int(self.threshold_var.get())))
        except Exception:
            tv = 127
        try:
            cl = max(0, min(255, int(self.canny_low_var.get())))
        except Exception:
            cl = 50
        try:
            ch = max(0, min(255, int(self.canny_high_var.get())))
        except Exception:
            ch = 150
        try:
            ma = max(1, int(self.min_area_var.get()))
        except Exception:
            ma = 300

        return {
            "resize_width": rw,
            "blur_kernel": bk,
            "threshold_val": tv,
            "canny_low": cl,
            "canny_high": ch,
            "min_contour_area": ma,
        }

    def on_start_processing(self):
        if self.is_processing:
            return

        self._validate_ready_state()
        if str(self.btn_process_all["state"]) == "disabled":
            return

        config = self._read_validated_config()
        self.is_processing = True
        self.processed_items_map.clear()
        self.cmb_images.set("")
        self.cmb_images["values"] = []

        self.btn_process_all.configure(state="disabled")
        self.btn_select_input.configure(state="disabled")
        self.btn_select_output.configure(state="disabled")
        self.btn_open_output.configure(state="disabled")

        total = len(self.detected_image_paths)
        self.progress_bar["maximum"] = max(1, total)
        self.progress_bar["value"] = 0
        self.log_message("=" * 60)
        self.log_message(f"[START] Memulai batch processing untuk {total} gambar...")

        # Jalankan di background thread agar GUI tetap responsif (tidak freeze)
        worker = threading.Thread(
            target=self._background_batch_worker,
            args=(list(self.detected_image_paths), self.raw_output_dir, config),
            daemon=True
        )
        worker.start()

    def _background_batch_worker(self, image_paths, output_dir, config):
        def callback(event_type, current_idx, total_count, payload):
            self.msg_queue.put((event_type, current_idx, total_count, payload))

        try:
            process_batch(image_paths, output_dir, config, progress_callback=callback)
        except Exception as e:
            self.msg_queue.put(("fatal_error", 0, 0, str(e)))

    def _poll_queue(self):
        try:
            while True:
                event_type, current_idx, total_count, payload = self.msg_queue.get_nowait()
                if event_type == "progress":
                    filename = payload
                    self.progress_bar["value"] = current_idx - 1
                    self.status_var.set(f"Processing ({current_idx}/{total_count}): {filename}")
                elif event_type == "done":
                    summary = payload
                    self._handle_batch_complete(summary)
                elif event_type == "fatal_error":
                    self.is_processing = False
                    self.btn_select_input.configure(state="normal")
                    self.btn_select_output.configure(state="normal")
                    self._validate_ready_state()
                    self.status_var.set(f"Error: {payload}")
                    messagebox.showerror("Batch Processing Error", f"Terjadi kesalahan:\n{payload}")
        except queue.Empty:
            pass
        finally:
            self.root.after(80, self._poll_queue)

    def _handle_batch_complete(self, summary):
        self.is_processing = False
        self.btn_select_input.configure(state="normal")
        self.btn_select_output.configure(state="normal")
        self._validate_ready_state()

        total = summary["total_found"]
        succ = summary["success_count"]
        fail = summary["failed_count"]
        self.last_root_output_dir = summary["root_output_dir"]

        self.progress_bar["value"] = total
        self.summary_var.set(
            f"Total Found: {total}   |   Successfully Processed: {succ}   |   Failed: {fail}"
        )
        self.status_var.set(f"Completed! {succ} berhasil diproses, {fail} gagal. Output: {self.last_root_output_dir}")

        if os.path.isdir(self.last_root_output_dir):
            self.btn_open_output.configure(state="normal")

        for item in summary["success_items"]:
            fname = item["filename"]
            self.processed_items_map[fname] = item
            self.log_message(f"  [OK] {fname} -> 9 outputs saved ({item['contours_count']} qualifying contours).")

        for fname, reason in summary["failed_items"]:
            self.log_message(f"  [FAILED] {fname} -> Reason: {reason}")

        self.log_message(f"[SUMMARY] Total: {total} | Success: {succ} | Failed: {fail}")

        # Perbarui daftar gambar pada panel Preview
        success_filenames = [item["filename"] for item in summary["success_items"]]
        self.cmb_images["values"] = success_filenames
        if len(success_filenames) > 0:
            self.cmb_images.current(0)
            self.update_preview()

        if fail == 0:
            messagebox.showinfo(
                "Batch Processing Complete",
                f"Pemrosesan selesai dengan sukses!\n\n"
                f"Total Gambar Ditemukan : {total}\n"
                f"Berhasil Diproses      : {succ}\n"
                f"Gagal                  : {fail}\n\n"
                f"Semua 9 folder teknik telah disimpan di:\n{self.last_root_output_dir}"
            )
        else:
            failed_details = "\n".join([f"- {fn}: {rs}" for fn, rs in summary["failed_items"][:10]])
            messagebox.showwarning(
                "Batch Processing Completed with Warnings",
                f"Pemrosesan selesai, namun beberapa file gagal diproses.\n\n"
                f"Total Gambar Ditemukan : {total}\n"
                f"Berhasil Diproses      : {succ}\n"
                f"Gagal                  : {fail}\n\n"
                f"Daftar File Gagal:\n{failed_details}"
            )

    def update_preview(self):
        selected_file = self.cmb_images.get()
        selected_tech = self.cmb_technique.get()
        if not selected_file or selected_file not in self.processed_items_map:
            return

        item = self.processed_items_map[selected_file]
        orig_path = item["original_path"]
        proc_path = item["saved_paths"].get(selected_tech)

        self.preview_photo_orig = self._load_tk_thumbnail(orig_path, max_w=460, max_h=240)
        if self.preview_photo_orig:
            self.lbl_preview_orig.configure(image=self.preview_photo_orig, text="")
        else:
            self.lbl_preview_orig.configure(image="", text="Gagal memuat pratinjau gambar asli.")

        if proc_path and os.path.exists(proc_path):
            self.preview_photo_proc = self._load_tk_thumbnail(proc_path, max_w=460, max_h=240)
            if self.preview_photo_proc:
                self.lbl_preview_proc.configure(image=self.preview_photo_proc, text="")
            else:
                self.lbl_preview_proc.configure(image="", text="Gagal memuat pratinjau hasil.")

    def _load_tk_thumbnail(self, filepath, max_w=460, max_h=240):
        try:
            pil_img = Image.open(filepath)
            pil_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(pil_img)
        except Exception:
            return None

    def on_open_output_folder(self):
        target_dir = self.last_root_output_dir or self.raw_output_dir
        if not target_dir or not os.path.isdir(target_dir):
            messagebox.showwarning("Folder Not Found", "Folder output belum tersedia.")
            return

        try:
            if sys.platform.startswith("win"):
                os.startfile(target_dir)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", target_dir])
            else:
                subprocess.Popen(["xdg-open", target_dir])
        except Exception as e:
            messagebox.showinfo("Output Folder Location", f"Folder output berada di:\n{target_dir}\n\n({str(e)})")

    def on_close_window(self):
        if self.is_processing:
            if not messagebox.askyesno(
                "Confirm Exit",
                "Pemrosesan gambar sedang berjalan. Apakah Anda yakin ingin menutup aplikasi?"
            ):
                return
        self.root.destroy()


def main():
    """Fungsi utama untuk menjalankan aplikasi desktop Tkinter."""
    root = tk.Tk()
    app = BatchImageProcessorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
