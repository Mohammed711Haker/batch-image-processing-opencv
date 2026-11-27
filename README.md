# Batch Image Processing and Contour Detection Desktop Application Using Python and OpenCV

## 1. Project Overview
This desktop application was developed for the **Computer Vision Midterm Examination Project**. It extends single-image processing into a complete, beginner-friendly **batch image processing desktop application** built with **Python 3, OpenCV (`cv2`), NumPy, Pillow (`PIL`), and Tkinter**.

Users can select an input folder containing multiple images (`.jpg`, `.jpeg`, `.png`, `.bmp`), configure processing parameters, run all **9 mandatory Computer Vision techniques** across the entire batch in a responsive background thread, inspect the results in an interactive preview panel, and find all generated images neatly organized in 9 subfolders inside `output_images/`.

---

## 2. Included Files & Folders in This Project Package
```text
batch-image-processing-opencv/
├── main.py                      # Main Python source code (Modular CV pipeline + Tkinter GUI)
├── requirements.txt             # External Python package dependencies
├── README.md                    # Complete project documentation & usage guide
├── sample_input_images/         # Ready-to-use sample images in JPG, JPEG, PNG, and BMP formats
│   ├── apple_and_shapes.jpg
│   ├── bottle_and_phone.png
│   ├── hardware_parts.jpeg
│   └── industrial_blocks.bmp
└── sample_output/               # Pre-generated sample output demonstrating all 9 techniques
    └── output_images/
        ├── grayscale/
        ├── resized/
        ├── gaussian_blur/
        ├── thresholding/
        ├── canny/
        ├── contours/
        ├── draw_contours/
        ├── bounding_box/
        └── text_label/
```

---

## 3. Installation Instructions

### Prerequisites
- **Python 3.8 or newer** installed on your computer (Windows, macOS, or Linux).
- Make sure `tkinter` is included with your Python installation (it is installed by default with standard Python installers on Windows and macOS).

### Step-by-Step Installation
1. Clone the repository (or download it as a ZIP) and open the folder.
2. Open **Command Prompt (CMD)**, **PowerShell**, or **Terminal** inside the extracted folder.
3. Install the required dependencies using `pip`:
   ```bash
   pip install -r requirements.txt
   ```

---

## 4. How to Run the Application & Select Folders

1. Start the desktop application by running:
   ```bash
   python main.py
   ```
2. **Select Input Folder:**
   - Click the **"Select Input Folder"** button in Section 1.
   - Choose a folder containing images (for example, select the included `sample_input_images` folder).
   - The application automatically scans for `.jpg`, `.jpeg`, `.png`, and `.bmp` files and displays the exact count (`Supported Images Found: 4`).
3. **Select Output Folder:**
   - Click the **"Select Output Folder"** button in Section 2.
   - Choose a destination folder (must be different from the Input Folder so original images are never overwritten).
4. **Configure Parameters (Optional):**
   - Adjust **Resize Width** (default `600` px), **Blur Kernel** (default `5`), **Threshold** (default `127`), **Min Contour Area** (default `300` px), or **Canny Low/High Thresholds** (`50` / `150`).
5. **Process All Images:**
   - Click **"Process All Images"**.
   - The progress bar and status label update in real time while a background worker thread processes every image.
6. **View Results & Preview:**
   - Once complete, a summary dialog shows total found, succeeded, and failed images.
   - Use the **Interactive Result Preview Panel** on the right side of the window to select any processed image and switch between all 9 techniques.
   - Click **"Open Output Folder"** to view the saved files in your system file explorer.

---

## 5. Explanation of the 9 Mandatory Computer Vision Techniques

Every successfully loaded image is processed through these 9 modular functions in `main.py`:

1. **Grayscale (`process_grayscale`)**
   - Uses `cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)` to convert the 3-channel BGR color image into a single-channel grayscale intensity image (`0–255`).
   - Saved in: `output_images/grayscale/<name>_gray.<ext>`
2. **Resize (`process_resize`)**
   - Uses `cv2.resize()` to scale the image to a configurable target width (default `600` px) while calculating the target height proportionally (`target_height = round(target_width * (orig_h / orig_w))`) so the original aspect ratio is strictly preserved.
   - Saved in: `output_images/resized/<name>_resized.<ext>`
3. **Gaussian Blur (`process_gaussian_blur`)**
   - Uses `cv2.GaussianBlur(image, (k, k), 0)` with a configurable odd kernel size (default `(5, 5)`) to smooth high-frequency pixel noise before segmentation and edge detection.
   - Saved in: `output_images/gaussian_blur/<name>_blur.<ext>`
4. **Thresholding (`process_thresholding`)**
   - Follows the preprocessing sequence **Grayscale -> Gaussian Blur -> Thresholding**.
   - Uses `cv2.threshold(blurred_gray, thresh_val, 255, cv2.THRESH_BINARY)` (default threshold `127`) to separate foreground pixels from the background into a binary image.
   - Saved in: `output_images/thresholding/<name>_threshold.<ext>`
5. **Canny Edge Detection (`process_canny`)**
   - Applies `cv2.Canny(blurred_gray, lower_thresh, upper_thresh)` (defaults `50` and `150`) to extract sharp structural edges from the smoothed grayscale image.
   - Saved in: `output_images/canny/<name>_canny.<ext>`
6. **Contour Detection (`detect_contours`)**
   - Uses `cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` to retrieve external object boundaries.
   - Filters out small noise contours using `cv2.contourArea(cnt) >= min_area` (default `300` px) and renders a clean visualization of detected contours on a black canvas.
   - Saved in: `output_images/contours/<name>_contours.<ext>`
7. **Draw Contours (`draw_contours`)**
   - Draws all qualifying contours in bright green (`(0, 255, 0)`) on a `.copy()` of the original image using `cv2.drawContours()`.
   - Saved in: `output_images/draw_contours/<name>_draw_contours.<ext>`
8. **Bounding Box (`draw_bounding_boxes`)**
   - Computes upright bounding rectangles `[x, y, w, h]` for each qualifying contour via `cv2.boundingRect()` and draws rectangles on a `.copy()` of the original image using `cv2.rectangle()`.
   - **Important Academic Note:** Contour-based bounding boxes localize spatial regions of interest based on pixel intensity boundaries; they do not recognize the semantic category of an object.
   - Saved in: `output_images/bounding_box/<name>_bounding_box.<ext>`
9. **Text Label (`draw_text_labels`)**
   - Annotates each detected region on a `.copy()` of the original image using `cv2.putText()` with sequential labels and dimensions (`Object 1 (WxH)`, `Object 2 (WxH)`, etc.), ensuring text stays within image bounds.
   - Saved in: `output_images/text_label/<name>_label.<ext>`

---

## 6. Output Folder Structure & Naming Convention

Inside the selected output directory, the program automatically creates `output_images/` and the 9 required subfolders:

```text
output_images/
├── grayscale/        -> apple_and_shapes_gray.jpg
├── resized/          -> apple_and_shapes_resized.jpg
├── gaussian_blur/    -> apple_and_shapes_blur.jpg
├── thresholding/     -> apple_and_shapes_threshold.jpg
├── canny/            -> apple_and_shapes_canny.jpg
├── contours/         -> apple_and_shapes_contours.jpg
├── draw_contours/    -> apple_and_shapes_draw_contours.jpg
├── bounding_box/     -> apple_and_shapes_bounding_box.jpg
└── text_label/       -> apple_and_shapes_label.jpg
```

---

## 7. Troubleshooting Common Errors

- **1. "Process All Images" button is disabled (grayed out):**
  - Ensure you have selected **both** a valid Input Folder (containing at least one `.jpg`, `.jpeg`, `.png`, or `.bmp` image) and a valid Output Folder, and that the two folders are **not the same directory**.
- **2. `ModuleNotFoundError: No module named 'cv2'` or `'PIL'`:**
  - Run `pip install -r requirements.txt` in the same Python environment used to run `main.py`.
- **3. Corrupted or unreadable image file in the input folder:**
  - The application automatically catches the error for that specific file, logs the exact reason in the **Results Summary & Error Log** panel, and continues processing all remaining images in the batch without crashing.
- **4. Too many small boxes or no contours detected on custom photos:**
  - Increase **Min Contour Area** (e.g., to `500` or `1000`) to ignore small background texture noise, or adjust the **Threshold (0–255)** value to match the lighting contrast of your photo.
