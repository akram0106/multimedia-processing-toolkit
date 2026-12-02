# Multimedia Lab / Toolkit

Desktop workbench for text, image, audio and video processing. Python, Tkinter/ttk, Matplotlib, NumPy, SciPy, OpenCV, Pillow, scikit-image and optional PyAudio. Source includes Huffman and run-length coding, DCT/IDCT compression, histogram equalization, Sobel and Canny edges, FFT, ADPCM, echo, flanger, tremolo and Harris/optical-flow video analysis. The report groups these as 11 algorithm entries. High breadth with custom orchestration and library-backed operations.

## Academic context and attribution

Individual submission. Install a Python distribution with Tk. PyAudio is optional for playback. Huffman and RLE implement coding logic directly; Fourier and cosine transforms use SciPy.

## Run

From this directory, install dependencies with `python -m pip install -r requirements.txt` in a virtual environment.

Entry point: `python multimedia_app.py`.

## Course evidence and limitations

Report gives illustrative ranges of 1.5–4× Huffman and 10–50× DCT at its stated quality setting, and PSNR above 30 dB for most tested images. Input corpus and measurement protocol are insufficiently documented for a CV claim. Verify whether ratios are estimates or measured encoded sizes.

## Local preparation

Python sources parsed; application execution pending. Course measurements have not been reproduced here.

Selected files: `multimedia_app.py`.

Open a local grayscale image in the Image tab or try AAABBC in the text coding tab.

Local smoke check: Failed: ModuleNotFoundError: No module named 'cv2'.
