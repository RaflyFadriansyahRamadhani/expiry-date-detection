# Expiry Date Detection

Reading the printed expiry date off a photo of a product package. The photo goes through a
detector that finds the date region, then through a bank of thirteen image-processing
variants that are OCR'd one by one, because printed dates are usually dot-matrix, low
contrast, glossy, or printed on a curved can.

This is a research notebook, not an application. It runs in Google Colab.

## How it works

1. **Detection.** The image is sent to a Roboflow serverless workflow (object detection)
   that returns a bounding box around the printed expiry date.
2. **Crop.** The box is widened by 30 px on each side and by half its height above and
   below, padded with white, and normalised to roughly 800 px wide (upscaled or
   downscaled depending on the crop).
3. **Thirteen preprocessing variants.** Each is OCR'd separately:
   CLAHE contrast + Otsu, erode (merges dot-matrix), Gaussian blur (micro-dot noise), LAB
   channel adaptive threshold (glossy backgrounds), horizontal smear, morphological
   opening, Laplacian sharpening, median-blur smoothing (metal cans), tophat extraction,
   adaptive-mean row slicing on the lower 55% of the crop, horizontal closing, and unsharp
   masking.
4. **OCR.** EasyOCR, English + Indonesian, GPU, restricted character set.
5. **Parsing.** The text is cleaned with regexes (times and `EXP:` prefixes removed, I/l
   noise dropped), then scanned for a month name in Indonesian or English, allowing
   Levenshtein distance up to 2 so OCR typos still match (`MEI`, `AGS`, `OKT`, `DES`).
   Two-digit years are pushed into 20xx inside a sane window, with a digit-confusion map
   for 1/7, 2/7, 5/2 and 8/0. Numeric patterns (`dd/mm/yy`, packed six digits, `mm/yy`) are
   tried as well, and the latest plausible date wins.
6. **Verdict.** Compared with today's date: `EXPIRED`, `SEGERA KEDALUWARSA` (expires within
   five days), or `AMAN`.
7. **Output.** One row per image appended to `hasil_pengujian.csv` (file, detection
   confidence, raw OCR text, cleaned text, final date, status, seconds), plus per-stage
   debug images and text logs under `hasil_bridged/tahap_1` to `tahap_13`.

## Running it

Open the notebook in Colab, then provide the Roboflow credentials. The API key is **not**
in the notebook:

```python
from google.colab import userdata
import os
os.environ["ROBOFLOW_API_KEY"] = userdata.get("ROBOFLOW_API_KEY")
```

Or set the environment variables listed in `.env.example` before starting the session.
Then run the cells in order: install, config, the pipeline function, and the batch cell that
processes every image in `/content/pengujian`.

## Results and limits

The saved runs in the notebook read real packages correctly, for example `31 JUL 2026`
(EXPIRED), `16 APR 2027`, `18-05-2027`, `06-05-2027` and `02-02-2027`.

It also fails in ways worth knowing about:

- One image was parsed as `01-05-2027` from the text `18.05-2027`, which is the wrong date.
- One image in the batch ended as `FAILED_TO_PARSE` after all thirteen variants.
- Processing one image took 24 s and 78 s in the saved runs, because the thirteen variants
  run one after another.
- There is no evaluation set and no accuracy figure. The notebook reports per-image results,
  not a measured success rate.
- It depends on the Roboflow hosted API for the detection step.

## Sample images

`samples/` holds six photos from the dataset behind this project, so the kind of input the
pipeline expects is visible without opening Roboflow: close-ups of the printed date on cans
and packaging, most of them dot-matrix on metal or curved surfaces.

They come from the Roboflow project **Expiry Date Detection 2 (data Primer)** in the
workspace `rafly-fadriansyah-ramadhani-fadri`, published at
<https://universe.roboflow.com/rafly-fadriansyah-ramadhani-fadri/expiry-date-detection-2-data-primer>
under CC BY 4.0. The copies here are resized to 1600 px on the long side and have their
EXIF metadata (including location) removed; nothing else was changed.

## Files

```
expiry_date_detection.ipynb   the notebook
requirements.txt              Python packages
.env.example                  environment variables it reads
samples/                      six sample photos from the dataset
```

## Requirements

Python packages are listed in `requirements.txt`. EasyOCR needs a GPU for reasonable speed;
the notebook enables it with `gpu=True`.
