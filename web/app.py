"""Sol menülü arayüz. Hesap src içindeki OpenCV ve elle yazılan fonksiyonlardadır."""

import base64
import sys
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, redirect, render_template, request, url_for

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import filters_manual
import images
from compare import run_pair

app = Flask(__name__)
UPLOAD = ROOT / "data" / "upload.png"
MAX_SIDE = 480
KERNELS = (3, 5, 7)

TOPICS = {
    "box": {
        "title": "Box filtre",
        "lead": "Pencerenin aritmetik ortalaması. Keskin kenarı ve ince gürültüyü birlikte yumuşatır.",
        "sample": "gauss",
    },
    "gauss": {
        "title": "Gauss filtre",
        "lead": "Merkeze yakın piksellere daha çok ağırlık verir. Sigma 0, OpenCV'nin kendi katsayısını seçer.",
        "sample": "gauss",
    },
    "median": {
        "title": "Median filtre",
        "lead": "Pencerenin ortancasını yazar. Tuz-biber gürültüsünü kenarı dağıtmadan temizler.",
        "sample": "salt",
    },
    "kiyas": {
        "title": "Kıyas",
        "lead": "Aynı görüntüde üç filtrenin OpenCV ve manuel sonuçları.",
        "sample": "salt",
    },
}

FILTERS = ("box", "gauss", "median")
SAMPLES = images.save_samples(ROOT / "data")


def limit_size(image):
    height, width = image.shape[:2]
    scale = MAX_SIDE / max(height, width)
    if scale >= 1:
        return image
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def read_upload(storage):
    raw = storage.read()
    if not raw:
        raise ValueError("Dosya boş.")
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("Dosya 8 MB sınırını aşıyor.")
    array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Görüntü okunamadı.")
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.dtype != np.uint8:
        raise ValueError("Yalnızca 8 bit görüntü kullanılabilir.")
    image = limit_size(image)
    UPLOAD.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(UPLOAD), image)
    return image


def load_image(sample):
    if sample == "upload":
        if not UPLOAD.exists():
            raise ValueError("Önce bir görüntü yükleyin.")
        image = cv2.imread(str(UPLOAD), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("Yüklenen görüntü okunamadı.")
        if image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return limit_size(image)
    if sample not in SAMPLES:
        raise ValueError("Görüntü seçimi geçersiz.")
    return SAMPLES[sample]


def png_data(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG yazılamadı.")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def format_metric(score):
    psnr = "sonsuz" if score["psnr"] == float("inf") else f"{score['psnr']:.2f}"
    return {
        "MAE": f"{score['mae']:.3f}",
        "MSE": f"{score['mse']:.3f}",
        "PSNR": psnr,
        "Maks. fark": str(score["max_abs"]),
    }


def method_line(name, ksize, sigma):
    if name == "box":
        weight = f"{1 / ksize:.4f}"
        return (
            f"OpenCV: cv2.blur · Manuel: her eksende {ksize} ağırlık {weight}, "
            "sınır yansıtma 101, yuvarlama cvRound"
        )
    if name == "gauss":
        fixed = filters_manual.fixed_gaussian_kernel(ksize, sigma)
        coeffs = ", ".join(str(int(value)) for value in fixed)
        sigma_text = "otomatik" if sigma == 0 else f"{sigma:g}"
        return (
            f"OpenCV: cv2.GaussianBlur · Manuel: Q8 çekirdek [{coeffs}], "
            f"toplam 256, sigma {sigma_text}, sınır yansıtma 101"
        )
    return (
        f"OpenCV: cv2.medianBlur · Manuel: {ksize}x{ksize} ortanca, "
        "sınır kenarı tekrarlar"
    )


def build_panel(name, image, ksize, sigma):
    opencv_image, manual_image, diff, score = run_pair(name, image, ksize, sigma)
    return {
        "title": TOPICS[name]["title"],
        "method": method_line(name, ksize, sigma),
        "shots": [
            ("Orijinal", png_data(image)),
            ("OpenCV", png_data(opencv_image)),
            ("Manuel", png_data(manual_image)),
            ("Mutlak fark", png_data(diff)),
        ],
        "metrics": format_metric(score),
    }


def read_ksize(raw):
    try:
        ksize = int(raw)
    except (TypeError, ValueError):
        return 5
    return ksize if ksize in KERNELS else 5


def read_sigma(raw):
    try:
        value = float(str(raw).replace(",", "."))
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, value)


@app.get("/")
def home():
    return redirect(url_for("page", topic="box"))


@app.route("/<topic>", methods=["GET", "POST"])
def page(topic):
    if topic not in TOPICS:
        return redirect(url_for("page", topic="box"))

    error = None
    if request.method == "POST":
        ksize = read_ksize(request.form.get("ksize"))
        sigma = read_sigma(request.form.get("sigma"))
        sample = request.form.get("sample", TOPICS[topic]["sample"])
        upload = request.files.get("image")
        try:
            if upload and upload.filename:
                read_upload(upload)
                sample = "upload"
            if sample not in ("shapes", "gauss", "salt", "upload"):
                sample = TOPICS[topic]["sample"]
        except ValueError as exc:
            error = str(exc)
            sample = TOPICS[topic]["sample"]
        if error is None:
            return redirect(url_for("page", topic=topic, sample=sample, ksize=ksize, sigma=sigma))
    else:
        ksize = read_ksize(request.args.get("ksize", 5))
        sigma = read_sigma(request.args.get("sigma", 0))
        sample = request.args.get("sample", TOPICS[topic]["sample"])
        if sample not in ("shapes", "gauss", "salt", "upload"):
            sample = TOPICS[topic]["sample"]

    panels = []
    try:
        image = load_image(sample)
        names = FILTERS if topic == "kiyas" else (topic,)
        panels = [build_panel(name, image, ksize, sigma) for name in names]
    except ValueError as exc:
        error = str(exc)

    return render_template(
        "index.html",
        topic=topic,
        meta=TOPICS[topic],
        topics=TOPICS,
        sample=sample,
        ksize=ksize,
        sigma=sigma,
        kernels=KERNELS,
        panels=panels,
        error=error,
        show_sigma=topic in ("gauss", "kiyas"),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
