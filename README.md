# Box, Gauss ve Median Filtre

Kocaeli Üniversitesi bilgisayarlı görü ödevi. Üç filtre iki yoldan hesaplanır ve aynı görüntü üzerinde kıyaslanır.

## Çıktı 1 — OpenCV

`src/filters_opencv.py`

- Box: `cv2.blur`, sınır `BORDER_REFLECT_101`
- Gauss: `cv2.GaussianBlur`, aynı sınır. Sigma 0, OpenCV'nin kendi çekirdeğini seçer
- Median: `cv2.medianBlur` (sınır içeride kenar tekrarıdır)

## Çıktı 2 — Manuel

`src/filters_manual.py` bu üç fonksiyonu çağırmaz.

- **Box:** Ayrılabilir çekirdek, her eksende `1/k`. Sınır yansıtma 101 (`numpy` `reflect`). Sonuç `cvRound` ile 8 bite döner.
- **Gauss:** OpenCV 4'ün yaptığı iş. Sigma 0 ve çekirdek 3, 5 veya 7 ise hazır katsayılar kullanılır (3: `1,2,1 / 4`, 5: `1,4,6,4,1 / 16`, 7: `8,28,56,72,56,28,8 / 256`). Diğer sigmalarda simetrik `exp` çekirdeği, toplamı 1. uint8 uygulamada katsayılar toplamı 256 olacak şekilde 8 bit sabit noktaya yuvarlanır; önce satır, sonra sütun. Son tur `(toplam + 2^15) >> 16`.
- **Median:** Her kanalda pencere ortancası. Sınır, OpenCV gibi kenarı tekrarlar.

## Kıyas

`python src/main.py` sentetik görüntüleri `data/` altına, yan yana sonuçları ve `results/metrics.csv` dosyasını yazar.

Sütunlar: MAE, MSE, PSNR, maksimum mutlak fark. Fark 0 ise PSNR sonsuzdur ve fark görseli siyahtır. Bu kurulumda (OpenCV 4.12, uint8, çekirdek 3/5/7) üç filtre de OpenCV ile aynı pikseli üretir.

Görüntüler:

- `shapes` — keskin kenar
- `gauss` — Gauss gürültüsü
- `salt` — tuz-biber

## Arayüz

Aynı fonksiyonlar. Sol menüde Kocaeli Üniversitesi logosu, altında Box, Gauss, Median ve Kıyas. Şablondaki lacivert başlıklar logo yeşili `#009C54`. Köşeler 5px.

```
pip install -r requirements.txt
python src/main.py
python web/app.py
```

Tarayıcı: [http://127.0.0.1:5000](http://127.0.0.1:5000)

Sayfada örnek görüntü veya dosya seçilir, çekirdek 3/5/7 alınır. Gauss sekmesinde sigma 0 otomatik katsayıdır. Kartta orijinal, OpenCV, manuel sonuç ve mutlak fark ile MAE, MSE, PSNR ve maksimum fark görünür.
