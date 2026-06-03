
0. Project Setup
plan dosyaları haricinde projenin geri kalanında sadece ingilizce dili tercih edilecek yorum satırları ve grafikler ve geri kalan herşey için.
Gerekli tahmin edilen kütüphaneler:
    py -3.11 -m venv venv
    .\venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install ultralytics roboflow opencv-python scikit-image pandas matplotlib seaborn numpy
Projede local gpuda çalıştırılacak. adım adım ilerlenecek. bu notebook tamamlandığında notebook üzerine akademik bir IEEE formatında image processing raporu oluşturulacak.
klasör yapısı:
    adaptive-preprocessing-yolo/
    │
    ├── data/
    │   ├── raw/
    │   ├── clahe/
    │   ├── denoise/
    │   ├── sharpen/
    │   ├── gamma/
    │   └── adaptive/
    │
    ├── notebooks/
    │   └── experiments.ipynb
    │
    ├── models/
    │   ├── raw/
    │   ├── clahe/
    │   ├── denoise/
    │   ├── sharpen/
    │   ├── gamma/
    │   └── adaptive/
    │
    ├── results/
    │   ├── figures/
    │   ├── tables/
    │   ├── samples/
    │   └── csv/
    │
    ├── scripts/
    │   ├── preprocess.py
    │   ├── train.py
    │   ├── evaluate.py
    │   └── adaptive_controller.py
    │
    └── README.md

1. Dataset Download from Roboflow
Amaç: Roboflow datasetini notebook içine indirmek.
İçerik:
Roboflow API ile dataset indirme
YOLOv8 formatında indirme
data.yaml dosyasını kontrol etme
class isimlerini yazdırma:
blue_circle
blue_rectangle
blue_square
varsa diğer sınıflar
Çıktı:
dataset path
train/valid/test klasörleri
class listesi

2. Dataset Inspection
Amaç: dataset rapora uygun şekilde tanıtılacak.
İçerik:
toplam image sayısı
train/valid/test image sayısı
her split için annotation sayısı
sınıf dağılımı
image resolution dağılımı
bounding box size dağılımı
Grafikler:
class distribution bar chart
train/valid/test image count chart
bounding box width-height scatter plot
image resolution histogram

3. Visual Sample Check
Amaç: datasetin doğru yüklendiğini göstermek.
İçerik:
rastgele 9 image göster
bounding box çizdir
class label göster
Grafikler:
annotated sample image grid
Raporda kullanılabilir:
“Fig. Dataset samples with YOLO annotations.”

4. Image Condition Analysis
Amaç: adaptive preprocessing için image özelliklerini ölçmek.
Her image için hesaplanacak özellikler:
brightness / mean intensity
contrast / standard deviation
blur score / Laplacian variance
noise estimate
saturation
sharpness
Çıktı:
image_condition_features.csv
Grafikler:
brightness distribution
contrast distribution
blur score distribution
noise estimate distribution
correlation heatmap

5. Preprocessing Functions
Amaç: fixed ve adaptive preprocessing deneyleri için fonksiyonları hazırlamak.
Preprocessing branches:
Raw / no preprocessing
CLAHE
Gaussian denoising
Median denoising
Bilateral filtering
Gamma correction
Sharpening / unsharp mask
Low-light enhancement
Her fonksiyon:
input image alacak
output image döndürecek
annotation dosyasını değiştirmeyecek

6. Preprocessing Visualization
Amaç: raporda preprocessing etkisini göstermek.
İçerik:
aynı image üzerinde:
raw
CLAHE
denoise
sharpen
gamma
adaptive selected output
Grafikler:
before/after image grid
histogram before/after comparison
Raporda kullanılabilir:
“Fig. Visual comparison of preprocessing branches.”

7. Create Preprocessed Dataset Copies
Amaç: her deney için ayrı dataset oluşturmak.
Dataset versiyonları:
dataset_raw
dataset_clahe
dataset_denoise
dataset_sharpen
dataset_gamma
dataset_adaptive
Önemli:
sadece image dosyaları değişecek
label .txt dosyaları aynı kalacak
data.yaml her dataset için ayrı oluşturulacak

8. Baseline 1: YOLO on Raw Dataset
Amaç: ana karşılaştırma noktası.
İçerik:
YOLOv8n veya YOLOv8s seçimi
train:
image size: 640
batch: 16
epochs: 50 veya 100
validation sonuçlarını kaydetme
Çıktılar:
precision
recall
mAP50
mAP50-95
inference time

9. Baseline 2: YOLO + Fixed Preprocessing
Amaç: preprocessing her image’a sabit uygulanınca etkisini görmek.
Deneyler:
YOLO + CLAHE
YOLO + denoising
YOLO + sharpening
YOLO + gamma correction
Çıktılar:
her deney için aynı metrikler
sonuçlar experiment_results.csv içine kaydedilecek

10. Baseline 3: YOLO + Strong Augmentation
Amaç: preprocessing yerine training augmentation yeterli mi görmek.
İçerik:
photometric augmentation
blur/noise augmentation
scale/rotation/translation
mosaic/mixup açık veya kontrollü
Çıktılar:
mAP, precision, recall
augmentation etkisi

11. Adaptive Preprocessing Rule-Based Version
İlk aşamada learning-based controller şart değil. Önce rule-based adaptive yap.
Örnek karar mantığı:
low contrast → CLAHE
high blur → sharpening
high noise → denoising
low brightness → gamma correction
normal image → raw
Çıktı:
her image için seçilen preprocessing branch
adaptive dataset
Grafikler:
selected preprocessing branch count chart
image condition vs selected branch chart

12. Adaptive Preprocessing Learning-Based Version
Bu ikinci aşama. Rule-based bittikten sonra yapılmalı.
Amaç:
image condition features kullanarak en iyi preprocessing branch’i tahmin etmek.
Gerekli veri:
aynı validation image’ları farklı preprocessing branch’lerle test edilir
image başına en yüksek confidence/mAP veren branch bulunur
bu branch label olarak kullanılır
Model seçenekleri:
Random Forest classifier
Logistic Regression
küçük MLP
Grafikler:
controller confusion matrix
feature importance bar chart
branch prediction distribution

13. Local Inference Pipeline Test
Amaç: Roboflow serverless workflow yerine tamamen local ve tekrarlanabilir inference hattını doğrulamak.
Gerekçe:
Dataset ve eğitilmiş model ağırlıkları zaten local olarak data/ ve models/ altında var.
Roboflow bu aşamada zorunlu değil; sadece opsiyonel deployment/entegrasyon testi olarak daha sonra ele alınabilir.
İçerik:
deterministic test image seçme
ground truth bbox okuma
raw YOLO best.pt inference
en iyi fixed preprocessing model best.pt inference
augmentation baseline best.pt inference
rule-based adaptive best.pt inference
learning-based adaptive best.pt inference
result JSON ve prediction summary CSV üretme
prediction box karşılaştırma figürü çizdirme
Çıktılar:
results/json/local_inference_predictions.json
results/csv/local_inference_summary.csv
results/figures/local_inference_comparison.png

14. Robustness Testing
Amaç: proposal’daki noise, blur, low contrast gibi domain shift testlerini local test set üzerinde yapmak.
Test conditions:
clean test
Gaussian noise
blur
low contrast
low light
color shift
combined degradation
Her condition için:
raw YOLO sonucu
en iyi fixed preprocessing sonucu
augmentation sonucu
rule-based adaptive sonucu
learning-based adaptive sonucu
Grafikler:
mAP vs degradation type
recall vs degradation type
precision vs degradation type
runtime vs method

15. Quantitative Evaluation
Amaç: tüm deneyleri tek ana karşılaştırma tablosunda toplamak.
Ana tablo:
Method	Precision	Recall	mAP50	mAP50-95	Inference Time
Raw YOLO					
YOLO + CLAHE					
YOLO + Denoise					
YOLO + Sharpen					
YOLO + Gamma					
YOLO + Augmentation					
YOLO + Rule-Based Adaptive					
YOLO + Learning-Based Adaptive					
Grafikler:
grouped bar chart for mAP50
grouped bar chart for recall
line chart for degradation robustness
runtime comparison bar chart

16. Detection Visualization
Amaç: raporda nitel sonuç göstermek.
İçerik:
aynı image üzerinde:
ground truth
raw YOLO prediction
best fixed preprocessing prediction
rule-based adaptive prediction
learning-based adaptive prediction
Grafikler:
qualitative detection comparison grid

17. Error Analysis
Amaç: akademik discussion için gerekli.
İçerik:
false positive examples
false negative examples
low confidence detections
class confusion:
square vs rectangle
circle vs square
küçük object hataları
blur/noise altında başarısızlıklar
Grafikler:
confusion matrix
FP/FN example grid
confidence distribution histogram

18. PSNR / SSIM Analysis
Amaç: preprocessing görsel kaliteyi artırıyor mu, detection ile ilişkisi var mı görmek.
Not:
Bu yardımcı analizdir; ana başarı ölçütü detection metrikleridir.
İçerik:
raw vs preprocessed image PSNR/SSIM
PSNR/SSIM ile detection confidence veya mAP ilişkisi
Grafikler:
PSNR by preprocessing method
SSIM by preprocessing method
SSIM vs confidence scatter plot

19. Runtime Analysis
Amaç: adaptive preprocessing gerçek zamanlı mı?
İçerik:
preprocessing time
controller decision time
YOLO inference time
total pipeline time
Grafikler:
stacked bar chart:
preprocessing time
controller time
detection time
total time

20. Save All Results
Amaç: rapor yazarken tüm sonuçları kullanabilmek.
Kaydedilecek dosyalar:
experiment_results.csv
image_condition_features.csv
adaptive_preprocessing_selection.csv
learning_controller_predictions.csv
local_inference_predictions.json
figures/
sample_outputs/
trained model weights
final comparison table

21. Report-Ready Outputs
Notebook sonunda otomatik üretilmeli:
Table 1: Dataset statistics
Table 2: Experimental setup
Table 3: Main detection results
Table 4: Robustness test results
Table 5: Runtime comparison
Fig. 1: Proposed pipeline
Fig. 2: Dataset samples
Fig. 3: Preprocessing comparison
Fig. 4: Class distribution
Fig. 5: mAP comparison
Fig. 6: Robustness under degradation
Fig. 7: Qualitative detection results
Fig. 8: Error analysis examples