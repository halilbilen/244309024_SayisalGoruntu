# Mikroskobik Hücre Sayımı

**Halil İbrahim Bilen – 244309024**

Bu çalışmada Fluo-N2DH-GOWT1 eğitim veri setini kullanarak klasik görüntü işleme yöntemleriyle mikroskobik hücreleri saymayı amaçladım. Farklı görüntü işleme yöntemlerini deneyerek sonuçlarını karşılaştırdım ve hücre sayılarının zaman içerisindeki değişimini inceledim.

## Veri seti

Çalışmada Cell Tracking Challenge tarafından paylaşılan Fluo-N2DH-GOWT1 eğitim veri setini kullandım.

Veri setinin indirme adresi: [Fluo-N2DH-GOWT1](https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip)

## Kurulum

Projeyi çalıştırmak için Python 3.10 veya üzeri bir sürüm gerekiyor. Kullanılan kütüphaneleri `requirements.txt` dosyasında belirttim.

Sanal ortam oluşturmak ve gerekli kütüphaneleri yüklemek için aşağıdaki komutlar kullanılabilir.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Projeyi Google Colab üzerinden de çalıştırmak mümkün. Bunun için proje dosyalarının ve veri setinin Colab ortamına aktarılması, `requirements.txt` dosyasındaki kütüphanelerin kurulması ve notebook içerisindeki `data_root` değişkeninin veri setinin bulunduğu klasöre göre düzenlenmesi gerekiyor.

## Çalıştırma sırası

Projenin tüm aşamalarını tek bir komutla çalıştırılabilecek şekilde hazırladım.

```bash
python main.py all
```

Notebook üzerinden çalıştırırken `main.ipynb` dosyasındaki hücrelerin sırasıyla çalıştırılması gerekiyor. Burada dikkat ettiğim noktalardan biri, test referansları açılmadan önce test tahminlerinin kaydedilmesi.

Her aşamayı ayrı ayrı çalıştırmak için `main.py` içerisinde aşağıdaki seçenekler bulunuyor.

```text
select -> inspect -> experiments -> validate -> lock-test -> score-test
```

Veri seti varsayılan klasörden farklı bir konumdaysa `--data-root` parametresi ile veri setinin yolu belirtilebilir.

```bash
python main.py all --data-root /content/Fluo-N2DH-GOWT1
```

## Veri seçimi ve seed

Ödev yönergesine uygun olarak öğrenci numaramın son beş hanesi olan `09024` ile `2026` yılını birleştirdim. Seed metnini `090242026`, sayısal seed değerini ise `90242026` olarak belirledim.

Veri setindeki kareleri aşağıdaki şekilde ayırdım:

- Sequence 01: 10 geliştirme ve 5 doğrulama karesi.
- Sequence 02: Her biri 5 kareden oluşan 3 test bloğu. Test blokları arasında en az 5 kare bulunuyor.

Seçilen kareleri daha sonra kontrol edebilmek için `outputs/selected_frames.csv` dosyasına kaydettim.

## Nihai görüntü işleme pipeline'ı

Denediğim yöntemler arasından doğrulama verisinde en düşük MAE (ortalama mutlak hata) değerini veren yöntemi seçtim.

Seçtiğim yöntemde kullanılan işlemler ve parametreler şu şekilde:

- Kontrast germe (Contrast Stretching)
- 3×3 Gaussian filtresi
- Otsu eşikleme
- 3×3 morfolojik kapama (Closing)
- Minimum bileşen alanı: 50 piksel

Bu ayarları `outputs/final_pipeline.json` dosyasına kaydettim. Test sonuçlarının referans sayımlarından etkilenmemesi için test tahminlerini, referansları açmadan önce `outputs/test_predictions_locked.csv` dosyasında sakladım.

## Üretilen dosyalar

Çalışma sırasında elde ettiğim sonuçları ve analizleri `outputs` klasörü altında topladım.

- `outputs/selected_frames.csv`: Seçtiğim kareler, ait oldukları gruplar ve seed bilgisi.
- `outputs/dataset_summary.csv`: Görüntü boyutları ve piksel yoğunluğu özetleri.
- `outputs/development_validation_references.csv`: Geliştirme ve doğrulama karelerine ait referans hücre sayıları.
- `outputs/experiments.csv`: Gerçekleştirdiğim 17 kontrollü deney ve geliştirme metrikleri.
- `outputs/pipeline_results.csv`: Üç aday yöntemin geliştirme ve doğrulama sonuçları.
- `outputs/final_pipeline.json`: Doğrulama sonuçlarına göre seçtiğim yöntemin ayarları.
- `outputs/test_predictions_locked.csv`: Test referansları açılmadan önce kaydettiğim tahminler.
- `outputs/test_results.csv`, `outputs/test_metrics.csv`: Test tahminlerinin referans sayımlarıyla karşılaştırılması ve nihai değerlendirme metrikleri.
- `outputs/Teknik_Rapor.pdf`: 8 sayfalık teknik rapor ve ayrı kaynakça sayfası.

## Kaynak kod

Görüntü işleme aşamalarını klasik görüntü işleme yöntemleriyle gerçekleştirdim. Bu işlemleri Python üzerinde `NumPy` ve `Pillow` kütüphanelerini kullanarak geliştirdim.

## GitHub
[244309024_SayisalGoruntu](https://github.com/halilbilen/244309024_SayisalGoruntu)
