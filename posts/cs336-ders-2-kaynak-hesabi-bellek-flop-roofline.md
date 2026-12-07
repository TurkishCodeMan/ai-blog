---
title: "CS336 Ders 2: Eğitime Başlamadan Kâğıt Üzerinde Hesap: Bellek, FLOP ve Roofline"
date: "2026-12-07"
excerpt: "Stanford CS336 ikinci dersinin notları: dtype'lar, 6ND'nin türetilmesi, MFU'nun paydası, aritmetik yoğunluk ve eğitim belleği. Kendi GPU ölçümlerimle, hesabın nerede tuttuğunu ve nerede yanılttığını anlatıyorum."
tags: ["CS336", "PyTorch", "FLOPs", "MFU", "Roofline", "Mixed Precision"]
published: true
---

# Eğitime Başlamadan Kâğıt Üzerinde Hesap: Bellek, FLOP ve Roofline

Bir modeli eğitmeye başlamadan önce hep aynı iki soruyu sorarım: **Bu iş kaç gün sürer?** ve **Bu model bu GPU'ya sığar mı?** Stanford CS336'nın ikinci dersi tam bu iki soruyla açılıyor, ben de kendi GPU'larımda çalıştırdığım küçük deneylerle onların cevabını yeniden hesapladım.

Bu yazı, ders betiğini ve kendi not defterlerimi harmanlayan notlarım. Ders PyTorch mekaniğini sade tutuyor, asıl vurgusu **kaynak muhasebesini hatırlamak**. Formülleri düz metinle yazıyorum, sayıların hepsini Python'da yeniden hesapladım; derste olanla benim eklediğimi ayrı tuttum.

## Karar anı: İki sorunun cevabı

**Soru 1.** 70 milyar parametreli modeli 15 trilyon token üzerinde, 1024 H100 ile eğitmek ne kadar sürer? Ders: H100 yoğun bf16 tepesi 1979/2 = 989,5 TFLOP/s, MFU yüzde 50.

```
toplam FLOP = 6 * 70e9 * 15e12              = 6,3e24
günlük FLOP = 989,5e12 * 0,5 * 1024 * 86400 = 4,377e22
süre        = 6,3e24 / 4,377e22             = yaklaşık 143,9 gün
```

**Soru 2.** 8 H100 ile AdamW kullanarak eğitilebilecek en büyük model? Ders parametre başına 12 bayt sayıyor: parametre (bf16) 2, gradyan (bf16) 2, optimizer durumu (fp32, iki moment) 4+4.

```
parametre = 8 * 80e9 / 12 = yaklaşık 53,3 milyar
```

Dersin uyarısı: Aktivasyonlar sayılmadı, bu bir **üst sınır**. Benim eklemem: Bazı kurulumlar fp32 "master" ağırlık kopyası da tutuyor; bilindiği kadarıyla o zaman 16 bayt olur ve sonuç `640e9 / 16 = 40 milyar`. Yani 12 bayt da bir varsayım. Aynı hesap 24 GB'lık tek RTX 4090 için `24e9 / 12 = 2 milyar`; bu rakam "7B modeli şu kartta eğiteyim" fikirlerini baştan elemeye yarıyor.

## Bellek: Her şey tensör, her tensör bayt

Derste her şeyin (veri, parametre, gradyan, optimizer durumu, aktivasyon) tensör olduğu vurgulanıyor. Bir tensörün belleği iki şeyle belirlenir:

```
bellek = eleman sayısı * eleman başına bayt
```

Dersteki örnek: GPT-3'ün ileri besleme katmanındaki tek bir matris, `12288 x 49152` boyutunda. fp32'de:

```
12288 * 4 * 12288 = 603.979.776 eleman
* 4 bayt = 2.415.919.104 bayt = 2304 MiB (yaklaşık 2,3 GB)
```

Tek bir matris. bf16'ya geçince yarısı. İşte bu yüzden dtype seçimi bir "ince ayar" değil, bellek bütçesinin başlıca kalemi.

| dtype | Bayt | Derste vurgulanan |
|---|---:|---|
| fp32 | 4 | Varsayılan; derin öğrenmede çoğu zaman gereğinden hassas |
| fp16 | 2 | Dinamik aralık dar, küçük sayılarda sıfıra düşer (underflow) |
| bf16 | 2 | fp32 ile aynı dinamik aralık, çözünürlük daha kötü |
| fp8 | 1 | H100'de iki varyant: E4M3 (aralık [-448, 448]) ve E5M2 ([-57344, 57344]) |
| fp4 (nvfp4) | 0,5 | 4 bit; blok başına ayrı ölçek katsayısı kullanıyor |

### fp16 ile bf16 arasındaki fark tek satırda

Dersteki küçük deney:

```python
torch.tensor([1e-8], dtype=torch.float16)   # == 0, underflow
torch.tensor([1e-8], dtype=torch.bfloat16)  # != 0
```

Neden? fp16'nın en büyük sayısı 65.504 ve normal (denormal olmayan) en küçük sayısı yaklaşık 6,1e-5. Yani `1e-8` temsil edilemiyor. bf16 ise fp32'nin üs bitlerini koruyor, yani aynı dinamik aralık. Bedeli çözünürlük: mantis bitleri az.

Küçük gradyanlar fp16'da sıfıra düşerse öğrenme sessizce bozulur; derste bu risk "kararsızlık" diye anılıyor. Benim sevdiğim bir örnek daha: `exp(12) = 162.754`, fp16'nın en büyüğü 65.504'ü aşıyor, yani fp16'da `inf` oluyor. Üstel işlemlerin neden dikkatle ele alındığını gösteriyor (üçüncü derste dönüyoruz).

Karışık hassasiyet tarifi (derste): Parametre, aktivasyon ve gradyanları bf16'da, optimizer durumunu fp32'de tut; PyTorch `autocast` matris çarpımı gibi güvenli işlemleri bf16'ya çeviriyor, `exp` gibi hassas olanları çevirmiyor. fp8 ve fp4 işlerinin bir kısmı NVIDIA kütüphanelerinde, kullanıcı kontrolü dışında yapılıyor (dersten aktarıyorum, denemedim).

## Hesaplama: FLOP, FLOP/s ve MFU

Derste ilk önce "birbirine çok benzeyen iki kısaltma" ayrılıyor:

- **FLOPs:** Yapılan işlem miktarı (kayan nokta işlemi sayısı).
- **FLOP/s:** Donanımın saniyedeki hızı.

Matris çarpımı `(B x D) @ (D x K)` için her `(i, j, k)` üçlüsünde bir çarpma ve bir toplama var:

```
FLOP = 2 * B * D * K
```

Dersteki GPU boyutlarıyla (B=16384, D=32768, K=8192):

```
2 * 16384 * 32768 * 8192 = 8.796.093.022.208 = 8,8e12 FLOP
```

Bunu kendi RTX 4090'ımda bf16 ile ölçtüm: 50,89 ms.

```
hız = 8,796e12 / 0,05089 = 172,8 TFLOP/s
```

### MFU'nun paydası: Aynı ölçüm, üç farklı "verimlilik"

MFU tanımı: `gerçek FLOP/s / vaat edilen FLOP/s`. Ders "MFU 0,5 ve üstü oldukça iyidir" diyor. Ama bu sayı, paydaya koyduğun tepe değeri kadar doğru.

> Bir MFU yüzde 100'ü aştıysa, hesabın değil paydanın hatası vardır.

Not defterlerimde aynı matmul için (yaklaşık 173 TFLOP/s) farklı tepe değerleri kullanmışım ve şu sonuçlar çıktı:

| Paydaya koyduğum tepe | MFU |
|---:|---:|
| 330 TFLOP/s | yaklaşık %52 |
| 165,2 TFLOP/s | yaklaşık %105 |
| 989 TFLOP/s (H100) | yaklaşık %17,5 |

Aynı ölçüm "harika", "korkunç" ya da "imkânsız" görünüyor. Defterimde RTX 4090 için %103'lük bir MFU yazdırmışım; bu mucize değil, **payda hatası**. Önce tepe değerinin hangi veri tipine ve moda (seyrek/yoğun) ait olduğuna bakmak lazım; ders de vaat edilen hızın veri tipine bağlı olduğunu söylüyor.

### Zamanlama tuzağı: synchronize

Aynı matmul'ı `torch.cuda.synchronize()` olmadan ölçünce 0,3785 ms, ile ölçünce 52,2372 ms çıktı (yaklaşık 138 kat). GPU eşzamansız çalışıyor; senkronizasyonsuz zamanlayıcı yalnızca işi "göndermeyi" ölçüyor. Dersteki `benchmark` fonksiyonu bu yüzden hem ısınma yapıyor hem iş bitene kadar bekliyor.

## 6ND nerede doğuyor?

İkinci dersin belki en çok işime yarayan kısmı bu. Önceki yazıdaki `6ND` formülünün gerekçesi dersteki iki katmanlı doğrusal ağ örneğinde görülüyor. Bir katmanda `h2 = h1 @ w2`:

- **İleri geçiş:** `2 * B * D * D`.
- **Geri geçiş:** İki matris çarpımı gerekiyor: `h1.grad = h2.grad @ w2^T` ve `w2.grad = h1^T @ h2.grad`. Her biri `2BDD`, toplam `4BDD`.

```
B=1024, D=256 için:
ileri:  2 * 1024 * 256 * 256 = 134.217.728
geri:   4 * 1024 * 256 * 256 = 268.435.456
toplam: 402.653.184   (= 6BDD)
```

Tüm parametreler için genelleyince:

```
ileri:  2 * (veri noktası) * (parametre)
geri:   4 * (veri noktası) * (parametre)
toplam: 6 * (veri noktası) * (parametre)
```

Ders bunun MLP'ler için olduğunu, Transformer'lar için ise **kısa bağlamda iyi bir yaklaşım** olduğunu belirtiyor. Yani uzun bağlamda yanılabilir. Bunu kendim sayıyla görmek istedim.

### 6ND ne zaman yanıltır? Benim hesabım

Basit bir tek katman modeli kurdum (SwiGLU, `d_ff = 11008`, `d = 4096`; embedding'leri ve softmax'i yok sayıyorum). Katman başına ileri geçişte matris çarpımlarının FLOP'u:

```
projeksiyonlar (Q, K, V, O):   4 * 2 * n * d^2
FFN (3 matris):                3 * 2 * n * d * d_ff
attention skorları (QK^T, AV): 4 * n^2 * d
```

Attention skorlarının payı:

```
n = 2.048  : yaklaşık %7,7
n = 32.768 : yaklaşık %57
```

Yani 2 bin token'lık bağlamda 6ND'nin atladığı n^2 terimi küçük, 32 bin token'da toplamın yarısından fazla. Bu benim basitleştirilmiş hesabım (gerçek modelde GQA, embedding, normalizasyon vs. var), ama mesaj net: **6ND kısa bağlamın aracı**, uzun bağlam planlıyorsan ayrıca hesaplamalısın.

### Geri geçiş gerçekten 2 kat mı sürüyor?

Ders FLOP'tan söz ediyor, süreden değil. 82 milyon parametreli modelimin bir adımını ayırdığımda ileri geçiş 34,48 ms (%31), geri geçiş 76,68 ms (%68,9), kayıp ve optimizer 0,1 ms civarı çıktı. `76,68 / 34,48 = 2,22`: FLOP oranına (2 kat) yakın ama birebir değil. Hoş bir eşleşme, ama tek ölçümden "her zaman böyledir" denmez.

### Örnek bütçe: 82M parametreli model, 177,9 milyar token

Aynı mantıkla küçük bir modelin bütçesine bakalım (82M parametre, 177,9 milyar token):

```
FLOP = 6 * 82e6 * 177,9e9 = 8,75e19

4 x RTX 4090, MFU 0,40:  165,2e12 * 0,40 * 4 * 86400 = 2,28e19 FLOP/gün
süre = 8,75e19 / 2,28e19 = 3,83 gün
```

Ölçülen adım hızıyla daha gerçekçi tahmin çıkıyor. Bir adımda 256 dizi x 64 token = 16.384 token:

```
adım FLOP'u = 6 * 81,82e6 * 16384 = 8,04e12
111,1 ms:  8,04e12 / 0,1111  =  72,4 TFLOP/s
38,93 ms:  8,04e12 / 0,03893 = 206,6 TFLOP/s   (torch.compile sonrası)
```

`torch.compile` adım süresini yaklaşık 2,85 kat düşürdü. Küçük bir çekince: 206,6 TFLOP/s, 4090'ın 165,2'lik yoğun tepesini aştığı için bu ölçümün H100'lü kümede yapıldığını düşünüyorum (defterlerimdeki donanım etiketleri karışık). 4 GPU'nun doğrusal ölçeklendiği varsayımıyla `8,75e19 / (206,6e12 * 4) = 29,4 saat`; iletişim maliyetini yok sayan iyimser bir tahmin.

Defterimde gülünç bir hata da vardı: `achieved_tflops = 170.16` yazıp `1e12` ile çarpmayı unutmuştum, çıktı "5.953.465.365.930 gün" oldu. Doğrusu `8,75e19 / 170,16e12 / 86400 = 5,95 gün`. Mertebe hataları kendini ele vermiyor; beni yorum satırındaki "5.9 gün" kurtardı.

## Aritmetik yoğunluk: Neden MFU 1 olmuyor?

Bir hesabın üç adımı var: Girdiyi bellekten hızlandırıcıya taşı, hesapla, çıktıyı belleğe geri yaz. Süreyi iki şey belirliyor: FLOP/s ve bellek bant genişliği (bayt/s).

```
hızlandırıcı yoğunluğu = FLOP/s / bayt/s
aritmetik yoğunluk     = işin FLOP'u / işin taşıdığı bayt
```

- Aritmetik yoğunluk < hızlandırıcı yoğunluğu ise **memory-bound** (bellek sınırlı).
- Aksi halde **compute-bound** (hesap sınırlı).

Derste H100 için `3,35e12 bayt/s` bant genişliği ve `989,5e12 FLOP/s` kullanılıyor:

```
H100 hızlandırıcı yoğunluğu = 989,5e12 / 3,35e12 = yaklaşık 295 FLOP/bayt
```

Derste adım adım ilerlenen örnekler (hepsi bf16, `n = 2^20` eleman):

| İş | FLOP | Taşınan bayt | Yoğunluk | Durum |
|---|---|---|---:|---|
| ReLU | n | 4n | 0,25 | memory-bound |
| GELU | ~20n | 4n | 5 | memory-bound |
| Matris-vektör (n=1024) | ~2n² | ~2n² | ~1 | memory-bound |
| Matris-matris (n=1024) | ~2n³ | 6n² | ~n/3 = 341 | compute-bound |

> ReLU, GELU'dan hızlı değil: İkisi de bellek sınırlı olduğu için yalıtılmış çalıştırıldığında süreleri benzer.

Bu derste açıkça söyleniyor. ReLU için bellek süresi `4 * 2^20 / 3,35e12 = 1,25 mikrosaniye`, hesap süresi `2^20 / 989,5e12 = 1,06 nanosaniye`; fark yaklaşık 1000 kat.

Matmul'ın compute-bound olması bir eşiğe bağlı: Yoğunluk yaklaşık `n/3`, H100'de `n/3 > 295` demek `n > 886`; yani n=1024'te eşiği zar zor geçiyoruz. Aynı hesap RTX 4090 için `165,2e12 / 1,008e12 = 163,9` (bant genişliği 4090 özelliğinden, defterimde var); orada n=1024 rahat compute-bound.

Dersin sonuçları: Transformer eğitimi büyük matmul'lar içerdiği için compute-bound eğilimli; çıkarımda (decode) matris-vektör çarpımı yapıldığı için **çıkarım memory-bound**. Batch'i büyütmenin değeri buradan geliyor (continuous batching yazımla doğrudan bağlantılı). Ders bunu roofline'a bağlayıp basit bir kural veriyor:

```
MFU = min(1, aritmetik yoğunluk / hızlandırıcı yoğunluğu)
```

Bu bir idealleştirme (hesap ve iletişimin mükemmel örtüştüğünü varsayıyor). Gerçekte hiçbir kernel bu çizgiye tam oturmuyor.

### Kendi ölçümüm: Batch büyüdükçe GPU doyuyor

25,36 milyon parametreli küçük modelle (dizi uzunluğu 64, tek RTX 4090, 165,2 TFLOP/s tepeye göre) batch taraması:

| Batch | Adım süresi | Hız | MFU |
|---:|---:|---:|---:|
| 16 | 7,50 ms | 20,8 TFLOP/s | %12,6 |
| 128 | 18,85 ms | 66,1 TFLOP/s | %40,0 |
| 512 | OOM | - | - |

Batch 16'dan 128'e adım süresi 2,5 kat artarken iş 8 kat artıyor; sonrasında kazanç duruyor ve bellek bitiyor. Defterimde küçük batch'leri "memory-bound" diye etiketlemiştim, ama burada çekince var: Küçük batch'te GPU'nun aç kalması kernel başlatma yükünden de olabilir ve ben ikisini ayırmadım. Tabloyu "küçük işte GPU doyamıyor" diye okuyorum.

## Eğitim belleğinin dökümü

Parametre başına bellek (derste, bf16 parametre ve gradyan, fp32 optimizer):

| Kalem | Bayt/parametre |
|---|---:|
| Parametre (bf16) | 2 |
| Gradyan (bf16) | 2 |
| AdaGrad durumu (fp32, 1 moment) | 4 |
| Adam / AdamW durumu (fp32, 2 moment) | 8 |

Ders, optimizer durumunun neden fp32 tutulduğunu "birçok adım boyunca üstel ortalama biriktirdiğimiz için kararlılık adına gelenek" diye açıklıyor. Optimizer ailesini de şöyle özetliyor: Momentum = SGD + gradyanın üstel ortalaması, AdaGrad = SGD + gradyan karesine göre bölme, RMSProp = AdaGrad ama üstel ortalamayla, Adam = RMSProp + momentum.

Örnek: 7 milyar parametreli model.

```
yalnızca ağırlıklar (bf16): 7e9 * 2  = 14 GB
AdamW ile eğitim:           7e9 * 12 = 84 GB   (aktivasyonlar hariç)
```

Eğitim için ağırlığın 6 katı bellek, ve aktivasyonlar henüz sayılmadı.

### Aktivasyonlar ve iki bellek hilesi

Geri geçiş için her katmanın aktivasyonu saklanıyor. Derste tek bir bf16 tensör sayan oyuncak model: `2 * B * D * L`; B=64, D=1024, L=16 için 2.097.152 bayt (gerçek bir Transformer katmanı çok daha fazla ara tensör saklar).

**Gradient accumulation:** Batch'i mikro-batch'lere böl, gradyanı sıfırlamadan biriktir, her `batch / mikro-batch` adımda güncelle. 64'lük batch'i 16'lık dilimlerle işlemek aktivasyonu 524.288 bayta indiriyor (4 kat); bedeli daha çok ardışık adım.

**Activation checkpointing:** İleri geçişte yalnızca bazı katmanları sakla, geri geçişte eksikleri yeniden hesapla ("bellek karşılığında hesap"). Uçlar: Her katmanı sakla O(L) bellek, yeniden hesap yok; hiçbirini saklama O(1) bellek ama O(L^2) hesap; her `sqrt(L)` katmanda bir sakla O(sqrt(L)) bellek, O(L) hesap. Benim kaba hesabım (derste yok): Tam yeniden hesaplama bir ek ileri geçiş (2ND) demek, yani 6ND yerine 8ND, yaklaşık 1,33 kat.

## Özet

- İki temel soru için kâğıt hesabı yeterli: `6ND / (tepe * MFU * GPU)` süreyi, `bayt/parametre * N` belleği verir.
- dtype seçimi bellek bütçesinin ana kalemi. bf16, fp16'nın dinamik aralık sorununu çözüyor; optimizer durumu fp32'de kalıyor.
- `6ND` = ileri `2ND` + geri `4ND`. Kısa bağlamda iyi bir yaklaşım, uzun bağlamda attention terimi büyüyor.
- Aritmetik yoğunluk, bir işin bellek mi hesap mı sınırlı olduğunu söylüyor. Matris çarpımı compute-bound, elementwise işlemler ve çıkarımdaki matris-vektör çarpımı memory-bound.
- MFU, paydaya koyduğun tepe değeri kadar doğru; yüzde 100'ü aşan MFU payda hatasıdır, ölçümde de `synchronize` şart.
- Gradient accumulation ve activation checkpointing, bellek karşılığında zaman ödeyerek daha büyük batch'e izin veriyor.

Bir sonraki yazıda üçüncü derse geçiyorum: Mimari kararları (pre-norm, RMSNorm, SwiGLU, RoPE) ve hiperparametreler. Orada yine "bu karar bellek ve FLOP açısından ne kazandırıyor?" sorusunu soracağız.
