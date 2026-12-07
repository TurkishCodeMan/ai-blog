---
title: "CS336 Ders 17: Bir Resim Kaç Token Eder? CLIP'ten LLaVA'ya, Qwen-VL'den Chameleon'a Multimodal Modeller"
date: "2026-12-07"
excerpt: "Stanford CS336 Ders 17 notlarım: Transformer'a görüntü nasıl yedirilir? CLIP ve SigLIP kayıpları, LLaVA ve AnyRes ile çözünürlük, Qwen-VL'de dinamik çözünürlük ve Chameleon'daki ayrık token yaklaşımı, token sayılarını hesaplayarak."
tags: ["LLM", "CS336", "Multimodal", "CLIP", "VLM"]
published: true
---

# CS336 Ders 17: Bir Resim Kaç Token Eder? CLIP'ten LLaVA'ya, Qwen-VL'den Chameleon'a Multimodal Modeller

Aynı ekran görüntüsünü iki farklı vision-language modeline (VLM) verdiğini düşün: Biri küçük yazıları okuyabiliyor, öbürü görüntüyü bulanık bir şeymiş gibi geçiyor. Üstelik fiyat ve gecikme de görüntünün boyutuna göre değişiyor. Neden? Cevap, görüntünün modele **kaç token olarak** girdiğinde yatıyor.

Bu yazı, Stanford CS336 (Spring 2026) 17. ders ("multimodal models") notlarım. Ders bir Python betiği olarak hazırlanmış; içerik `text()` ve `link()` çağrılarında duruyor. Ben derste söylenenleri, kendi hesaplarımdan ayırarak yazıyorum. Her sayısal örneği Python ile kontrol ettim. Ham veri sayıları (örneğin eğitim kümesi boyutları) dersten, "kaç token çıkar" hesapları benim aritmetiğim.

## Dersin çerçevesi: her şeyi token'a çevir

Ders şu zincirle başlıyor: Transformer'lar çok iyi çalışıyor, Transformer'lar token konuşuyor (ayrık ya da sürekli), o halde her şeyi token'a çevirmeliyiz. Metinde bunu tokenizasyon dersinde yapmıştık; metin dışı modaliteler için bu daha zor. Ultimate hedef "omni model": Herhangi bir modalite karışımını girdi alıp herhangi bir karışımı çıktı verebilen model. İki soru:

1. Görüntü gibi metin dışı veriyi nasıl **girdi** olarak veririz?
2. Ses gibi metin dışı veriyi nasıl **üretiriz**?

Ders bu soruların ilkine yoğunlaşıyor (kodlayıcılar + dile enjekte etme), ikincisine ise Chameleon ile giriş yapıyor.

## CLIP: yazı ve görüntüyü aynı uzaya koymak

CLIP'in çıkış noktası: Bilgisayarlı görme modelleri el ile etiketlenmiş görüntülerle eğitiliyordu; internette ise çok daha fazla (görüntü, altyazı) çifti var. Yöntem (derste özetlendiği gibi):

- Bir batch (örnek verilen 32768) (görüntü, metin) çifti al.
- Her görüntüyü ve her metni kodla.
- Her görüntü için **kendi metnini** diğer metinlere tercih et.
- Her metin için **kendi görüntüsünü** diğer görüntülere tercih et.

Kayıp, sıralama tarzı bir çapraz entropi. Standart hali (ben yazıyorum, ders kod görseliyle gösteriyor):

```
s_ij = scale * cos( img_i, txt_j )
L_img->txt = mean_i ( -log softmax_j(s_ij)[j=i] )
L_txt->img = mean_j ( -log softmax_i(s_ij)[i=j] )
L = ( L_img->txt + L_txt->img ) / 2
```

### Küçük örnek: 3x3 batch

Benzerlik matrisi (ölçek dahil), satır = görüntü, sütun = metin:

```
        t0   t1   t2
img0     5    1    0
img1     2    4    1
img2     0    3    3
```

Görüntü başına softmax (satır boyunca) kaybı: 0,025 / 0,170 / 0,718, ortalama 0,304. Metin başına (sütun boyunca): 0,055 / 0,349 / 0,170, ortalama 0,191. CLIP kaybı `(0,304 + 0,191) / 2 = 0,248`. Üçüncü görüntü zorluyor: Kendi metnine (3) verdiği skor, t1'e verdiğiyle (3) eşit, yani model kararsız, ve kayıp 0,718.

### Neden büyük batch gerekiyor?

Derste "teknik not": Büyük batch gerekir ve softmax tüm batch üzerinden alınır. Batch 32768 ise benzerlik matrisi `32768 x 32768 = 1.073.741.824` giriş; fp32 ile yaklaşık 4,3 GB. (Ben hesapladım; gerçek uygulamalar bunu cihazlara bölüyor.) Daha çok negatif örnek, daha zor bir ayırt etme problemi demek, ama matris karesel büyüyor.

### Veri ve işleme

Derste: 500 bin sorgu aramasıyla sorgu başına yaklaşık 20 bin çift, toplam **400 milyon** (görüntü, metin) çifti; veri kümesi yayımlanmadı. OpenCLIP, LAION-5B ile yeniden üretti (LAION'ın kendisi CLIP ile filtrelenmişti). İşleme: Görüntüler her çözünürlükte; bicubic ile kısa kenar 336 piksel olacak şekilde yeniden boyutlandır, sonra ortadan kırp (336 x 336). Kodlayıcı olarak ResNet-50 ve Vision Transformer denenmiş; en iyisi **ViT-L/14@336px** (14x14'lük yamalar, 336 çözünürlük). Metin tarafı 12 katmanlı GPT-2 tarzı Transformer (63M parametre).

Başlık sonuç: ImageNet'te sıfır atışlı (zero-shot) CLIP, 1,2 milyon ImageNet görüntüsüyle eğitilmiş ResNet-50'yi geçti. Ablasyon: Görüntüden doğrudan metin tahmin etmek, CLIP tarzı sıralamaya göre **çok daha az hesaplama verimli**.

### Yamalardan token sayısına

ViT görüntüyü 14x14 piksellik yamalara böler. Her yama bir token:

```
336 / 14 = 24      yama / kenar
24 x 24 = 576      token
```

Bu 576 sayısı, aşağıdaki hemen her şeyin birimi olacak.

## SigLIP: softmax yerine ikili sınıflandırma

CLIP, "tüm diğer örneklere karşı" çok sınıflı bir problem. SigLIP ise her (görüntü, metin) çiftini bağımsız ikili sınıflandırma olarak ele alıyor: Hizalı mı değil mi? Standart kayıp (makaleden, ders kod görseliyle gösteriyor):

```
z_ij = +1 (i = j),  -1 (i != j)
L = - (1/B) * sum_ij log sigmoid( z_ij * ( t * cos(img_i, txt_j) + b ) )
```

Küçük örnek: `t = 10`, `b = -10`, 3 örneklik batch, kosinüs benzerlikleri köşegende 0,8 / 0,7 / 0,9, diğerleri küçük. Köşegen terimler `-log sigmoid(10*0,8-10) = 2,13`, `3,05`, `1,31`; köşegen dışı terimler ise ~0 (eşleşmeyenler zaten düşük skorlu). Toplam 6,49 / 3 = 2,16. Sıfıra yakın bir negatif terim demek, "bu çifti zaten ayırt ediyorum, gradyan harcama" demek; bias `b`'nin önemi de burada (başlangıçta çok sayıda negatif var).

Derste vurgulananlar:

- Veri: WebLI (milyar mertebesinde çift, 100 dil, OCR ile metin çıkarma, en iyi yüzde 10 tutulmuş).
- Verimlilik: CLIP 256 TPUv3'te 10 gün; SigLIP 32 TPUv4'te 5 gün (ders "çok daha hızlı" diyor).
- **Batch boyutu kayıptan ayrışıyor**; 16K'dan küçük batch'lerde CLIP'ten iyi, 1 milyona kadar çıkılabiliyor ama 32K yeterli.

Benim yorumum: Softmax payda yüzünden "tüm batch'i görmek" zorunluyken, sigmoid çiftler bağımsız olduğu için paralellik daha kolay. Ders de paralellik görseliyle bunu işliyor.

## Görüntüyü dile bağlamak: LLaVA

LLaVA (Large Language and Vision Assistant): Görüntü kodlayıcı **CLIP** (ViT-L/14), metin üreticisi **Vicuna** (ShareGPT konuşmalarıyla ince ayarlı LLaMA). Veri ilginç: MS COCO'daki altyazı ve nesne kutuları GPT-4'e verilip sorular ve konuşmalar üretilmiş, sonra orijinal görüntülerle eşleştirilmiş: **158 bin örnek**. Model: Görüntü CLIP ile kodlanıyor, **tek bir doğrusal projeksiyon (W)** ile dil gömme uzayına taşınıyor (Flamingo ve Q-former daha karmaşık alternatifler). Eğitim iki aşamalı:

| Aşama | Donuk | Eğitilen |
|---|---|---|
| 1 (hizalama) | Görüntü kodlayıcı + dil modeli | Yalnızca W |
| 2 (ince ayar) | Görüntü kodlayıcı | W + dil modeli |

Mantık: Önce projeksiyonu öğret (ucuz, dil modeline dokunma), sonra birlikte ayarla.

### LLaVA'nın bir bütçesi var: 576 görsel token

Bir görüntü, dil modeline 576 ek token olarak giriyor. 4096 bağlamlı bir modelde bu, bağlamın %14'ü (576/4096 = 0,141, benim hesabım). Peki 1344 x 1344'lük bir ekran görüntüsü?

## Çözünürlük sorunu ve AnyRes

CLIP'in yeniden boyutlandır-ve-kırp işlemi iki şeyi kaybettiriyor:

- **Kırpma:** 640 x 480 görüntü, kısa kenar 336 olacak şekilde 448 x 336'ya getirilir, sonra 336 x 336 kırpılır: Genişliğin %25'i atılıyor (336/448 = 0,75 korunur).
- **Küçültme:** Yazı ve ince ayrıntı (OCR) kayboluyor.

Hesap: 1344 x 1344 görüntüyü 14'lük yamalara bölsen `(1344/14)^2 = 96^2 = 9216` yama eder; CLIP'e 336 x 336 sığdırınca ise 576'ya inmiş olur: **16 kat bilgi kaybı** (9216 / 576). İşte ders buradan **AnyRes**'e geçiyor (LLaVA 1.5'te tanıtılmış, LLaVA OneVision'da kullanılıyor):

- Görüntüyü `a x b` parçaya böl (her parça kodlayıcının çözünürlüğünde).
- Her parçayı kodla, çıktıları birleştir.
- Çok fazla token oluşursa bilineer interpolasyonla küçült.

Token maliyeti: Her parça 576 token. 2 x 2 ızgara için 4 x 576 = 2304 token. (LLaVA-NeXT ailesinde buna genel bakış için küçültülmüş tüm görüntü de ekleniyor, `(4+1) x 576 = 2880`; bu ayrıntı derste değil, benim bilgim, ayrıca doğrulamak gerek.) 3 x 3 ızgarada bu 9 x 576 = 5184 (veya ek görüntüyle 5760). Yani çözünürlük **karesel** pahalı: Kenar iki katına çıkarsa token sayısı dört katına çıkar.

### LLaVA OneVision: üç tür girdiyi benzer uzunluğa getirmek

Ders OneVision'ı "standart VLM şablonu" olarak sunuyor: **SigLIP** görüntü kodlayıcı + **2 katmanlı MLP** projektör + **Qwen-2 72B** dil modeli. Tek görüntü, çoklu görüntü ve videoyu işlemek için hedef: Üç türün de kabaca **benzer uzunlukta** token üretmesi.

| Girdi | Çözünürlük politikası |
|---|---|
| Tek görüntü | Yüksek çözünürlük (AnyRes) |
| Çoklu görüntü | Her görüntü için temel çözünürlük |
| Video | Her kare için düşük çözünürlük |

Mantık basit bir bütçe bölüşümü: Tek görüntüde ayrıntıya harca, çok kare gelince kare başına ayrıntıyı düşür.

Derste vurgulananlar: Veri felsefesi **nicelik yerine nitelik**; eğitim felsefesi **kolaydan zora**; tek görüntüden çoklu görüntüye **transfer** (diyagram/grafik, OCR'dan GUI ajanlarına, tek görüntüdeki görsel işaretlemeden (daire çizme) videoya). Özet cümlesi: En büyük iş veri düzenlemesi (çoğunlukla sentetik, göreve özgü veri), ve ağırlıklar ile veri açık.

## Qwen ailesi: dinamik çözünürlük

**Qwen-VL:** OpenCLIP ViT-bigC (14x14 yama), **tek katmanlı cross-attention** adaptörü, 2B konum kodlamasıyla **sabit 256 uzunluğa** eşliyor; özel token'lar `<img>`, `<box>`, `<ref>`. Üç aşama: (1) düşük kaliteli büyük veri, dil modeli donuk, kodlayıcı + adaptör eğitilir; (2) daha kaliteli göreve özgü veri, çözünürlük artırılır, her şey eğitilir; (3) talimat verisi, kodlayıcı donuk.

**Qwen2-VL:** 675M'lik ViT; anahtar fikir **dinamik çözünürlük**. Derste: "Her 224 x 224'lük parça ViT/14 ile kodlanıyor, 2 x 2 sıkıştırmayla 66 token". Hesap: `224 / 14 = 16`, `16 x 16 = 256` yama, 2 x 2 birleştirme `256 / 4 = 64` token. Derste 66 yazıyor; farkın (iki) özel başlangıç/bitiş token'ından geldiğini tahmin ediyorum ama bu **benim çıkarımım**. Aynı mantıkla bir çözünürlük için token sayısı: 1092 x 728 görüntü `78 x 52 = 4056` yama, sıkıştırmadan sonra 1014 token (benim örneğim). Yani sabit 576/2304 yerine, görüntü büyüklüğüyle **orantılı** bir bütçe. Video için 2 kare/saniye örnekleniyor ve **en fazla 16384 token**. Konumlar için **MRoPE** (çok boyutlu döner konum gömme) kullanılıyor.

**Qwen3-VL:** SigLIP-2 kodlayıcı, dil tarafında Qwen3 (235B-A22B'ye kadar yoğun ve MoE), 256K bağlam. Derste üç yenilik öne çıkıyor:

- **Interleaved MRoPE:** Zaman/genişlik/yükseklik eksenlerini düşük ve yüksek frekans bantlarına karışık dağıt (`t w h t w h ...` yerine `t t t w w w h h h`).
- **Açık video zaman damgaları** (konum gömmesi yerine ayrı token olarak).
- **Karekök normalizasyonlu token başına kayıp:** Metin ve çok modlu veriyi dengelemek için; video örnekleri uzun, baskın olmasın.

Son maddenin sayısal sezgisini kendim kurdum (bu, benim yorumum: Her token'a `1 / sqrt(n)` ağırlığı, `n` o örneğin token sayısı). 200 token'lık bir metin örneği ile 20000 token'lık bir video örneğini karşılaştır:

| Ağırlıklandırma | Metin örneğinin payı | Video örneğinin payı |
|---|---:|---:|
| Her token eşit (ham toplam) | %1,0 | %99,0 |
| `1/sqrt(n)` ağırlıklı | %9,1 | %90,9 |
| Örnek başına ortalama (`1/n`) | %50 | %50 |

Karekök, iki uç arasında bir orta yol: Uzun örnekler hâlâ daha çok ağırlık taşıyor ama tamamen ezmiyor. (Derste bu yöntem sadece bir cümleyle anlatılıyor; formülü böyle olduğunu varsayıyorum.) Ayrıca **DeepStack** ile görsel bilgi dil modelinin birden çok katmanına enjekte ediliyor; ön eğitim 4 aşama (8K, 32K, 256K uzunluklarında). Derse göre sonuçlar "SOTA", ama "veri çalışması çok, ayrıntı az".

## Chameleon: her şeyi ayrık token yapmak

Şimdiye kadarki VLM'ler görüntüyü kodlayıp dile enjekte ediyordu; dezavantaj: **görüntü üretemezler** (difüzyon gerekir). Chameleon'un fikri: Her şeyi ayrık token'a çevir, böylece görüntüleri hem anlayıp hem üretebilirsin, tek bir otoregresif model olarak.

Bunun için VQ-VAE: Görüntüyü ayrık bir kod defterine eşle, geri çözüp yeniden oluşturma kaybını minimize et. Derste: **512 x 512 görüntü 1024 token**, kod defteri boyutu **8192**. Hesap:

```
1024 token = 32 x 32 ızgara      (yani yama/kenar = 512 / 32 = 16 piksel)
log2(8192) = 13 bit / token
1024 x 13 = 13312 bit  ~  1,6 KB
Ham görüntü: 512 x 512 x 3 x 8 = 6.291.456 bit
Oran: ~ 473 kat sıkıştırma
```

Bu kadar büyük bir sıkıştırmanın bedeli: Derste sorunun adı konuyor, "ayrıklaştırma bilgi kaybettirir, OCR'ı düşün." Eğitim: Aşama 1 (%80) büyük ölçekli denetimsiz (2,9T metin, 1,5T metin/görüntü, 400B iç içe metin/görüntü token'ı), aşama 2 (%20) aşama 1'in yarısı + yüksek kaliteli veri. **Kararlılık** sorunu: Metin token'larının entropisi düşük, görüntü token'larınınki yüksek; bu, norm büyümesi ve logit kaymasına yol açıyor. Çözümler: **QK norm** ve **z-loss** düzenlileştirmesi.

## Hangi yaklaşım ne zaman? (benim özetim)

| Yaklaşım | Güçlü yanı | Zayıf yanı |
|---|---|---|
| Kodlayıcı + projektör (LLaVA, Qwen-VL) | Anlama çok iyi, hazır kodlayıcıyı kullanır | Görüntü üretmez; çözünürlük = token maliyeti |
| Ayrık token (Chameleon) | Anlama ve üretim tek modelde, zarif | Bilgi kaybı (ince yazı), eğitimi zor |

Dersin özet maddeleri de aynı yönde: Anlama ve üretim farklı şeyler isteyebilir (anlam ile ince ayrıntı), görüntü ve video (düşük bilgi yoğunluğu) ile metin dengesi eğitim kararlılığı için önemli, ve üretim için sürekli kodlayıcılar + Transformer + difüzyon modelleri.

## Pratik kontrol listem

| Soru | Neden |
|---|---|
| Görüntü kaç token? | Bağlam ve maliyet bütçesi |
| Küçük yazı okunacak mı? | Çözünürlüğü kırpma/küçültme kaybettirir |
| Çok görüntü/video var mı? | Kare başına token sayısını düşür |
| Görüntü üretmem gerekiyor mu? | Kodlayıcı yaklaşımı tek başına yetmez |
| Metin ile görsel veri dengesi? | Uzun örnekler kaybı domine eder |

## Sonuç

1. **Çözünürlük bir token bütçesi kararıdır.** 336 piksel 576 token, kenar iki katına çıkınca token dört katına çıkıyor.
2. **CLIP/SigLIP, iki modaliteyi aynı uzaya koyar;** fark kayıpta: Tüm batch'e karşı softmax ve bağımsız sigmoid.
3. **VLM şablonu basit:** Kodlayıcı + projektör + dil modeli. Asıl emek veri düzenlemesinde.
4. **Üretim ve anlama aynı kodlamayı istemeyebilir.** Chameleon'un zarafetinin bedeli bilgi kaybı.

Bu yazıdaki token hesapları (576, 2304, 1014, 13 bit/token vb.), CLIP/SigLIP küçük örnekleri ve karekök ağırlık tablosu öğretmek için benim kurduğum aritmetik; derste verilen sonuçlar değil. Dersin söyledikleri ise betikteki metinden aktarıldı; makale sonuçlarını ayrıca doğrulamadım.
