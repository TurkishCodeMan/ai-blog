---
title: "CS336 Ders 5: GPU Neden Bazen Çok Hızlı, Bazen Yavaş? Roofline, Tiling ve Wave Quantization"
date: "2026-12-07"
excerpt: "Aynı FLOP sayısına sahip iki iş neden çok farklı sürede bitiyor? Stanford CS336 beşinci dersin notları: GPU mimarisi, compute intensity, fusion, recomputation, coalescing, tiling, wave quantization ve FlashAttention'ın online softmax numarası."
tags: ["GPU", "CS336", "Performance", "FlashAttention", "Systems"]
published: true
---

# CS336 Ders 5: GPU Neden Bazen Çok Hızlı, Bazen Yavaş? Roofline, Tiling ve Wave Quantization

Bir matris çarpımı yazdın ve boyutu 1792'den 1793'e çıkardın. Hesap miktarı neredeyse hiç değişmedi, ama süre belirgin biçimde sıçradı. Ya da elinde aynı FLOP sayısına sahip iki işlem var ve biri ötekinden kat kat yavaş. "GPU'nun kafası karışık" demek kolay, ama bu davranışların hepsinin bir açıklaması var.

Bu yazı, Stanford CS336 (Spring 2026) beşinci dersin notları. Dersin amacı slaytta açıkça yazıyor: CUDA ve GPU'ları "az büyülü" hale getirmek, GPU'ların ne zaman yavaşladığını ve hızlı algoritmaların nasıl yazıldığını anlamak. Ben her formülün neden orada olduğunu ve nerede yanıltabileceğini anlatmaya çalışacağım. "Derste vurgulanan" dediğim yerler slayttan, "kendi hesabım" dediklerim konuyu somutlaştırmak için benim kurduğum örnekler. Formüller düz metin kod bloklarında.

## Neden GPU'ya bu kadar önem veriyoruz?

Dersin ilk fikri: Hesaplama arttıkça dil modellerinin performansı öngörülebilir biçimde iyileşiyor (Kaplan et al. slaytı). Dolayısıyla daha hızlı donanım, daha iyi kullanım ve daha iyi paralelleştirme tek başına ilerleme sağlayabilir. Slaytlardaki tarihçe şöyle: 1980-2000'lerin Dennard ölçeklemesi, yani tek çekirdeğin hızlanması tükenmiş durumda. Onun yerine paralel ölçekleme devam ediyor ve slayta göre (Bill Dally'nin konuşması) GPU'larla 10 yılda 1000 kattan fazla ölçeklenmiş. Slaydın cümlesi:

> GPU ölçeklemesi olmadan LLM ölçeklemesi yok.

## CPU'ya karşı GPU: Gecikme mi, verim mi?

CPU az sayıda hızlı thread için optimize edilmiş: Her thread'in çabuk bitmesini istiyor (gecikme). GPU ise çok sayıda thread için, yani toplamda işlenen veri miktarı (verim, throughput) için optimize edilmiş. GPU'da çok sayıda küçük hesap birimi var, dallanma (kontrol ve cache) desteği ise çok daha az.

## GPU'nun anatomisi

Çalıştırma birimleri tarafında üç oyuncu var (slayttaki sıralamayla):

- **Thread:** İşi yapan birim. Hepsi aynı komutu farklı veriyle çalıştırıyor (SIMT).
- **Block:** Thread grubu. Her block bir SM (streaming multiprocessor) üzerinde, kendi shared memory'siyle çalışıyor.
- **Warp:** Thread'ler her zaman 32 ardışık thread'lik warp'lar halinde çalışıyor.

Bellek tarafı: Bir SM'e ne kadar yakınsa o kadar hızlı. L1 ve shared memory SM'in içinde, L2 cache çip üzerinde, global memory (HBM/DRAM) ise GPU'nun yanındaki bellek çipleri. Slayta göre SRAM (shared/cache) DRAM'den yaklaşık 100 kat pahalı ama yaklaşık 8 kat hızlı. Block'lar arası bilgi global memory'ye gidip gelmek zorunda, bu yavaş.

Altıncı dersin kodunda yer alan donanım tablosundan birkaç satır (donanım değerleri derste verilen):

| | A100 | H100 | B200 |
|---|---:|---:|---:|
| SM sayısı | 108 | 132 | 148 |
| L1 + shared (SM başına) | 192 KB | 256 KB | 256 KB |
| L2 | 40 MB | 50 MB | 96-126 MB |
| HBM bant genişliği | 2 TB/s | 3,35 TB/s | 8 TB/s |
| Shared mem. bant genişliği | ~19 TB/s | ~33 TB/s | ~19 TB/s |

TPU'lar için ders şunu söylüyor: Yüksek seviyede GPU'larla benzerler: Hafif kontrol, hızlı büyük matmul birimi, hızlı bellek. GPU'da daha çok SM var, TPU'da daha az "tensor core" ama benzer matmul performansı. Farklar çip ağlarında (paralelizm dersine bırakılmış) ve TPU'da warp olmaması.

### Matmul özel ve çok hızlı

Tensor core'lar, V ve T serisiyle gelen özel matris çarpım devreleri. Slayt: Matmul'lar diğer kayan nokta işlemlerinden 10 kattan fazla hızlı. Üstelik FLOP'lar bellekten daha hızlı büyüyor ("memory wall"), yani hesap birimlerini veriyle beslemek zorlaşıyor. Dersin kısa özeti: Bellek hiyerarşisine saygı göstermeden hızlı kod yazamazsın.

## Roofline: Hesap mı sınırlıyor, bellek mi?

Slaytlardaki ana soru: Bellek darboğazından nasıl kaçınırız? Bunun ölçüsü **aritmetik yoğunluk** (compute intensity):

```
yoğunluk = FLOP sayısı / taşınan bayt sayısı
```

Bir kernel'in süresi kabaca `max(hesap süresi, bellek süresi)`. Yoğunluk düşükse bellek, yüksekse hesap belirleyici. Dönüm noktası donanımın `tepe FLOP / bant genişliği` oranı (roofline'ın "dirseği").

Kendi hesabım: H100 için bant genişliği 3,35 TB/s (derste verilen tablo). Tepe yoğun bf16 değerini ise derste değil, kamuya açık H100 SXM spesifikasyonundan aldım: yaklaşık 989 TFLOPS (bu rakamı kaynak dosyalarımda doğrulamadım, "bilinen değer" olarak al).

```
dirsek = 989e12 / 3.35e12 = yaklaşık 295 FLOP/bayt
```

Yani H100'de bir işlemin hesap sınırlı olması için taşınan her bayta karşılık yaklaşık 295 FLOP yapması gerekiyor.

### Örnek 1: ReLU, bellek sınırlı

Derste verilen örnek: Vektör üzerinde elementwise ReLU.

```
float32: 1 okuma + 1 yazma = 8 bayt, 1 FLOP  ->  8 bayt/FLOP
float16: 1 okuma + 1 yazma = 4 bayt, 1 FLOP  ->  4 bayt/FLOP
```

(Slayttaki sayım basitleştirilmiş: Karşılaştırma işlemini 1 FLOP sayıyor.) Düşük hassasiyet "daha az bit, taşınacak daha az şey" demek, yani yoğunluk artıyor. H100 üzerinde kendi hesabım:

```
fp32 ReLU: 1/8 FLOP/bayt * 3,35 TB/s = 0,42 TFLOPS   (tepenin yaklaşık %0,04'ü)
fp16 ReLU: 1/4 FLOP/bayt * 3,35 TB/s = 0,84 TFLOPS
```

ReLU ne kadar zeki yazılırsa yazılsın GPU'nun hesap gücünün binde birini bile kullanamaz. Süreyi bellek belirler.

### Örnek 2: Kare matmul, hesap sınırlı

N x N matris çarpımı (bf16, 2 bayt/eleman). Her matris bir kez okunup sonuç bir kez yazılırsa (ideal durum):

```
FLOP  = 2 * N^3
bayt  = 3 * N^2 * 2 = 6 * N^2
yoğunluk = 2 N^3 / (6 N^2) = N / 3  FLOP/bayt
```

| N | Yoğunluk (FLOP/bayt) |
|---:|---:|
| 256 | 85 |
| 1.024 | 341 |
| 4.096 | 1.365 |
| 8.192 | 2.731 |

H100'ün dirseği olan 295'i aşmak için `N/3 > 295`, yani N > yaklaşık 886. Bu yüzden büyük matris çarpımları hesap sınırlı, küçükleri bellek (ve gecikme) sınırlı. İşte "neden büyük matrisler daha verimli?" sorusunun ilk cevabı.

Burada bir uyarı: Bu "ideal" hesabı gerçekçi okumak lazım. N/3 değeri her matrisin tam bir kez okunduğunu varsayıyor. Ders bunun nasıl gerçekleştirileceğini, yani tiling'i, aşağıda anlatıyor. Ayrıca küçük boyutlarda kernel başlatma gecikmesi gibi sabit maliyetler roofline'ın tahmin ettiğinden çok daha kötü sonuç verebilir; bunu bir sonraki yazıda kendi ölçümlerimde göreceğiz.

## GPU'yu hızlandıran altı fikir

Dersin slaytlarındaki sıralama: Control divergence, düşük hassasiyet, operator fusion, recomputation, coalescing ve tiling. Notlarımdaki özet tarifi ("recipe") ise şöyle: Bellek erişimini azalt (coalescing, fusion), belleği shared memory'ye taşı (tiling), belleği hesap ya da doğrulukla takas et (quantization, recomputation).

### 1. Control divergence: Bellek sorunu değil

Bir warp'taki 32 thread aynı komutu çalıştırır. `if A else B` yazdığında thread'ler farklı dallara giderse GPU önce A'yı (B'dekiler bekler), sonra B'yi (A'dakiler bekler) çalıştırır. Slayt: Koşullar sorun değil ama yürütme modelinden dolayı ciddi ek yük doğurabilir. Dikkat: Bu bir bellek sorunu değil, bu yüzden roofline ile açıklanmaz.

### 2. Düşük hassasiyet

Yukarıdaki ReLU örneği. Matmul tarafında tensor core'lar düşük ve karışık hassasiyette hızlanıyor. Slaytlarda FP8, MXFP8 (Blackwell; ölçek faktörleri her 32 değere bir tane) ve MXFP4 gibi sınır bölgeleri anlatılıyor; ben bunların ayrıntısına girmiyorum.

Kendi notlarımdaki pratik kural (mixed precision eğitimi):

```
Ağırlıklar ve aktivasyonlar : FP16/BF16 (bellekte)
Accumulator (birikim)       : FP32 (register'da)
Gradyanlar                  : FP16'da hesapla, FP32'de biriktir
Optimizer state             : FP32
```

Notlarıma bir uyarı da yazmışım: Sadece belirli katmanları nicelleştirmek mantıklı, son katmanı nicelleştirmek risklidir çünkü kayıplar orada çıktıya doğrudan yansır. Bu kural dersin kendisinden değil, benim çıkarımım; slaytlarda yalnızca ReLU'nun bayt/FLOP hesabı ve FP8/FP4 formatları var.

### 3. Operator fusion: Fabrika benzetmesi

Slayt (Horace He'nin benzetmesiyle): GPU bir fabrika, bellek bir depo. Her işlem arasında ürünü depoya gönderip geri çekmek saçma. Hesap ölçekleniyor, bellek ölçeklenmiyor.

Slayttaki örnek `sin^2(x) + cos^2(x)`: Saf haliyle 5 CUDA kernel'ı başlatıyor (sin, cos, iki kare alma, toplama), her biri tüm tensörü bellekten okuyup yazıyor. Beşi tek kernel'a birleştirilebilir: Tensör bir kez okunur, bir kez yazılır, aradaki her şey register'larda kalır. Derste vurgulanan: Böyle "kolay" fusion'ları `torch.compile` gibi derleyiciler otomatik yapabilir.

Kaba sayım (kendi hesabım): Her kernel tensörü 1 kez okuyup 1 kez yazsa (toplama için 2 okuma) fusion'sız yaklaşık 5 yazma ve 6 okuma, yani 11 tensör geçişi yapılıyor. Fused halde 1 okuma ve 1 yazma, 2 geçiş. Bellek sınırlı bir iş için bu kabaca 5 kat fark demek.

### 4. Recomputation: Hesabı atmak bazen kazandırır

Geri yayılımda aktivasyonları saklıyoruz. Saklamak ve geri okumak pahalı. Slayttaki örnek üst üste 3 sigmoid. Saklayan versiyon 8 bellek okuma/yazması yapıyor ve aritmetik yoğunluğu çok düşük. Aktivasyonları atıp yeniden hesaplayınca slaytın cümlesiyle:

> Hesabı atmak aslında optimal olabilir: 5/8 kat bellek erişimiyle!

Burada slayttaki 8 ve 5 sayılarını aynen aktarıyorum; sayım ayrıntısı slayttaki şekilde. Fikir şu: GPU hesapta bol, bellekte kıt. Biraz daha fazla hesap yapıp belleği rahatlatmak toplam süreyi düşürebilir. Aynı mantık, aktivasyon checkpointing'in temeli.

### 5. Memory coalescing: DRAM "burst" okur

DRAM'den bir bayt okuyamıyorsun, her okuma bir "burst" getiriyor. Slayta göre bu, satırı yavaş biçimde sense amplifier'a kopyalama adımından geliyor: Satır açma pahalı, sütun okuma ucuz. Bir warp'taki 32 thread'in erişimi aynı burst'e düşüyorsa erişim "coalesced" (birleşik) olur. Altıncı dersin notlarında verilen sayı: 128 baytlık cache line, yani 32 thread x 4 bayt.

Matmul için sonuç (slayttaki ve benim yorumum): Satır-öncelikli (row-major) matriste thread'ler satır boyunca ilerlerse bitişik adresler okuyor ve coalesced oluyor. Sütun boyunca ilerleyen thread'ler ise her biri farklı cache line'a düşer. Kendi hesabım: 4096 sütunlu fp32 matriste bir sütunu okuyan 32 thread 32 ayrı cache line çeker, coalesced durumda 1 tane yeterdi. Çekilen verinin büyük kısmı çöpe gidiyor.

### 6. Tiling: Büyük fikir

Slayttaki ifadeyle "büyük olan". Matrisi küçük karolara (tile) böl, shared memory'ye yükle, orada kullan. Çarpımı "fazlara" bölerek hesaplıyorsun: Bir A karosu ve bir B karosu yükle, kısmi toplamı hesapla, sonraki çifti yükle.

Slayttaki matematik: Tile'sız N x N matmul'da her girdi global bellekten N kez okunur. T x T karolarla her girdi global bellekten N/T kez okunur (T kez de karo içinden, yani shared memory'den). Global bellek erişiminde T katı azalma.

Kendi hesabım, N = 4096:

| Tile boyutu T | Global okuma/girdi (N/T) |
|---:|---:|
| 1 (tile'sız) | 4.096 |
| 16 | 256 |
| 32 | 128 |
| 64 | 64 |

T büyüdükçe kazanç artıyor ama karo shared memory'ye sığmak zorunda. Notlarımdaki kısıtlar: Karo shared memory'ye sığmalı, coalescing ile uyumlu olmalı, shared memory'de 32 bank var ve aynı bank'a aynı anda erişen thread'ler serileşiyor (bank conflict). Bu bank conflict'lere altıncı derste "swizzling" ile çözüm gösteriliyor.

Ve tiling'in karmaşıklıkları: Karo boyutu matris boyutunu bölmeyebilir (düşük kullanım) ve bellek hizalaması (alignment) gerekebilir, gerekirse padding yapılır.

## Matris gizemi: Wave quantization

Derse göre bölümün bu kısmı Horace He'nin yazısından. Bir kare matmul'da boyut büyüdükçe verim düzenli periyotlarla sıçrıyor. Slayttaki örnek, boyut 1792'den 1793'e çıkınca olan şey. 256 x 128'lik karo boyutuyla:

```
1792 / 256 = 7,  1792 / 128 = 14   ->  7 * 14 = 98 karo
1793 -> ceil(1793/256) = 8,  ceil(1793/128) = 15  ->  8 * 15 = 120 karo
```

A100'de 108 SM var. 98 karo tek dalgada (wave) çalışır, 120 karo çalışmaz: Önce 108, sonra 12 karo. Kendi hesabım, her karonun bir SM'e düştüğünü ve hepsinin eşit sürdüğünü varsayarak:

```
98 karo   : 1 dalga, SM kullanımı 98/108      = %90,7
120 karo  : 2 dalga, SM kullanımı 120/(2*108) = %55,6
```

Boyut sadece 1 arttı ama ikinci dalgada 96 SM boşta bekliyor. Altıncı dersteki B200 örneği aynı mantık: 148 SM'de 160 block, ilk dalga 148, ikinci 12 block; kullanım 160/296 = %54. Çözüm önerisi slaytta: Block sayısını SM sayısına bölünecek şekilde seçmek.

Bu hesap basitleştirilmiş: Gerçekte bir SM aynı anda birden fazla block taşıyabilir, karoların süresi eşit olmayabilir ve kütüphaneler boyuta göre farklı karo boyutları seçer. Gizemin tamamı tek bir sebeple açıklanmıyor; ders de zaten bu bölümde tiling hizalaması ve wave quantization'ı ayrı iki parça olarak veriyor. Ama yön doğru: Boyutu "yuvarlak" tutmak bedava performans olabilir.

## FlashAttention: Hepsini bir araya getirmek

Dersin son bölümü FlashAttention'ı bu bilgilerle açıyor. Attention 3 matmul ile arasında bir softmax. Slayt: Dao et al. makalesinin ilk şekli aslında Q, K, V çarpımının tiling'i. Zor kısım softmax: Her satırın tamamını görmeden normalleştiremezsin. Çözüm "online softmax" (Milakov ve Gimelshein 2018): Çalışan maksimumu tut, teleskopik bir toplamla ölçekle.

Kural şu: Karolar işlenirken `m` çalışan maksimum, `l` çalışan toplam olsun. Yeni karo geldiğinde:

```
m_yeni = max(m_eski, karo_maksimumu)
l_yeni = l_eski * exp(m_eski - m_yeni) + toplam( exp(karo_degerleri - m_yeni) )
```

Kendi sayısal örneğim: Satır `[1, 3, 2, 5, 4, 0]`, iki karoya bölünmüş: `[1,3,2]` ve `[5,4,0]`.

```
Karo 1: m = 3,  l = e^(1-3) + e^(3-3) + e^(2-3) = 1,5032
Karo 2: m_yeni = 5
        l = 1,5032 * e^(3-5) + ( e^0 + e^-1 + e^-5 )
          = 1,5032 * 0,1353  + 1,3746
          = 1,5781
Doğrudan hesap: sum(exp(x - 5)) = 1,5781   (aynı)
```

Nihai softmax `exp(x - 5) / 1,5781` ve tam satırı bir anda işlemekle birebir aynı sonucu verdi (ilk eleman 0,01161, dördüncü eleman 0,63369). Önemli olan, tam satırı hiç bellekte materyalize etmedik: Karo karo, shared memory'de ilerledik.

Derste özetlenen FlashAttention ileri geçişi: İç çarpımların (S) karo karo hesabı, exponential'ın fusion'ı ve softmax'ın online toplamla karo karo hesabı. Geri geçişi dersin kapsamı dışında ama slayta göre karo karo yeniden hesaplıyorlar (recomputation). Yani FlashAttention bu dersin altı fikrinden üçünü (tiling, fusion, recomputation) aynı anda kullanıyor.

## Ne öğrendim?

1. **Önce hesap mı bellek mi diye sor.** `yoğunluk = FLOP/bayt` ile dirseği karşılaştırmadan optimizasyon yapmak körlemesine. ReLU gibi işler hesap gücünün binde birini kullanır.
2. **Roofline bir üst sınır, tahmin değil.** Küçük boyutlarda gecikme ve başlatma maliyetleri, hizalama ve dalga kuantizasyonu sonucu tepeden uzak kalırsın.
3. **Bellek erişimini üç yoldan azaltırsın:** Fusion (ara sonuçları yazma), tiling (aynı veriyi yeniden okuma), coalescing (okumayı birleştirme). Dördüncü yol: Hesapla takas (recomputation, düşük hassasiyet).
4. **Boyutlar önemli.** 1792 ve 1793 arasındaki fark, karo ve SM sayılarının bölünebilirliğinden geliyor.
5. **FlashAttention sihir değil, aynı fikirlerin bileşimi.** Online softmax, tiling'in softmax'a uygulanabilmesini sağlıyor.

Bir sonraki yazıda bu fikirleri bir kez de kod ve ölçümle görüyoruz: Benchmark, profiler, `torch.compile` ve Triton kernel'ları.
