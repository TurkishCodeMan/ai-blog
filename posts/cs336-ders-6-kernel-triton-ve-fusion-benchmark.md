---
title: "CS336 Ders 6: Önce Ölç, Sonra Kernel Yaz: Benchmark, Profiler, torch.compile ve Triton"
date: "2026-12-07"
excerpt: "Fusion gerçekten kaç kat hızlandırıyor, elle yazılmış bir Triton kernel PyTorch'u geçebilir mi? Stanford CS336 altıncı ders ve kendi RTX 4090 ölçümlerim: matmul ölçekleme, GELU fusion, Triton softmax, row sum ve matmul+ReLU."
tags: ["GPU", "CS336", "Triton", "Benchmark", "torch.compile", "Kernel"]
published: true
---

# CS336 Ders 6: Önce Ölç, Sonra Kernel Yaz: Benchmark, Profiler, torch.compile ve Triton

Bir önceki derste fusion'ın, tiling'in, coalescing'in neden hızlandırdığını anlatan güzel bir hikaye dinledim. Ama hikaye ile ölçüm aynı şey değil. "Fusion 5 kat hızlandırır" cümlesi, kendi kartımda kendi kodumla çalıştırana kadar benim için sadece bir iddia. Altıncı ders tam bunu yapıyor: Önce nasıl doğru ölçeceğimizi, sonra `torch.compile`'ın ne yaptığını ve en sonunda elle Triton kernel'ları yazmayı gösteriyor.

Bu yazı hem dersin notları hem de bu dersin kodunu kendi makinemde çalıştırdığımın kaydı. Ölçümlerimin hepsi tek bir RTX 4090 üzerinde (notebook'umdaki özette de böyle geçiyor) ve notebook'umdaki çıktılardan alındı; "kendi ölçümüm" dediğim her sayı oradan. Derste vurgulananlarla kendi hesaplarımı da ayırmaya çalışacağım. Bir de dürüst bir not: Dersin başlığında XLA da geçiyor ama elimdeki ders kodunda XLA bölümü yok; ders Triton ve `torch.compile` ağırlıklı ilerliyor. XLA hakkında bu yazıda bir şey iddia etmeyeceğim.

Formüller düz metin kod bloklarında.

## Tarif: Ölç, değiştir, tekrar ölç

Dersin ilk slaytı bir tarif: Kodu benchmark ve profile et, değişiklik yap, tekrar benchmark ve profile et. İkisi farklı şeyler:

- **Benchmark:** Duvar saati süresi. Uçtan uca süreyi verir, zamanın nereye gittiğini söylemez. Uygulamaları karşılaştırmak ve ölçeklemeyi anlamak için iyi.
- **Profiler:** Hangi kernel'ların ne kadar çalıştığını gösterir.

### GPU'da doğru ölçmek

Derste vurgulanan üç şey: Isınma (warmup) çünkü ilk çalıştırmalar derleme ve bellek ayırma yüzünden yavaş, `torch.cuda.synchronize()` çünkü GPU işleri asenkron, ve zamanlama için CUDA event'leri çünkü CPU ek yükünü yakalamak istemiyoruz. Notebook'ta kullandığım fonksiyonun iskeleti:

```python
def benchmark(run, num_warmups=5, num_trials=10):
    for _ in range(num_warmups):
        run()
    torch.cuda.synchronize()
    times = []
    for _ in range(num_trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))   # ms
    return sum(times) / len(times)
```

`synchronize()`'ı unutursan, sadece kernel'ı kuyruğa atma süresini ölçersin ve inanılmaz hızlı sonuçlar görürsün. Bu klasik bir tuzak.

## Matmul ölçekleme: Roofline'ı kendi kartımda görmek

Notebook'umda bf16 kare matmul'u 256'dan 8192'ye kadar ölçtüm. Süreyi TFLOPS'a çevirmek için `2 * N^3` FLOP kullandım (her çarpım-toplama 2 FLOP):

```
TFLOPS = 2 * N^3 / (süre_saniye * 1e12)
```

| N | Süre | TFLOPS (kendi ölçümüm) |
|---:|---:|---:|
| 256 | 16,9 µs | 1,98 |
| 512 | 17,8 µs | 15,06 |
| 1.024 | 25,3 µs | 84,94 |
| 2.048 | 148,6 µs | 115,62 |
| 4.096 | 909,2 µs | 151,16 |
| 8.192 | 6.731,5 µs | 163,34 |

Tablodaki TFLOPS değerlerini ham süreler üzerinden yeniden hesapladım, uyuşuyor. Notebook'umdaki özette RTX 4090'ın teorik tepesi 165,2 TFLOPS olarak geçiyor; 163,34 bunun yaklaşık %98,9'u. Tepe değeri ben ölçmedim, notebook'taki rakam olarak alıyorum.

Tablonun hikayesi tam bir roofline hikayesi, bir ince ayrıntıyla. Ders 5'teki `yoğunluk = N/3 FLOP/bayt` formülüne göre, 4090 için dirsek yaklaşık `165,2e12 / 1008e9 = 164 FLOP/bayt` (bant genişliği 1008 GB/s kamuya açık spesifikasyondan, kaynak dosyalarımda yok), yani teorik olarak N > 492 civarı hesap sınırlı olmalı. Ama ölçümde N = 512 sadece 15 TFLOPS verdi, tepenin onda biri. Neden?

Cevabı aynı notebook'ta, Nsight Systems ile aldığım profilde. Aynı N = 256 matmul için:

- Python tarafından ölçülen süre: 16,9 µs
- Nsight'ın raporladığı gerçek GPU kernel süresi: 3,39 µs (ortanca)

Yani ölçtüğüm sürenin yaklaşık 13,5 µs'si kernel başlatma ve Python/CPU gecikmesi. Kernel süresine göre hesaplarsam:

```
2 * 256^3 / 3,39e-6 = 9,9 TFLOPS      (ölçülen 1,98 TFLOPS yerine)
```

Bu iki bulgu birlikte şunu söylüyor: Küçük matmul'larda GPU'yu yavaşlatan şey bellek değil, sabit bir gecikme tabanı. Tablodaki ilk üç satır neredeyse düz (16,9 / 17,8 / 25,3 µs) çünkü süre hesaptan değil bu tabandan geliyor. Derste de bu gözlem var: "Boyut küçükken süre kabaca sabit, sonra kübik ölçekleme." Roofline'ın dirseği bu yüzden sadece bayt sayarak bulunamaz.

### FP32'ye karşı BF16

Notebook'umda 4096 x 4096 için FP32 yaklaşık 2,33 ms (kabaca 59 TFLOPS), bf16 ise 0,909 ms (151 TFLOPS). Oran 2,56 kat. FP32'de standart CUDA çekirdekleri çalışırken bf16'da tensor core'lar devreye giriyor. Ek olarak notebook'umun ilk hücrelerinde 2048 x 2048 için `torch.utils.benchmark` ile aldığım bir karşılaştırma var: FP32 327,2 µs, FP16 111,7 µs, yani 2,93 kat. Bu ikinci ölçümü hangi GPU'da aldığımdan emin değilim (cihaz belirtmemişim), bu yüzden onu sadece "yön doğru" diye anıyorum, 4090'a ait sayı gibi kullanmıyorum.

### Profiler ne gösteriyor

Aynı profilde cuBLAS'ın boyuta göre farklı kernel seçtiğini görüyoruz. Ders de aynısını söylüyor: Kernel isimleri uygulama hakkında ipucu veriyor, örneğin `cutlass` NVIDIA'nın doğrusal cebir kütüphanesi, `f32` hassasiyet, `64x64x16` karo şekli (Ders 5'teki tiling'in kendisi). Benim 4096 profilimde `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nn_align8` kernel'ı toplam GPU süresinin yaklaşık %97'sini aldı (10 çağrıda ortalama 909 µs), 1024 için `ampere_bf16_s16816gemm_bf16_128x64...`, 256 için bir WMMA kernel'ı seçilmiş. İsimdeki `align8` hizalama ile ilgili, bu da Ders 5'teki alignment anlatısına bağlanıyor.

Bir de küçük bir doğrulama: Dersin occupancy örneğini notebook'ta çalıştırdım. Block başına 128 thread, thread başına 160 register, SM'de 65.536 register ve en fazla 64 warp:

```
register / block = 128 * 160 = 20.480
sığan block      = 65.536 // 20.480 = 3
warp             = 3 * 128 / 32 = 12
occupancy        = 12 / 64 = 0,1875
```

Çıktım 0,1875. Dersin notu: Düşük occupancy tek başına kötü değil, her thread daha çok iş yapıyorsa (thread coarsening) sorun olmayabilir.

## GELU: Fusion'ın bedelini ölçmek

Ders GELU'yu üç şekilde karşılaştırıyor: PyTorch operatörleriyle elle yazılmış (naive), yerleşik `F.gelu` ve naive fonksiyonun `torch.compile` edilmiş hali. Naive tanh-yaklaşımı:

```
gelu(x) = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3) ))
```

Naive kodda yaklaşık sekiz ayrı eleman bazlı işlem var (pow, 0.044715 ile çarpma, toplama, sabitle çarpma, tanh, 1 ile toplama, 0.5 * x, son çarpma) ve her biri ayrı bir kernel. Kendi ölçümlerim (bf16, ms):

| Boyut | Naive | Yerleşik | Compiled | Naive / Compiled |
|---|---:|---:|---:|---:|
| 1024 x 1024 | 0,0541 | 0,0129 | 0,0464 | 1,17x |
| 2048 x 2048 | 0,0515 | 0,0112 | 0,0524 | 0,98x |
| 4096 x 4096 | 0,4292 | 0,0770 | 0,1034 | 4,15x |
| 8192 x 8192 | 2,6217 | 0,2965 | 0,3229 | 8,12x |

Önce kenarlardaki iki satıra bakalım: 1024 ve 2048'de naive süre 0,05 ms civarında düz. Sekiz kernel başlatma maliyeti burada hakim (matmul'daki gecikme tabanının aynısı), `torch.compile` da bir kazanç sağlamıyor çünkü zaten bellek değil başlatma darboğaz. Büyük boyutlarda fusion kazancı açık: Kernel başına başlatma maliyeti gizlendi ve bellek trafiği ağır bastı.

### Trafiği saymak

Derste fusion'ın mantığı: Naive implementasyonda çok sayıda kernel var ve her biri HBM'den okuyup yazıyor. Yerleşik ve compiled versiyonlarda tek kernel, tek HBM okuması ve tek yazması var. Derste ayrıca compiled kernel'ın bir Triton kernel'ı olduğu söyleniyor. Bunu sayıya dökeyim (kendi hesabım):

```
Tensör boyutu (bf16): 4096*4096*2 bayt = 33,5 MB
Fused sınır          : 1 okuma + 1 yazma = 67 MB   -> 1008 GB/s'de 66,6 µs
Naive                : 8 kernel, toplam 10 okuma + 8 yazma = 18 tensör geçişi
                       18 * 33,5 MB = 604 MB       -> 1008 GB/s'de 0,60 ms
```

Karşılaştır:

| | 4096 hesap alt sınırı | 4096 ölçülen | 8192 alt sınır | 8192 ölçülen |
|---|---:|---:|---:|---:|
| Yerleşik (fused) | 66,6 µs | 77,0 µs | 266 µs | 296,5 µs |
| Naive (18 geçiş) | 0,60 ms | 0,429 ms | 2,40 ms | 2,62 ms |

Yerleşik GELU bu çalıştırmada bant genişliği sınırının %86-90'ına ulaşıyor: Kernel bellek sınırlı ve tavana yakın. (Aynı kernel'ın başka bir çalıştırmada çok daha hızlı ölçüldüğünü aşağıda tartışıyorum.) 8192'de naive de hesap sınırına yakın (0,91 oranında). Ama 4096'da naive, hesapladığım HBM sınırından daha hızlı çıkmış (0,429 ms, 0,60 ms'nin altında). Bu ölçüm hatası mı? Benim açıklamam bir hipotez, doğrulamadım: 4090'da 72 MB civarı L2 cache olduğunu hatırlıyorum (kamuya açık değer, kaynak dosyalarımda yok). 33,5 MB'lık ara tensörler L2'ye sığıyor olabilir, yani ara sonuçların bir kısmı HBM'e hiç gitmiyor. 8192'de tensör 134 MB, L2'ye sığmıyor ve ölçüm hesaplanan HBM sınırına yaklaşıyor. Bu hipotez gözlemle uyumlu ama başka açıklamalar da olabilir.

Bir uyarı daha: Notebook'umda GELU profilinin altına yazdığım özet ("30'dan fazla kernel, 2,30 ms, compiled 0,35 ms, 6,5x") yukarıdaki tabloyla birebir tutmuyor, bunlar başka bir profil çalıştırmasından (5 tekrarlı toplamlardan) geldi. Bu yazıda yalnızca tablodaki benchmark sayılarını kullanıyorum.

> Fusion'ın kazancı, kernel başına başlatma maliyetini ve ara tensörlerin HBM trafiğini yok etmesinden geliyor. Tensör küçükse birincisi, büyükse ikincisi baskın.

## Triton: Thread yerine block düşünmek

Derste verilen karşılaştırma: CUDA'da her thread'in ne yapacağını yazıyorsun (ince kontrol, ama shared memory gibi şeyleri kendin yönetiyorsun). Triton'da (OpenAI) her thread block'unun ne yapacağını yazıyorsun. Derste vurgulanan çerçeve: Veriyi shared memory'ye yükle, üzerinde çalış (fusion), global belleğe geri yaz. Triton `PTX`'e (GPU assembly) derleniyor.

### Eleman bazlı: GELU

Her program (block) 1024 eleman işliyor. Kernel'ın özü:

```python
@triton.jit
def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x32 = x.to(tl.float32)                      # yükselt (upcast)
    a = 0.79788456 * (x32 + 0.044715 * x32 * x32 * x32)
    e = tl.exp(2.0 * a)
    y = 0.5 * x32 * (1.0 + (e - 1.0) / (e + 1.0))   # tanh(a) = (e^2a - 1)/(e^2a + 1)
    tl.store(y_ptr + offsets, y.to(x.dtype), mask=mask)
```

Üç ayrıntı: `mask` tensörün sonunu aşmamak için. `tl.tanh` yoktu (dersin sürümünde), bu yüzden `tanh(a) = (e^(2a) - 1) / (e^(2a) + 1)` kimliğini kullanıyoruz. Ve notebook'umda bf16 girdiyi hesaptan önce fp32'ye yükseltip sonuçta bf16'ya indiriyorum: `exp`, `sum` gibi işlemlerde taşma ve yuvarlama hatasını sınırlamak için (bu kural notebook'umdaki özetten, dersin kendisinde değil).

### Satır bazlı indirgeme: Softmax

Ders önce naive softmax'ın bellek hesabını çıkarıyor (M satır, N sütun):

```
max al            : MN okuma,       M yazma
max'ı çıkar       : MN + M okuma,   MN yazma
exp               : MN okuma,       MN yazma
satır toplamı     : MN okuma,       M yazma
böl               : MN okuma,       MN yazma
Toplam            : 5MN + M okuma,  3MN + 2M yazma
```

İdeal durumda MN okuma ve MN yazma yeter. Ders bunun "4 kat hızlanma" olabileceğini söylüyor. Kendi kontrolüm: M = N = 4096 için `(5MN + M + 3MN + 2M) / (2MN)` yaklaşık 4,0. Evet, 4.

Triton kernel'ında her block bir satırı alıyor: Satırı yükle, maksimumu çıkar (sayısal kararlılık), exp al, topla, böl, yaz. Satır block'a sığdığı için indirgeme block içinde, Triton tarafından yapılıyor. `BLOCK_SIZE = triton.next_power_of_2(N)`.

### Satır block'a sığmıyorsa: Row sum

Derste: Satır 4096 sütun ama block 1024 ise satırı karolara (burada 4) böl, her thread karo karo dolaşıp kısmi toplam biriktirsin, sonunda biriktiriciler üzerinde son bir indirgeme yap. Bu "bebek tiling": Aynı yapı matmul'daki K döngüsünün de temeli ve FlashAttention'daki karo karo ilerlemenin habercisi. Kod olarak:

```python
acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
for start in range(0, N, BLOCK_SIZE):
    cols = start + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row * N + cols, mask=cols < N, other=0.0)
    acc += x.to(tl.float32)
result = tl.sum(acc, axis=0)
```

### Matmul + ReLU

Derste önce naive yaklaşım: Her (m, n) için k boyunca A[m,k] ve B[k,n]'yi HBM'den oku, çarp, topla. Darboğaz `M*K*N` okuma, aritmetik yoğunluk O(1). Shared memory ile her şeyi bir kerede yüklemek ideal ama sığmaz. Tiling: C'yi çıktı karolarına böl, her karo için A ve B karolarını sırayla shared memory'ye yükle, çarp, biriktir. Yoğunluk `O(tile_size)`. Bonus: Aktivasyon (GELU, ReLU) karonun sonunda, sonuç belleğe yazılmadan uygulanabilir. Bu da fusion.

Benim kernel'ımda `BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32`, FP32 akümülatör ve `tl.dot` (tensor core). Her block bir 64 x 64'lük çıktı karosu hesaplıyor.

## Hız karşılaştırması: Elle yazdığım kernel kazanıyor mu?

İşte merak ettiğim kısım. Kendi ölçümlerim (bf16, 4096 x 4096):

| Operasyon | PyTorch | Triton (benim kernel'ım) | PyTorch / Triton |
|---|---:|---:|---:|
| GELU | 0,0263 ms | 0,0348 ms | 0,76x |
| Softmax | 0,0652 ms | 0,0373 ms | 1,75x |
| Matmul + ReLU | 0,9528 ms | 0,9351 ms | 1,02x |

Üç satır, üç farklı hikaye:

**GELU (0,76x, Triton yavaş).** Yerleşik GELU zaten tek bir fused kernel; benim Triton kernel'ım ise sadece onu yeniden yazıyor. Fusion kazancı zaten alınmış, elde kalan şey yerleşik kernel'ın daha iyi vektörleştirmesi, birim başına işi, `exp` ile tanh'ı elle kurmanın maliyeti gibi ince ayarlar. Burada dikkat çeken bir tutarsızlık var: Bu tablodaki 0,0263 ms ile GELU tablosundaki yerleşik 0,0770 ms aynı boyut ve aynı cihaz için, ama ayrı çalıştırmalarda ölçüldü. 0,0263 ms demek 67 MB'ı 26 µs'de taşımak, yani yaklaşık 2,5 TB/s. Bu, 4090'ın HBM bant genişliğinin (yaklaşık 1 TB/s) çok üstünde; veri o çalıştırmada büyük olasılıkla L2'den servis edildi (yukarıdaki L2 hipotezimle uyumlu, ama yine doğrulamadım). Sonuç: Tek bir sayıyı mutlak gerçek gibi almak yanıltıcı, bu yüzden iki tabloyu birbiriyle kıyaslamıyorum, her tablonun kendi içindeki oranlara bakıyorum.

**Softmax (1,75x, Triton hızlı).** Dikkat: Burada karşılaştırdığım şey naive_softmax değil, `torch.softmax`. Yani Triton'un kazancı "fusion yok sayılırken" değil, PyTorch'un kendi kernel'ına karşı. Bunun makul bir açıklaması Triton kernel'ının tüm satırı bir kez okuyup bir kez yazması. Ama tam sebebini profil almadan söyleyemem; PyTorch'un kernel'ı bu şekil ve veri tipinde bu kadar iyi optimize olmayabilir.

**Matmul + ReLU (1,02x, pratikte başa baş).** Burada kendime bir tahmin yaptırdım: PyTorch matmul sonucunu HBM'e yazıp ReLU için tekrar okuyup tekrar yazıyor. Fusion bu iki geçişi yok eder: `2 * 4096 * 4096 * 2 bayt = 67 MB`, 1008 GB/s'de yaklaşık 66,6 µs, yani 953 µs'lik işin yaklaşık %7'si. Ölçülen fark ise 0,9528 - 0,9351 = 17,7 µs, yaklaşık %2. Tahminin üçte biri kadar. Sebepleri burada deneyle ayıramıyorum: Triton matmul'ım cuBLAS'tan biraz yavaş olabilir (ve kazancı yutar), ya da ReLU'nun okuması L2'den gelmiştir. Ama ana mesaj sağlam: Matmul zaten hesap sınırlı olduğu için epilogue fusion'ın mutlak kazancı küçük. Büyük kazanç, GELU örneğindeki gibi bellek sınırlı zincirlerde.

> Elle yazdığım Triton kernel'ı PyTorch'u her zaman geçmiyor, ve geçmesi gerekmiyor. Fused bir zincirin neden hızlı olduğunu anlamak için kernel yazmak değerli; üretimde ise yerleşik ya da `torch.compile`'ın ürettiği kernel çoğu zaman yeterli.

Bu sonuçları genelleştirmeyin diye bir uyarı: Her ölçüm tek boyutta (4096 x 4096), tek veri tipinde (bf16), tek kartta ve kısa tekrarla (10 deneme) alındı. Ciddi bir "Triton PyTorch'tan şu kadar iyi/kötü" iddiası için daha geniş bir tarama gerekir.

## Derse göre toplanan özet

Dersin kendi özeti (kısaltarak):

- Programlama modelini bil (PyTorch, Triton, PTX), doğruluk için.
- Donanımı anla (SM'ler, warp'lar, occupancy, bank conflict'ler), performans için.
- Ölçekleme için benchmark, nelerin ne kadar çalıştığını görmek için profile et.
- Triton'da block düşün: Shared memory'ye oku, işini yap (fusion), HBM'e yaz.
- Örnekler: GeLU (eleman bazlı), softmax (satır bazlı), row sum (bebek tiling), matmul (tiling).

## Benim çıkarımlarım

1. **Küçük işlerde gecikme tabanı hakim.** 256 x 256 matmul'da Python tarafında 16,9 µs ölçtüm, Nsight 3,39 µs gösterdi. Benchmark ve profile birlikte kullanılmadıkça "GPU yavaş" ile "başlatma yavaş" ayrılamıyor.
2. **Fusion kazancı boyuta bağlı.** GELU'da 1024-2048'de neredeyse hiç fark yok, 8192'de naive 8 kat yavaş. Sebebi: Büyük tensörlerde ara sonuçlar HBM'e gidiyor.
3. **Bellek sınırlı bir kernel'ın hızını bayt sayarak tahmin edebilirsin.** Yerleşik GELU, ilk çalıştırmamda hesapladığım HBM sınırının %86-90'ına geldi. Tahmin tutmadığında (naive 4096 örneği) bu bir ipucu: Cache gibi bir şey devrede olabilir.
4. **Matmul'da fusion mütevazı kazanç verir.** Zaten hesap sınırlı.
5. **Triton, GPU'yu "block düzeyinde" düşünmeyi öğretiyor.** Ders 5'teki tiling, coalescing ve fusion'ın hepsi aynı kernel'ın içinde bir araya geliyor. Bir sonraki derste konu, tek GPU'dan çıkıp birden fazla GPU'ya dağıtmak.
