---
title: "CS336 Ders 3: Modern Transformer Neden Böyle? Pre-Norm, RMSNorm, SwiGLU, RoPE ve Hiperparametreler"
date: "2026-12-07"
excerpt: "Stanford CS336 üçüncü dersinin notları: büyük dil modellerinin ortak mimari seçimlerinin gerekçesi, d_ff ve derinlik oranlarının aritmetiği, softmax kararlılık hileleri ve GQA'nın KV cache hesabı."
tags: ["CS336", "Transformer", "RMSNorm", "SwiGLU", "RoPE", "Hiperparametreler"]
published: true
---

# Modern Transformer Neden Böyle? Pre-Norm, RMSNorm, SwiGLU, RoPE ve Hiperparametreler

Kendi Transformer'ımı yazarken her satırda aynı soruya takıldım: Bu normalizasyon neden bloğun önünde? Bu aktivasyon neden ReLU değil? `d_ff` neden tam olarak bu sayı? Orijinal makaledeki ile modern kodlardaki arasında fark var, ama kimse "neden" demiyor.

Stanford CS336'nın üçüncü dersi (Spring 2026) tam bu soruya ayrılmış. Yöntemleri şöyle: 2024-2025'te çıkan 19'dan fazla yoğun (dense) model sürümüne bakıp "hepsinde ortak olan ne, değişen ne?" diye soruyorlar. Dersin teması: Öğrenmenin en iyi yolu uygulamalı deneyim, ikinci en iyi yolu başkalarının deneyiminden öğrenmek.

Dürüstlük notu: Bu ders için kendi not defterim çok kısa (bir başlık listesi ve özet). Yazının iskeleti slaytlardan geliyor. "Derste vurgulanan" ile "benim hesabım" ayrımını açık tuttum; formülleri düz metin kod bloklarıyla yazdım, sayıları Python'da yeniden hesapladım.

## Başlangıç noktası: Orijinal ve modern varyant

| Bileşen | Orijinal Transformer | Ödevde yazdığımız varyant |
|---|---|---|
| Normalizasyon yeri | Post-norm | Pre-norm |
| Normalizasyon türü | LayerNorm | RMSNorm |
| Konum bilgisi | Sinüs/kosinüs | RoPE |
| FFN | ReLU | SwiGLU |
| Bias terimleri | Var | Yok |

Ders "bunları neden seçtik, sen ne seçmelisin?" diye soruyor. Sırayla gidelim.

## Pre-norm mu, post-norm mu?

> Derste en güçlü iddia: Pre-norm, 2024'te herkesin anlaştığı tek şey.

```
post-norm:  y = LayerNorm( x + F(x) )
pre-norm:   y = x + F( LayerNorm(x) )
```

Pre-norm'da normalizasyon ana artık (residual) yolunun dışında kalıyor. Neredeyse tüm modern modeller böyle; BERT post-norm'du, "komik istisna" olarak OPT-350M anılıyor. Slaytlardaki açıklamalar: gradyan zayıflaması (Xiong 2020) ve gradyan sıçramaları (Salazar ve Nguyen). Orijinal savunulan avantaj warmup'ı kaldırmaktı; bugünkü yorum kararlılık ve büyük ağlarda yüksek öğrenme oranı.

Benim sezgim (dersin sözü değil): Artık yolu bir otoyol. Pre-norm'da gradyanın bir kolu hiçbir normalizasyondan geçmeden giriş katmanlarına inebiliyor, yani türevde `I + dF/dx` biçimli bir terim var. Post-norm'da her blok bu yolu yeniden ölçekliyor. Kanıt değil, sezgi.

Yeni eğilim "çift norm": Artık yolunun dışında bloğun çıktısına da bir norm koymak (Grok, Gemma 2; OLMo 2 yalnızca artık dışı post-norm). Ortak payda, normalizasyonu artık yoluna sokmamak.

## LayerNorm mu, RMSNorm mu?

```
LayerNorm:  y = (x - ortalama) / sqrt(varyans + eps) * gamma + beta
RMSNorm:    y = x / sqrt( ortalama(x^2) + eps ) * gamma
```

Örnek: `x = [3, -1, 2, 0,5]`, `gamma = 1`, eps ihmal.

```
ortalama(x^2) = (9 + 1 + 4 + 0,25) / 4 = 3,5625
RMS           = 1,8875
y             = x / 1,8875 = [1,589, -0,530, 1,060, 0,265]
```

RMSNorm ortalamayı çıkarmıyor, bias eklemiyor; oranları ve işareti koruyup yalnızca ölçeği ayarlıyor.

"Daha az işlem, daha az parametre" gerekçesi ilk bakışta makul, ama ders hemen sorguluyor: Matris çarpımları FLOP ve belleğin ezici çoğunluğu. Ben de saydım: `d = 4096` için LayerNorm `2d`, RMSNorm `d` parametre; fark 4096. Milyarlık bir modelde ihmal edilebilir. Yani kazanç parametreden gelmiyor.

Dersin asıl mesajı: **FLOP'lar çalışma süresi değildir.** Normalizasyonun FLOP payı küçük, ama süredeki payı veri taşıma yüzünden daha büyük (slayttaki Ivanov ve arkadaşları 2023 grafiği). İkinci dersteki aritmetik yoğunluk fikriyle ben şöyle okuyorum: Normalizasyon bellek sınırlı bir işlem, tensörü okuyup yazmak zaman alıyor, RMSNorm bu yükü azaltıyor. RMSNorm'un hız kazancı (ve şaşırtıcı biçimde bazen kalite kazancı) Narang ve arkadaşları 2020'de görülmüş. Aynı gerekçeyle (bellek ve optimizasyon kararlılığı) çoğu modern model bias terimlerini de bırakmış.

## Aktivasyonlar: ReLU'dan SwiGLU'ya

| Aktivasyon | FFN içinde | Örnek modeller (derse göre) |
|---|---|---|
| ReLU | `max(0, x W1) W2` | Orijinal Transformer, T5, Gopher, Chinchilla, OPT |
| GeLU | `GELU(x W1) W2` | GPT-1/2/3, GPT-J, BLOOM |
| SwiGLU / GeGLU | aşağıda | LLaMA, PaLM, Mistral, OLMo, 2023 sonrası çoğu model |

Gated (GLU) varyant, aktivasyonlu kolu ikinci bir doğrusal terimle eleman eleman çarpıyor:

```
SwiGLU:  FF(x) = ( Swish(x W1) ⊗ (x V) ) W2     Swish(x) = x * sigmoid(x)
```

### Neden d_ff = 8/3 d?

Slayt: "Gated modeller d_ff'i 2/3 oranında küçültüyor." Nedeni benim türetmem:

```
klasik FFN (iki matris, d x 4d ve 4d x d):  2 * d * 4d = 8 d^2
GLU FFN (üç matris):                        3 * d * d_ff
eşitlersek:                                 d_ff = 8/3 * d
```

Yani 8/3, parametre sayısını klasik `4d`'li FFN ile aynı tutuyor. Dersin tablosunda oranlar: PaLM 4, Mistral 7B 3,5, LLaMA-2 70B 3,5, Qwen 14B 2,67, DeepSeek 67B 2,68, T5 v1.1 2,5. Örnek: `d = 4096` için `8/3 * 4096 = 10.922,7`; tam sayı değil, donanıma uygun bir değere yuvarlanıyor. Bildiğim kadarıyla LLaMA 7B 11.008 kullanıyor (bu bilgi dersten değil). Kontrol: `3 * 4096 * 11008 = 135.266.304`, klasik `8 * 4096^2 = 134.217.728`; fark yüzde 0,8.

Kanıt tarafı: Gated birimlerin "oldukça tutarlı" işe yaradığı Shazeer 2020 ve Narang 2020'de görülmüş. Ama ders uyarıyor: **GLU çalışan model için şart değil** (GPT-3 örneği; Nemotron 340B kare ReLU kullanıyor). Birinci derste anmıştım: Shazeer başarıyı açıklamak yerine "ilahi lütfa" bağlıyor; mimaride sezgi çoğu zaman deneyden geliyor.

Aynı bölümdeki iki not. Genel kural `d_ff = 4 d_model`; en uç istisna T5-11B (`d_ff = 65.536`, `d_model = 1024`, yani 64 kat), ama devamı T5 v1.1 çok standart bir 2,5 çarpanı kullanıyor, dolayısıyla 64 kat muhtemelen optimal değil. Kaplan 2020'ye göre 1-10 arasında geniş bir "havza" var. İkincisi, katmanlar seri ya da paralel olabilir:

```
seri:     h = x + Attn( LN(x) );   y = h + MLP( LN(h) )
paralel:  y = x + Attn( LN(x) ) + MLP( LN(x) )
```

Paralelde LayerNorm paylaşılıyor ve matris çarpımları birleştirilebiliyor (GPT-J, PaLM, Command R+ gibi); ders "çoğu model artık seri" diyor.

## Konum bilgisi: RoPE

Dersin çıkış fikri: Attention iç çarpımı yalnızca göreli konuma bağlı olsun.

```
< f(x, i), f(y, j) > = g(x, y, i - j)
```

Sinüs gömmesinde göreli olmayan çapraz terimler çıkıyor, mutlak gömme zaten göreli değil, göreli gömme de iç çarpım değil. Çözüm: İç çarpımlar dönmeye karşı değişmez, o halde vektörleri konumlarına göre döndür. Koordinatları ikişerli çift yapıp her çifti 2 boyutlu düzlemde döndürüyorlar. Sinüs gömmesinden farkı: Toplamsal değil, çapraz terim yok. Uygulama notu: Giriş yerine her attention işleminde Q ve K'ya uygulanıyor.

Elle doğrulama: Her konum başına 0,5 radyan döndürüp `q = k = (1, 0)` alalım. `m` konumundaki sorgu ile `n` konumundaki anahtarın iç çarpımı `cos(0,5 * (m - n))` çıkıyor:

```
(m, n) = (2, 0) -> 0,5403     (5, 3) -> 0,5403     (9, 7) -> 0,5403
(m, n) = (3, 0) -> 0,0707
```

Fark 2 olan çiftlerin sonucu aynı. 8 boyutlu rastgele vektörler ve RoPE makalesindeki standart frekanslarla (`theta_k = 10000^(-2k/d)`) da denedim: (5, 3), (105, 103) ve (1005, 1003) üçü de -1,240472 verdi; (7, 3) farklı çıktı (1,890824).

## Hiperparametreler

**Kafa sayısı ve boyutu.** Konsensüs `kafa_sayısı * kafa_boyutu = d_model`. GPT-3: `96 * 128 = 12288`, oran 1. T5: `128 * 128 = 16384`, `d_model = 1024`, oran 16. Çoğu modelin oranı 1 civarı; dersin açık itirafı: "düşük ila hiç doğrulama yok", yani gelenek.

**Derinlik ve genişlik.** Ders `d_model / n_layer` oranına bakıyor: BLOOM 205, T5 v1.1 171, PaLM 156, GPT-3/OPT/Mistral/Qwen/OLMo 3 128, Gemma 3 87, Gemma 4 61, T5-11B 33. Özet: 100-200 arası geniş bir iyi aralık, belirleyici olan sistem kaygıları. Aşırı derin modeller paralelleştirmesi zor ve gecikmesi yüksek (Tay 2021).

Benim eklediğim hesap, bu oranı parametre bütçesine bağlıyor. Katman başına parametre kabaca `12 d^2` (attention `4 d^2`, FFN `8 d^2`):

```
P ≈ 12 * L * d^2
GPT-3: 12 * 96 * 12288^2 = 173,9 milyar   (bilinen: 175 milyar)
```

`a = d / L` sabitlenirse `P = 12 d^3 / a` ve `d = (a * P / 12)^(1/3)`. P = 7 milyar için:

| Aspect ratio a | d | L |
|---:|---:|---:|
| 128 | 4211 | 32,9 |
| 64 | 3342 | 52,2 |

`a = 128` tam LLaMA 7B'nin şekline (`d = 4096`, `L = 32`) düşüyor; oranı yarıya indirince aynı bütçeyle 52 katman çıkıyor ve "derin model paralelleşmesi zor" kaygısı somut bir sayıya dönüşüyor. Bu bir doğa yasası değil, geleneksel oranın sonucu.

**Vocab.** Tek dilli modellerde 30-50 bin (GPT-2/3 50.257, LLaMA 32.000), çok dilli sistemlerde 100-250 bin (GPT-4 100.276, Qwen 152.064, Gemma 4 262.144). Bedel hesabı bende: Embedding tablosu `V * d` parametre; `d = 4096` için 32.000'de 131 milyon, 262.144'te 1,07 milyar (giriş ve çıkış bağlı değilse iki katı). Sözlüğü büyütmek hem diziyi kısaltıyor hem embedding'i şişiriyor.

**Düzenlileştirme.** İtiraz makul: Trilyonlarca token var, SGD korpusu tek geçişte görüyor, ezberlemek zor. Pratikte: Eski modeller (orijinal, GPT-2/3, OPT) dropout 0,1 kullanıyordu; yenilerde (derse göre Qwen hariç) yalnızca weight decay (örneğin LLaMA 0,1) var. Dipnot: Açık modellerde dropout çoğunlukla hiç anılmıyor. Ders, Andriushchenko ve arkadaşlarının 2023 çalışmasına atıfla weight decay'in aşırı öğrenmeyi kontrol etmek için olmadığını, öğrenme oranı takvimiyle etkileştiğini söylüyor: LM'ler hâlâ "düzenlileştiriliyor", ama etkisi öncelikle optimizasyon dinamikleri üzerinde.

## Kararlılık hileleri: Softmax'a dikkat

Ders, patlayan kayıp eğrisinden kaçınmak için softmax'a şüpheyle bakıyor: Üstel ve bölme içeriyor. İkinci dersteki sayılar burada geri geliyor:

```
exp(12) = 162.754  > fp16 üst sınırı 65.504  -> inf
exp(89)            > fp32 sınırı (~3,4e38)   -> inf
```

Bu yüzden softmax maksimumu çıkararak hesaplanıyor. `z = [1000, 1001, 1002]` için `log Z = 1002,4076` ve olasılıklar `[0,090, 0,245, 0,665]`. Ama bu hile taşmayı çözüyor, logit'lerin sürüklenmesini çözmüyor.

**Çıkış softmax'ı: z-loss.** PaLM'in hilesi (Baichuan 2, DCLM, OLMo 2/3 de kullanıyor): Kayba `log Z` kareli ceza eklemek.

```
loss = cross_entropy + alpha * (log Z)^2
```

Tüm logit'lere aynı sabiti eklemek softmax'ı değiştirmez ama `log Z`'yi değiştirir:

```
[2, 1, 0,1]        log Z = 2,417     softmax = [0,659, 0,242, 0,099]
[102, 101, 100,1]  log Z = 102,417   softmax = [0,659, 0,242, 0,099]
```

Olasılıklar aynı; `alpha = 1e-4` ile ceza 5,8e-4 ile 1,05 arasında fark ediyor. Z-loss logit'lerin keyfi kaymasını cezalandırıyor.

Kendi kodumda `weight=1e-4` ile kullanmıştım ve ilk adımda Z-Loss 0,0084 görünüyordu. Önceden tahmin edebilirdim: Başlangıçta dağılım neredeyse düzgün, sözlük 8192 ise `log Z ≈ ln(8192) = 9,01`, `(log Z)^2 ≈ 81,2`, `1e-4 * 81,2 = 0,0081`. Çıktıya çok yakın.

**Attention softmax'ı: QK norm.** Sorgu ve anahtarlar softmax'a girmeden normalize ediliyor (DCLM, OLMo 2, Gemma 2, Qwen3, OLMo 3, Gemma 4); fikir görü ve çok kipli modellerden gelmiş.

**Logit soft-capping** (Gemma): `logit' = cap * tanh(logit / cap)`. `cap = 30` için 1 -> 1,00; 10 -> 9,65; 100 -> 29,92; 1000 -> 30,00. Küçük logit'ler neredeyse değişmiyor, büyükler tavanlanıyor. Ders, performans sorunları olabileceğini de not ediyor.

## GQA ve MQA: Çıkarımın bellek sorunu

Ders aritmetik yoğunlukla anlatıyor: Eğitimde (dizi paralel) yoğunluk yüksek; üretimde (adım adım, KV cache ile) yoğunluk `O((n/d + 1/b)^-1)` ile kötü, yani GPU büyük batch olmadan aç kalıyor. MQA tek anahtar/değer kafası kullanıyor; GQA arası bir nokta ve ders onu "ifade gücü ile çıkarım verimliliği arasında bir düğme" olarak anlatıyor. Kalite etkisi: MQA'da küçük perplexity kaybı (Shazeer 2019), GQA'da düşük ya da hiç yok (Ainslie 2023).

KV cache hesabı benim: Token başına bayt `2 * katman * kv_kafası * kafa_boyutu * eleman_baytı`. 32 katman, kafa boyutu 128, bf16:

```
32 kv kafası (tam MHA):  2 * 32 * 32 * 128 * 2 = 524.288 bayt = 0,5 MiB / token
8 kv kafası (GQA):       2 * 32 *  8 * 128 * 2 = 131.072 bayt = 0,125 MiB / token

4096 token, 32 eşzamanlı dizi:  MHA 64 GiB,  GQA 16 GiB
```

Dört kat tasarruf; hem bellek hem her adımda okunan veri azalıyor. Continuous batching yazımda anlattığım bellek baskısının mimari tarafı bu. Derste ayrıca tam attention ile sliding window attention'ı iç içe geçirme (Command A'da her 4. katman tam attention) anılıyor; bunu denemedim.

## Konsensüs mü, hayatta kalma yanılgısı mı?

Dersin sonucu: Büyük modellerde mimari ve hiperparametrelerin çoğu ortak; asıl farklar konum gömmeleri, aktivasyonlar ve tokenization. Ben çekince ekliyorum: Konsensüs "kanıtlanmış en iyi" demek değil. Ders de ayırıyor: Pre-norm için güçlü kanıt, RMSNorm için net hesap kazancı, GLU için tutarlı küçük kazanç, `d_ff` oranı için biraz kanıt; kafa boyutu için "düşük ila hiç doğrulama yok", aspect ratio için sistem kaygıları belirleyici. Kapsam da yoğun modeller; mixture of experts ve hibrit mimariler sonraki derse kalıyor.

## Özet

- Modern varsayılan blok: Artık yolu dışında normalizasyon, RMSNorm, bias yok, SwiGLU/GeGLU, RoPE.
- RMSNorm'un kazancı FLOP'tan değil veri taşımadan geliyor; FLOP çalışma süresi demek değil.
- GLU'da `d_ff = 8/3 d`, parametre sayısını klasik `4d`'li FFN ile eşitliyor (`3 d d_ff = 8 d^2`).
- RoPE Q ve K'yı döndürerek iç çarpımı yalnızca göreli konuma bağlıyor; sayıyla doğruladım.
- Kafa boyutu ve aspect ratio konsensüsü çoğunlukla gelenek; `12 L d^2` ile parametre sayısını elle kontrol etmek işe yarıyor.
- Log-sum-exp taşmayı, z-loss logit kaymasını, QK norm ve soft-capping attention logit'lerini sınırlıyor.
- GQA, KV cache'i kafa sayısı oranında küçültüyor; çıkarım bellek sınırlı olduğu için doğrudan işe yarıyor.

Üçüncü ders bana şunu hatırlattı: Mimari karar verirken "ne seçeyim?" sorusundan önce "bu seçimin bedelini kim ödüyor: FLOP, bellek, kararlılık, paralelleştirme?" diye sormak gerekiyor. Sonraki derste dikkat mekanizması alternatiflerine ve mixture of experts'e geçiyoruz.
