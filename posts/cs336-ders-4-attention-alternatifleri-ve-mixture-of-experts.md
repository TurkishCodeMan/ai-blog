---
title: "CS336 Ders 4: Attention'a Alternatifler ve Mixture of Experts, Maliyeti Mimariyle Düşürmek"
date: "2026-12-07"
excerpt: "Context uzadıkça attention pahalılaşıyor, FFN katmanı ise parametre ile FLOP'u birbirine bağlıyor. Stanford CS336 dördüncü dersin notları: linear attention, Mamba-2, Gated DeltaNet, hibrit modeller, sparse attention ve MoE, hepsi sayısal örneklerle."
tags: ["LLM", "CS336", "Attention", "Mixture of Experts", "Mamba", "Architecture"]
published: true
---

# CS336 Ders 4: Attention'a Alternatifler ve Mixture of Experts, Maliyeti Mimariyle Düşürmek

Bir modeli 128 bin token'lık context ile servis etmeye karar verdiğin anı düşün. Eğitim tamam, ağırlıklar hazır. Ama iki şey canını sıkıyor: Attention'ın maliyeti context ile karesel büyüyor, KV cache de her token için biraz daha şişiyor. Öte yandan modelin kalitesini artırmak istiyorsun ve "daha çok parametre" dediğin anda her token için ödediğin FLOP da artıyor.

Stanford CS336 (Spring 2026) dördüncü ders tam bu iki maliyet kalemine bakıyor. İlk yarı attention'a alternatifler (linear attention, state space modeller, sparse attention), ikinci yarı Mixture of Experts (MoE). Bu yazı o dersin slaytlarından ve kendi ders notlarımdan çıkardıklarım. Her formülün neden orada olduğunu ve nerede yanıltabileceğini anlatmaya çalışacağım.

Küçük bir not: Yazıda "derste vurgulanan" dediğim şeyler slaytlarda geçenler. "Kendi hesabım" dediğim sayısal örnekleri ise konuyu oturtmak için ben kurdum. Formülleri düz metin kod bloğu olarak yazıyorum.

## Önce bilinen ucuz hileler

Derse göre "temel alet çantası" iki şeyden oluşuyor: Yerel (local) ve global attention'ı birleştirmek, bir de sistem mühendisliği (FlashAttention gibi). Sliding window attention'ın mantığı basit: Her token yalnızca kendinden önceki w token'a bakar. Maliyet `n*n` yerine `n*w` olur.

Kendi hesabım: n = 131.072 token, w = 4.096 için:

```
tam attention : n * n = 17.179.869.184 çift
pencereli     : n * w =    536.870.912 çift
oran          : n / w = 32
```

32 kat ucuz. Ama bedeli açık: Pencerenin dışındaki bir token'a bu katmanda doğrudan erişemezsin. Bilgi ancak katmanlar boyunca dolaylı olarak taşınır. Bu yüzden pratikte yerel katmanların arasına birkaç global katman serpiştirilir.

Derste asıl soru şuydu: Daha radikal kazanç istiyorsak ne yapacağız? Cevabın ilk durağı linear attention.

## Linear attention: Parantezin yerini değiştirmek

Standart attention (softmax'ı çıkardığımızda, yani rho = birim fonksiyon):

```
Attn(Q, K, V) = (Q K^T) V       Q, K: n x dk    V: n x dv
```

Burada `Q K^T` bir `n x n` matris ve maliyeti `n^2 * dk`. Hile şu: Matris çarpımı birleşmeli, yani

```
(Q K^T) V  =  Q (K^T V)
```

`K^T V` sadece `dk x dv` boyutunda küçük bir matris. Ders bunu "çok saçma ama şaşırtıcı derecede önemli" diye anıyor ve maliyetin `n^2 dk + n^2 dv` yerine `2 n dv dk` olduğunu gösteriyor.

Kendi hesabım: n = 32.768, dk = dv = 128 için

```
karesel : n^2 * dk + n^2 * dv = 274.877.906.944
lineer  : 2 * n * dv * dk     =   1.073.741.824
oran    : n * (dk + dv) / (2 * dk * dv) = 256
```

Oranın formülü `n * (dk + dv) / (2 * dk * dv)`. dk = dv = 128 iken bu sadece `n / 128`. Yani kazanç context ile doğrusal büyüyor. n = 4.096'da oran sadece 32, n = 32.768'de 256.

### Asıl güzel kısım: RNN gibi davranıyor

Dersin en önemli fikri maliyet değil, bu yeniden yazımın bir RNN'e dönüşmesi:

```
S_t = S_(t-1) + k_t * v_t^T          (durum güncelleme)
y_t = q_t^T * S_t                    (çıktı)
```

`S` bir `dk x dv` matris, yani sabit boyutlu bir "hafıza". Derste vurgulanan "dualite" şu: Eğitimde paralel (karesel) formu kullanıp GPU'yu doyuruyorsun, çıkarım (inference) sırasında seri (lineer) formu kullanıyorsun. Ders notunda ayrıca `S_(t-1)`'i bir gamma ile ağırlıklandırırsan RetNet'e ulaştığın da geçiyor.

Bunun çıkarım tarafındaki anlamını görmek için KV cache ile karşılaştıralım. Kendi hesabım, tek head için:

| Bağlam uzunluğu n | KV cache girdi sayısı (2 n dk) | Durum S (dk x dv) | Oran |
|---:|---:|---:|---:|
| 4.096 | 1.048.576 | 16.384 | 64x |
| 32.768 | 8.388.608 | 16.384 | 512x |
| 131.072 | 33.554.432 | 16.384 | 2.048x |

KV cache context ile büyüyor, `S` büyümüyor. Servis eden biri için bu, uzun context'te bellek ve her token'ın decode maliyeti açısından büyük fark.

### Nerede yanıltıyor?

Bu tablo "linear attention her şeyi çözüyor" izlenimi verebilir. Vermemeli. Sabit boyutlu `S` matrisi, 128 bin token'lık geçmişi `128 x 128` sayıya sıkıştırmak zorunda. Softmax attention ise geçmişin tamamına tek tek bakabiliyor. Hafıza sınırlı olduğu için, saf linear attention'ın "tam hatırlama" gerektiren işlerde zorlanması beklenir. Derste bu yüzden gelen cevap şu: Gating ve hibrit yapılar.

## Mamba-2: Unutmayı öğrenmek

Saf linear attention'da `S` sadece birikiyor, hiçbir şeyi unutmuyor. Mamba-2, derste verilen haliyle, güncellemeye girdiye bağlı bir ağırlık ekliyor:

```
Linear attention : S_t = S_(t-1) + k_t v_t^T
Mamba-2          : S_t = gamma_t * S_(t-1) + k_t v_t^T      gamma_t = f(x_t)
                   y_t = q_t^T S_t + v_t^T D
```

`gamma_t` her adımda girdiden hesaplanıyor. Derste bunun gerekçesi için "Mamba-2 makalesini okuyun" deniyor, mekaniğin özeti ise "gating iyidir": Model hangi bilginin eskidiğine kendisi karar veriyor. Dualite burada da korunuyor: `gamma`'lar paralel hesaplanıyor, sonra dualiteden yararlanılıyor.

Unutmanın ne kadar hızlı olduğuna dair sayı sezgisi (kendi hesabım): Sabit gamma = 0,9 ise 10 adım sonra eski bilginin ağırlığı `0,9^10 = 0,349`, gamma = 0,99 ise 100 adım sonra `0,99^100 = 0,366`. Yani gamma'yı 1'e yaklaştırmak hafıza ufkunu uzatıyor, ve onu girdiye bağlı yapmak modele "burada unut, şurada koru" esnekliği veriyor.

## Gated DeltaNet: Seçici silme

Bir sonraki adım, durumu sadece küçültmek yerine "şu anki anahtarın yönündeki bilgiyi sil" diyebilmek:

```
S_t = gamma_t * (I - beta_t * k_t k_t^T) * S_(t-1) + beta_t * k_t v_t^T
y_t = q_t^T S_t
gamma_t = f(x_t),  beta_t = f(x_t)
```

Derste vurgulanan iki nokta: `beta = 0` ise "girdi yok" işlemi yapılabiliyor (güncelleme atlanıyor), ve `(I - beta k k^T)` terimi mevcut anahtarın yönündeki her şeyi siliyor. Slaytta ayrıca bunun fast weight programming ve test-time training fikirleriyle yakın akraba olduğu söyleniyor.

Formülün ne yaptığını görmek için bir oyuncak örnek kurdum (varsayımsal, dk = dv = 2, anahtar birim norm, gamma = 1):

```
Adım 1:  k = [1, 0],  v = [3, 5]
         S = k v^T = [[3, 5], [0, 0]]       sorgu q = [1, 0]  ->  y = [3, 5]

Adım 2:  aynı anahtar k = [1, 0], yeni değer v = [7, 9]

  Linear attention : S = [[10, 14], [0, 0]]  ->  y = [10, 14]   (eski ve yeni toplandı)
  Delta kuralı beta = 1 : S = [[7, 9], [0, 0]]  ->  y = [7, 9]   (eskisi silindi, yenisi yazıldı)
  Delta kuralı beta = 0,5: S = [[5, 7], [0, 0]]  ->  y = [5, 7]  (yarı yarıya karışım)
```

Gördüğün gibi saf linear attention aynı anahtara iki değer yazınca ikisini toplayıp karıştırıyor. Delta kuralı ise o anahtarın sakladığı değeri güncelliyor. Bir tür "key-value sözlüğünü güncelleme" gibi düşünebilirsin. Bu örnekte anahtarlar tam aynı olduğu için etki en temiz halinde; gerçek modellerde anahtarlar birbirine kısmen benzer ve etki yumuşak.

## Hibritler: Hepsini tek mimariye yüklememek

Derste gösterilen modern örneklerin ortak noktası, saf bir alternatif yerine hibrit kullanmaları:

| Model (slayttaki) | Karışım |
|---|---|
| MiniMax M1 / minimax-text-01 | 7 linear : 1 tam attention |
| Nemotron 3 | Mamba ve attention hibriti, kabaca 3 : 1 |
| Qwen 3.5 / Qwen Next | 3 GDN : 1 attention |

MiniMax için slaytta "performans genel olarak güçlü, context uzunluğunda lineer ölçekleme gösteriyorlar" yazıyor. Hibrit performansı için ise dürüst bir cümle var:

> Çok fazla kontrollü ablation yok, ama küçük hibrit oranlarında düşük loss'a dair bazı kanıtlar var.

Bu cümleyi önemsiyorum çünkü hibrit oranlarının "doğru" seçildiğini söyleyen sağlam bir deney yok. Elimizdeki şey, bu modellerin işe yaradığı ve çıkarım özelliklerinin iyi olduğu.

Çıkarım tarafındaki kazancı kaba bir hesapla görelim (kendi hesabım): 8 katmanda yalnızca 1'i tam attention ise, büyüyen KV cache yalnızca o katmanlardan geliyor, yani yaklaşık 1/8'i kadar. Diğer 7 katmanın durumu sabit boyutlu. Gerçek modelde head sayısı, GQA gibi detaylar bunu değiştirir ama ölçek fikri bu.

## Sparse attention: Hepsine bakma, seç

Hibritlere bir alternatif olarak derste DeepSeek Sparse Attention (DSA) gösterildi (DeepSeek V3.2 ve GLM5'te geçiyor). Fikir: Her token tüm geçmişe bakmak yerine hafif bir "indexer" ile hangi token'lara bakacağını seçiyor. Slaytlardaki iki iddia: Indexer çok hafif olabiliyor ve bu da ciddi kazanç sağlıyor, ayrıca kısa context ile yoğun (dense) ön eğitim yapıldıktan sonra "sonradan" (post hoc) uyarlanabiliyor. İkinci nokta pratik açıdan önemli: Pahalı uzun context eğitimini baştan sparse yapmak zorunda değilsin.

## Mixture of Experts: Parametre ile FLOP'u ayırmak

Ders notlarımda MoE için yazdığım ilk cümle şu: "Kavramsal olarak oyunu değiştirmiyorlar, özetle daha verimli bir MLP." Gerçekten de MoE, attention'a dokunmuyor. Standart FFN'i alıp birçok kopyasını koyuyorsun (expert'ler) ve bir seçici (router) her token için bunlardan birkaçını çalıştırıyor. Parametre sayısı artıyor ama bir token yalnızca seçilenlere "ödeme" yapıyor. Zihinsel model: **FLOP sayısını etkilemeden parametre sayısını artırmak.**

Örnek (varsayımsal ama gerçekçi boyutlar): SwiGLU türü bir FFN'de gizli boyut d = 4.096, ara boyut d_ff = 14.336 olsun. Üç matris olduğu için bir FFN'in parametresi:

```
3 * d * d_ff = 3 * 4096 * 14336 = 176.160.768   (yaklaşık 176 milyon)
```

8 expert, token başına 2 aktif (top-2) kurarsak:

```
toplam FFN parametresi : 8 * 176M = 1.409M  (yaklaşık 1,41 milyar)
token başına aktif     : 2 * 176M =   352M
```

Katman başına parametre 8 kat artıyor, token başına FFN hesabı 2 kat. Dense bir modelde bu kadar parametre için 8 kat FLOP ödemen gerekirdi.

### Neden popüler oldu?

Derste verilen nedenler:
- Aynı FLOP'ta daha çok parametre daha iyi sonuç veriyor (Fedus et al. 2022 slaytı).
- MoE'ler daha hızlı eğitiliyor (OLMoE slaytı).
- Yoğun muadillerine karşı rekabetçi, açık modellerin en iyilerinin çoğu MoE.
- Birçok cihaza paralelleştirilebilir: Her FFN bir cihaza sığabiliyor.

Aktif oranlara slayttaki rakamlarla bakalım (oranları kendim hesapladım):

| Model | Toplam | Aktif | Aktif / toplam |
|---|---:|---:|---:|
| DeepSeek V1 | 16B | 2,8B | %17,5 |
| DeepSeek V2 | 236B | 21B | %8,9 |
| DeepSeek V3 | 671B | 37B | %5,5 |

Parametre sayısı büyüdükçe aktif oran düşüyor. V3'te her token toplam ağırlığın yaklaşık 18'de 1'ini kullanıyor.

### Neden daha önce yaygın değildi?

Slaytlar iki sebep sayıyor: Altyapı karmaşık (özellikle çok düğümlü eğitimde kazanç ortaya çıkıyor), ve eğitim hedefleri biraz sezgisel, bazen kararsız (Zoph et al. 2022).

## Routing: Token expert'i seçer

MoE'de neyin değiştiğine dair slayt üç eksen veriyor: Routing fonksiyonu, expert boyutları, eğitim hedefleri. Routing için üç aile var: Token expert'i seçer, expert token'ı seçer, global optimizasyonla atama. Derste vurgulanan: Neredeyse tüm MoE'ler "token choice top-k" kullanıyor. Top-k için örnekler: Switch Transformer k = 1, GShard ve Mixtral k = 2, Qwen ve DBRX k = 4 (slayttaki hali).

Router "karmaşık bir şey" sanılmasın. Notlarımda yazdığım gibi, router sadece basit bir matris çarpımı: Token'ın gizli vektörünü expert sayısı kadar skora çeviriyor. Derste bunun "lojistik regresör gibi" kapı seçimi olduğu söyleniyor.

Küçük bir örnek (kendi hesabım): 4 expert ve router skorları `[2,0, 1,0, 0,5, -1,0]` olsun, top-2 seçiyoruz.

```
tüm expert'lerde softmax     : [0,6095, 0,2242, 0,1360, 0,0303]
top-2 seç                    : expert 0 ve 1
  seçilenleri yeniden normalle: 0,6095/(0,6095+0,2242) = 0,731 ve 0,269
  top-2'den sonra softmax      : [0,731, 0,269]   (aynı sonuç)
```

İki yol aynı ağırlıkları veriyor, çünkü softmax'ın paydası seçilenler üzerinde yeniden normalleştirilince sadeleşiyor. Slaytlarda fark şurada: DeepSeek V1-V2 (Grok ve Qwen de) softmax'ı top-k'dan önce uyguluyor, Mixtral, DBRX ve DeepSeek V3 top-k'dan sonra. Yeniden normalleştirme yapılmazsa iki yol farklı sonuç verir, ve bu ayrıntı bir uygulamada kolayca atlanabilir. Hangi model hangisini yapıyor sorusuna bu yazıda slayttaki ayrımdan fazla girmeyeceğim.

### Expert boyutları: Küçük ve çok

Derste öne çıkan DeepSeek ve Qwen varyasyonu: Daha küçük ama daha fazla expert (fine-grained) ve her zaman açık birkaç shared expert. Slayttaki tablodan seçtiğim satırlar:

| Model | Routed | Aktif | Shared | Fine-grained oranı |
|---|---:|---:|---:|---|
| Mixtral | 8 | 2 | 0 | |
| DBRX | 16 | 4 | 0 | |
| DeepSeek V1 | 64 | 6 | 2 | 1/4 |
| Qwen 1.5 | 60 | 4 | 4 | 1/8 |
| DeepSeek V3 | 256 | 8 | 1 | 1/14 |
| OLMoE | 64 | 8 | 0 | 1/8 |
| Llama 4 (Maverick) | 128 | 1 | 1 | 1/2 |

Kanıtlar tek yönlü değil. DeepSeek makalesinin ablation'larında hem daha çok expert hem shared expert genel olarak yardımcı oluyor. OLMoE'nin ablation'ında ise fine-grained expert'lerden kazanç var, shared expert'lerden yok. Yani "shared expert şart" demek için erken.

## Eğitim: Türevlenemeyen seçim

Asıl zor kısım burası. Sparse seçim eğitim verimliliği için şart ama "hangi expert'e gideceğim" kararı türevlenebilir değil. Slayttaki üç çözüm: Takviyeli öğrenme (RL), stokastik pertürbasyon, sezgisel dengeleme kayıpları. Ve slayt şunu soruyor: "Pratikte hangisini kullanıyorlar?" Cevap sonuncusu.

- **RL (REINFORCE):** Çalışıyor ama net bir kazanç yok. Slayta göre RL "doğru çözüm" ama gradyan varyansı ve karmaşıklığı yüzünden yaygın değil.
- **Stokastik yaklaşımlar:** Shazeer et al. 2017 router'a Gauss gürültüsü ekliyor, Fedus et al. 2022 çarpımsal bir jitter kullanıyor ama bu daha sonra Zoph et al. 2022'de kaldırılmış.
- **Dengeleme kayıpları:** Hepsinin en yaygını.

### Neden dengeleme kaybı gerekli?

Sistem tarafı: Cihazlar arası yük dengesi için expert'lerin eşit kullanılması gerekir. Bir router "hep aynı expert" öğrenirse hem kapasite boşa gider hem de o cihaz darboğaz olur. Switch Transformer'ın kaybı (Fedus et al.):

```
L_denge = alpha * N * toplam_i ( f_i * P_i )
f_i : i. expert'e giden token oranı (argmax ile, türevlenemez)
P_i : router'ın i. expert'e verdiği ortalama olasılık (türevlenebilir)
```

Slaytta türevin `alpha*N/T^2 * (argmax=i olan token sayısı)` olduğu söyleniyor: Bir expert ne kadar sık kullanılıyorsa olasılığı o kadar çok aşağı itiliyor. Bunu yukarıdaki tanımdan kendim doğruladım: `P_i = (1/T) toplam_x p_i(x)` olduğu için `dL/dp_i(x) = alpha * N * f_i / T`, ve `f_i = (1/T) * sayı` yazınca slayttaki ifade çıkıyor.

Sayısal örnek (N = 4 expert, kendi hesabım):

| Durum | f | P | toplam f*P | L / alpha |
|---|---|---|---:|---:|
| Mükemmel denge | 0,25 her biri | 0,25 her biri | 0,25 | 1,0 |
| Hafif dengesiz | 0,4 / 0,3 / 0,2 / 0,1 | aynı | 0,30 | 1,2 |
| Çökmüş router | 1 / 0 / 0 / 0 | 0,7 / 0,1 / 0,1 / 0,1 | 0,70 | 2,8 |

Mükemmel dengede kayıp tam `alpha` ve minimum. Çökmüş durumda 2,8 katına çıkıyor. `alpha` küçük tutulur ki ana kaybı bastırmasın. DeepSeek V1-V2'de aynı kayıp expert başına ve cihaz başına uygulanıyor. DeepSeek V3 ise ilginç bir şey yapıyor: Her expert için bir bias ekleyip çevrimiçi öğrenmeyle ayarlıyor, bunu "auxiliary-loss-free balancing" diye adlandırıyorlar. Ama slayttaki not şu: "yaklaşım tamamen aux loss'suz da değil", bir de sequence bazında küçük bir yardımcı kayıp var.

## Sistem tarafı ve sürprizler

- **Paralellik:** Her FFN bir cihaza sığabildiği için expert parallelism mümkün. MegaBlocks gibi kütüphaneler seyrek matris çarpımlarını akıllıca yapıyor. Nemotron 3'ten gelen bir fikir: İletişimi azaltmak için aktivasyonları aşağı projekte etmek.
- **Ek stokastiklik:** Token dropping batch seviyesinde olduğu için başkasının sorgusu senin token'ını düşürebilir. Slayt bunu "eğlenceli bir yan konu" diye veriyor, ama çıkarımda determinizm beklentisi olanlar için önemli.
- **Kararlılık:** Router'ı yalnızca float32'de çalıştırmak (bazen yardımcı z-loss ile) önerilen çözüm (Zoph et al. 2022).
- **Fine-tuning:** Sparse MoE küçük fine-tuning verisinde aşırı öğrenebiliyor. Zoph et al. yalnızca MoE olmayan MLP'leri fine-tune etmeyi, DeepSeek ise çok veri (1,4 milyon SFT örneği) kullanmayı seçmiş.
- **Upcycling:** Önceden eğitilmiş bir dense modelden MoE başlatmak. Slaytlardaki örnekler: MiniCPM (8 expert, top-2, yaklaşık 4B aktif parametre, yaklaşık 520 milyar token ile eğitim) ve Qwen MoE (Qwen 1.8B'den, 60 expert, 4 shared, top-4).

## Bonus: DeepSeek V3 için MLA ve MTP

Ders, DeepSeek V3'ü yapmak için MoE dışında neye ihtiyaç olduğunu da gösterdi:

**MLA (Multi-head Latent Attention):** Q, K, V'yi daha düşük boyutlu "latent" bir aktivasyondan üretmek. KV cache'e yalnızca latent vektörü (`c_t^KV`) koyuyorsun, `W^UK` ise Q projeksiyonuna katılabiliyor. Karmaşıklık: RoPE bu birleştirmeyi bozuyor çünkü döndürme matrisi araya giriyor. Çözüm: Birkaç latent olmayan, döndürülebilir anahtar boyutu tutmak.

Ölçeği görmek için varsayımsal bir hesap (gerçek model boyutları değil): 32 head, head boyutu 128 ise token ve katman başına standart K ve V `2 * 32 * 128 = 8.192` sayı. Latent boyutu 512 olsaydı cache 16 kat küçülürdü. Slaytlarda sayı verilmiyor, "çok daha küçük olabilir" deniyor.

**MTP (Multi-Token Prediction):** Birden fazla adımı önceden tahmin eden küçük, hafif modeller. Slayta göre DeepSeek yalnızca bir token ilerisini tahmin ediyor.

## Bu dersten ne çıkardım?

1. **Attention maliyeti bir tek değişkene bağlı değil.** Karesel hesap, KV cache'in büyümesi ve çıkarım hızı ayrı ayrı problemler. Linear attention ve SSM ailesi hepsini birden hafifletiyor ama sabit boyutlu hafıza bedeliyle.
2. **Gating ve seçici silme, saf linear attention'ın hafıza sorununa cevap.** Mamba-2'deki `gamma` unutmayı, Gated DeltaNet'teki delta terimi güncellemeyi öğretiyor.
3. **Pratik cevap çoğunlukla hibrit.** Slayttaki üç model de 3:1 ile 7:1 arasında karma kuruyor. Ama bunlar için sağlam kontrollü ablation az; kendi modelinde oranı denemeden bilemezsin.
4. **MoE parametre ile FLOP'u ayırır.** Örneğimizde 8 kat parametre için 2 kat FFN hesabı ödedik. Karşılığında dengeleme, kararlılık ve iletişim karmaşası geliyor.
5. **Türevlenemeyen seçim sezgisel yöntemlerle çözülüyor.** Notlarıma da yazdığım gibi: "Sezgisel yöntemlerin gücüyle çözülecek ve deep learning magic."

Bir sonraki derste bu mimarilerin altında yatan donanıma, yani GPU'nun neden bazı işlerde hızlı bazılarında yavaş olduğuna bakacağız.
