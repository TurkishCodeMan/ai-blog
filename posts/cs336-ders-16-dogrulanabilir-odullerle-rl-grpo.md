---
title: "CS336 Ders 16: Doğrulanabilir Ödüllerle RL, GRPO'nun Avantajı Nereden Geliyor ve Nerede Yanıltıyor?"
date: "2026-12-07"
excerpt: "Stanford CS336 Ders 16 notlarım: PPO'dan GRPO'ya geçiş, grup içi z-skoru avantajı, baseline ve uzunluk yanlılığı tartışması, ayrıca R1, Kimi K1.5 ve Qwen3 vaka çalışmaları. Sayısal örneklerle."
tags: ["LLM", "CS336", "Reinforcement Learning", "GRPO", "RLVR", "Reasoning"]
published: true
---

# CS336 Ders 16: Doğrulanabilir Ödüllerle RL, GRPO'nun Avantajı Nereden Geliyor ve Nerede Yanıltıyor?

Bir önceki derste RLHF'in en can sıkıcı yanını görmüştük: Ödül modeli gürültülü bir vekil olduğu için, optimizasyonu uzattıkça gerçek kalite bir noktadan sonra geriliyor. O zaman akla gelen soru şu: **Ödülü vekil olmaktan çıkarıp, bire bir istediğimiz şey haline getirebilir miyim?** Matematik sorusunun cevabı ya doğrudur ya yanlış; kodun testleri ya geçer ya geçmez. Bunun adı **RLVR** (reinforcement learning from verifiable rewards).

Bu yazı, Stanford CS336 (Spring 2026) 16. ders ("Post-training 2: RL from verifiable rewards") notlarım. Dersteki formüller slayt görseli olarak duruyor; ben standart hallerini yazdım ve her sayıyı Python ile kontrol ettim. Dersin söylediği ile kendi türetmem/yorumum ayrımını işaretledim. Derse göre hedef "o1/r1 seviyesine" gelmek; ve dersin ana mesajı bence şu cümlede: *dar bir alanda, tam istediğimiz şeyi optimize etmek.*

## Karar anı: Cevabı sadece doğru/yanlış bilen bir sistem

Elimde 1000 matematik sorusu ve her soru için bir son cevap var. Modele bir soru veriyorum, 8 farklı çözüm üretiyor, ben sadece nihai cevabı kontrol ediyorum:

```
reward = 1  (cevap doğru)
reward = 0  (yanlış)
```

Ödül modeli yok, insan anotatör yok. Peki bu 0/1 sinyalle modeli nasıl eğitirim? İlk akla gelen yöntem politika gradyanı.

## Hızlı hatırlatma: politika gradyanı ve baseline

```
grad_theta E[R(z)] = E[ R(z) * grad_theta log p_theta(z) ]
```

(Ders 15'te de görmüştük; derste "varyans çok yüksek" diye işaretlenmişti.) Varyansı azaltmak için ödülden bir **baseline** çıkarılıyor. Dersteki Sutton ve Barto'ya dayanan küçük "RL sapması" şunu söylüyor: Ödülden, **eylemden bağımsız** herhangi bir terimi çıkarabilirsin, gradyanın beklentisi (yanlılığı) değişmez; yalnızca varyans değişir.

Neden? Çünkü `E[ grad log p_theta(z) ] = 0`. Bir `b` sabiti için `E[ b * grad log p ] = b * 0 = 0`. Bu küçük gerçek, bir sonraki bölümde GRPO'nun nerede yanıldığını anlamak için kritik.

### Sayısal örnek: baseline ne işe yarıyor?

Bir prompt için 8 çözüm ürettim, ödüller: `[1, 0, 0, 1, 0, 0, 0, 0]`. Ortalama 0,25.

| Yaklaşım | Doğru çözümün ağırlığı | Yanlış çözümün ağırlığı |
|---|---:|---:|
| Baseline yok | +1 | 0 |
| Baseline = grup ortalaması (0,25) | +0,75 | -0,25 |

Baseline'sız halde yanlış çözümler hiç gradyan almıyor; sadece doğru olanı artırıyoruz. Baseline'la yanlışlar hafifçe aşağı itiliyor, doğrular yukarı. Toplam sinyal "ortalamadan iyi mi kötü mü" haline geliyor.

## PPO: neden hâlâ iskelet, neden yük?

Derste PPO'nun "olasılık oranını epsilon ile kırp" fikri tekrar edilip AlpacaFarm kodu üzerinden uygulama ayrıntılarına inilmişti. Standart hedef:

```
ratio_t = pi_theta(a_t | s_t) / pi_old(a_t | s_t)
L_PPO   = E[ min( ratio_t * A_t,  clip(ratio_t, 1-eps, 1+eps) * A_t ) ]
```

Dersteki kodda `cliprange = 0.2`. Ne yaptığını sayılarla görelim (`eps = 0,2`):

| ratio | A | min(ratio*A, clip(ratio)*A) | Yorum |
|---:|---:|---:|---|
| 1,5 | +1 | 1,2 | Pozitif avantajda oran 1,2'de tavan; daha fazla artırmanın ödülü yok |
| 1,5 | -1 | -1,5 | Negatif avantajda kırpma devreye girmiyor, ceza tam geçiyor |
| 0,5 | +1 | 0,5 | Kötüleşen iyi eylem tam cezalı |
| 0,5 | -1 | -0,8 | Oran 0,8'de zemin; daha çok düşürmenin ek faydası yok |

Yani kırpma, politikanın eski politikadan tek güncellemede çok uzaklaşmasına "güven bölgesi" gibi izin vermiyor. Derste dil modeli için ödül yapısı da gösterilmişti: Her token bir eylem, **cevabın sonunda büyük ve yoğun bir ödül**, araya da token başına KL cezası (Ders 15'teki hesap). Uygulamada KL bazı durumlarda kırpılıyor ("yeni politika logp < referans logp ise"), modelin patlamasını önlemek için.

Avantaj için genelleştirilmiş avantaj tahmini (GAE) kullanılıyor, ve dersteki komik ayrıntı şu: Burada problem aslında bir **bandit** (tek adımlı ödül), `gamma = lambda = 1` ile çalışıyor; yani avantaj "ödül eksi değer tahmini"ne iniyor.

Dersin PPO'ya karşı gerekçeleri açık:

- Uygulaması karmaşık.
- **Değer (value) modeli:** Bellek açısından aç, eğitimi için ek ayar gerektiriyor.

DPO'ya karşı gerekçeler ise: Veri doğası gereği ikili tercih değil (bizim doğru/yanlış verimiz öyle), ve DPO çevrimdışı.

## GRPO: değer modelini grup ortalamasıyla değiştirmek

Derste GRPO'nun tanımı üç satır:

- PPO'dan başla, çoğu parça aynı.
- **Değer fonksiyonunu / avantaj hesabını kaldır.**
- Avantajı **grup içi z-skoru** olarak hesapla.

Bir prompt için G tane çıktı (grup) üretilir, ödüller `r_1 ... r_G`:

```
A_i = ( r_i - mean(r_1..r_G) ) / ( std(r_1..r_G) + eps )
```

Derste ek olarak şu not var: Çevrimiçi durumda (rollout alınıp hemen güncelleme yapıldığında) bu, grup normalize edilmiş ödüllerle düz politika gradyanından ibaret. Ve `nano-aha-moment` gibi küçük GRPO uygulamalarında standart sapma hesabında sadece 1e-4 kararlılık terimi var; ders tüm algoritmanın "tiny GRPO" olarak yazılabildiğini vurguluyor: Her rollout için ödül hesapla, grupta ortalama/varyans normalizasyonu yap, KL terimini hesapla, gradyan adımı at.

### Sayısal örnek: 8'lik grup

Yukarıdaki ödüller `[1, 0, 0, 1, 0, 0, 0, 0]`: ortalama 0,25, popülasyon standart sapması `sqrt(0,25 * 0,75) = 0,433`. (Burada popülasyon std kullandım; örneklem std (n-1 ile) 0,463 çıkar. Kütüphanelerin varsayılanı farklı olabiliyor, kodunda hangisinin olduğuna bak.)

```
Doğru çözümlerin avantajı  = (1 - 0,25) / 0,433 = +1,732
Yanlış çözümlerin avantajı = (0 - 0,25) / 0,433 = -0,577
```

Kontrol: Toplam avantaj `2 * 1,732 + 6 * (-0,577) = 0`. Grup içi z-skorunun toplamı sıfırdır, yani GRPO "grubun ortalamasından iyi olanı ödüllendir, kötü olanı cezalandır" diyor. Eğer 8'in hepsi doğru ya da hepsi yanlışsa, herkes aynı ödülü aldığı için avantaj 0: **O prompt o adımda hiç öğretmiyor.**

Bu küçük gerçeğin pratik sonucu büyük. Başarı olasılığı p olan bir prompt için, 8'lik grupta hepsinin yanlış çıkma olasılığı `(1-p)^8`:

| p | Grubun tamamen yanlış olma olasılığı | Grubun tamamen doğru olma olasılığı |
|---:|---:|---:|
| 0,1 | 0,430 | 0,00000001 |
| 0,5 | 0,0039 | 0,0039 |
| 0,9 | 0,00000001 | 0,430 |

Yani çok zor ya da çok kolay sorularda grubun yaklaşık yarısı öğretici sinyal vermiyor. Kimi K1.5 ve Qwen3'ün **zorluk filtrelemesi** yapmasının nedeni tam da bu; aşağıda göreceğiz.

## GRPO'nun asıl tartışması: bu geçerli bir baseline mı?

Derste "GRPO geçerli bir baseline kullanmıyor" başlığı altında Liu ve arkadaşları 2025'e (Dr. GRPO) dayanan bir eleştiri var. İki ayrı sorun:

### 1. Standart sapmaya bölme

Baseline olarak ortalamayı çıkarmak yanlılık yaratmaz (yukarıdaki argüman). Ama **bölmek**, her prompt için gradyana farklı bir ölçek uygulamak demek ve bu ölçek, o promptun ödüllerine bağlı. Bu, gradyanın beklentisini değiştirir; yani yanlı.

Dersteki ifadeyle standart sapma terimi "çok kolay ya da çok zor soruları **yukarı ağırlıklandırıyor**". Hesaplayalım. İkili ödülde `std = sqrt(p(1-p))`, yani bölme çarpanı `1 / sqrt(p(1-p))`:

| p | 1/std |
|---:|---:|
| 0,50 | 2,0 |
| 0,10 | 3,3 |
| 0,01 | 10,05 |

Başarı oranı yüzde 1 olan bir soru, yüzde 50 olan bir soruya göre 5 kat büyütülmüş avantaj alıyor. Bu iyi mi kötü mü? Bence ikisi de: Soru çok zorken tek bir doğru çıktı gerçekten değerli bir sinyal. Ama bu ağırlığın kaynağı bilinçli bir tasarım kararı değil, ödül dağılımının bir yan etkisi ve gradyanı yanlı yapıyor (bu yorum benim).

Küçük bir kontrol. 8'lik grupta p = 1/8 olsun (tek doğru):

```
std = sqrt(0,125 * 0,875) = 0,331
Doğru çözümün avantajı  = (1 - 0,125) / 0,331 = +2,646
Yanlışların her birinin  = (0 - 0,125) / 0,331 = -0,378
```

Doğruyu +2,65 ile itiyoruz, p = 0,5'te ise +1,0. Bu fark std kaynaklı.

### 2. Uzunluk normalizasyonu

GRPO kaybı her çıktı için token ortalaması alıyor: `1/|o_i| * sum_t (...)`. Sonuç, sıfır olmayan avantajlı iki çıktı için token başına ağırlığın `1/uzunluk` olması:

| Çıktı uzunluğu | Token başına ağırlık |
|---:|---:|
| 10 token | 0,1 |
| 100 token | 0,01 |

Avantaj negatifse (yanlış cevap) bu şu demek: Uzun yanlış cevap, token başına çok daha **küçük** ceza alıyor. Model için "yanlış yapacaksam uzun yanlış yapayım" gibi bir yan teşvik doğuyor. Dersteki başlık "GRPO'nun uzunluk yanlılıkları" bu; ve bunun R1-zero'da gözlenen "eğitim ilerledikçe düşünme zincirinin uzaması" davranışının bir kısmını açıklayabileceği ileri sürülüyor (aşağıda). Bu bir **olası** açıklama; derste de "belki biraz abartılmış" olarak sunuluyor.

Dr. GRPO'nun önerisi (standart haliyle): Std'ye bölmeyi bırak, uzunluk normalizasyonunu sabit bir sayıyla değiştir. Derste bunun "leave-one-out'lu REINFORCE'a çok yakın" olduğu söyleniyor. Leave-one-out baseline için hesap:

```
b_i = ( toplam_odul - r_i ) / (G - 1)
```

Örneğimizde ödüller `[1,0,0,1,0,0,0,0]` ve toplam ödül 2. Doğru bir çözüm için `b = (2 - 1) / 7 = 0,143` ve avantaj `1 - 0,143 = +0,857`. Yanlış bir çözüm için `b = 2 / 7 = 0,286` ve avantaj `-0,286`. Bunun avantajı, baseline'ın o çözümün kendi ödülüne bağlı olmaması: **Baseline eylemden bağımsız**, dolayısıyla yanlılık sokmuyor. Düz ortalamada ise baseline'a çözümün kendi ödülü de giriyor (küçük bir sızıntı; G büyüdükçe önemsizleşir).

## Vaka 1: DeepSeek R1

Dersin "RLVR'nin çoğu çalışmasının merkezi" dediği R1 şunlar için önemli:

- OpenAI o1'i geçen/yakalayan performans (derste "o1'i aşıyor" diyor, "R1-zero biraz daha kötü" olarak ayırıyor).
- Açık ve oldukça basit bir RL reçetesi; MCTS/PRM gerekliliği tartışmalarını bitirdi.
- SFT içgörüleri (hem R1-zero hem distilasyon).

### R1-zero: kontrollü kurulum

Derste anlatılan kurulum:

```
Taban model : DeepSeek-V3
Ödüller     : doğruluk ödülü (cevap doğru mu?)  +  biçim ödülü (düşünme etiketlerini kullan)
Algoritma   : GRPO (DeepSeekMath'ten), süreç gözetimi (process supervision) yok
Veri        : kamuya açık değil
```

Gözlemler: Eğitim boyunca düşünme zincirleri uzuyor ve ünlü "aha anı" görülüyor. Ama ders bunu abartılmış buluyor: Dr. GRPO'nun sonraki analizleri uzunluğun kısmen yanlı hedeften kaynaklanabileceğini, ve taban modelde "aha" davranışının zaten bulunduğunu gösteriyor. Bu, benim için önemli bir ders: "Model RL ile akıl yürütmeyi **öğrendi**" cümlesi, "RL, tabandaki bir davranışı güçlendirdi" cümlesinden farklı bir iddia.

### R1: R1-zero'dan farkları

Dersin listesi: SFT ile başlatma, düşünme zinciri için **dil tutarlılığı ödülü** (RL kendiliğinden karışık dillere kayabiliyor), ve ikinci aşamada doğrulanamayan ödüller. Aşama sırası:

```
V3 taban -> akıl yürütme SFT -> RL (GRPO) -> SFT/RLHF
```

- **SFT başlatması:** Uzun düşünme zinciri (CoT) verisiyle; iddia edilen fayda yorumlanabilirlik. Verinin kaynağı derste "pek net değil" diye not edilmiş.
- **Az örnek yeter:** Derste ayrıca 1000 matematik/fen sorusu ile Gemini/R1'den alınmış uzun CoT'lerin akıl yürütmeyi tetiklemek için yeterli olabildiği gösteriliyor.
- **Son SFT/RLHF adımı:** 2 epoch; akıl yürütme verisi (doğrulanamayan görevler, "bir teoremi ispatla" gibi, V3'ü yargıç olarak kullanıp) 600 bin, akıl yürütme dışı veri (V3 SFT veri kümesi) 200 bin örnek. RLHF'te doğrulanamayan görevler için V3'ün RLHF hattı, hâlâ GRPO ile.
- **Distilasyon:** R1'den 800 bin CoT izi üretilip Qwen 2.5 modelleri bunlarla öğretiliyor. Yani küçük bir modelde akıl yürütme, RL yerine distilasyonla da kazanılabiliyor.
- **Başarısız denemeler:** R1 makalesinde PRM (süreç ödül modelleri) ve MCTS'in işe yaramadığı bölüm var; ders bunu özellikle vurguluyor.

## Vaka 2: Kimi K1.5

R1 ile aynı dönemde yayımlanan, o1'i RL ile geçen ikinci çalışma. Dersin vurguladığı farklar:

**Veri:** Matematik tarzı standart derleme, konu dengesi; çoktan seçmeli ve doğru/yanlış sorular **çıkarılıyor** (tesadüfen doğru bulma, yani yanlış pozitif riski); ve yalnızca modelin **best-of-8'de bile başarısız olduğu** örnekler seçiliyor. Bu, az önceki "tamamı doğru gruplar öğretmez" hesabının doğrudan karşılığı.

**Algoritma:** DPO türetmesinden esinlenmiş. Parametrik olmayan varsayım, ödül için çözme, ve ödül farkı için karesel kayıp vekili. Sonuç, düzenlileştirmeli (KL benzeri) bir **baseline'lı politika gradyanı**. Bu hedefte GRPO'daki uzunluk yanlılığı yok.

**Uzunluk kontrolü:** Düşünme zincirlerini kısaltmak için ayrı bir uzunluk ödülü ekleniyor. Dersteki ifade: lambda aralığı `[0,5; -0,5]`, grup içinde uzun diziler negatif. Kimi makalesindeki standart formül (derste slayt görseli olduğu için ben standart halini yazıyorum):

```
lambda = 0,5 - (len - min_len) / (max_len - min_len)
uzunluk_odulu = lambda            (cevap doğruysa)
uzunluk_odulu = min(0, lambda)    (cevap yanlışsa)
```

Örnek: Grupta çıktı uzunlukları 100 ile 500 token arasında olsun.

| Uzunluk | lambda | Doğru ise | Yanlış ise |
|---:|---:|---:|---:|
| 100 | +0,5 | +0,5 | 0 |
| 300 | 0,0 | 0,0 | 0 |
| 500 | -0,5 | -0,5 | -0,5 |

Dersin yorumu bu tabloda görünüyor: Doğru cevaplar kısa olmaya teşvik ediliyor. Yanlış cevaplarda ise kısa olanlar bonus almıyor (en fazla 0), ama aralığın ortasından uzun olanlar ceza alıyor; yani yanlış cevaplar da en azından ortadan daha kısa olmaya itiliyor. Ayrıca bu ödül eğitimin sonuna doğru açılıyor, çünkü erken açılınca performansa zarar veriyor.

**Müfredat:** Zorluk etiketleriyle kolaydan zora gitmek ve problemleri `1 - başarı_oranı` ile orantılı örneklemek (zaten çözülenleri tekrar etmemek için).

**Sistem tarafı:** Derste RL altyapısının neden zor olduğu üç nedenle sayılıyor: Çevrimiçi eğitim yavaş çıkarım (inference) demek; eğitimden rollout'a geçerken çoğu zaman farklı çerçeveler gerekiyor; uzun CoT'ler batch'leri çok dengesiz kılıyor.

Ve bir karşılaştırma: Sadece pozitiflerden öğrenmek (uzman iterasyonu/RFT) ile negatif gradyanlı RL kıyaslanıyor, soru şu: "RL tarzı negatif gradyan olmadan sadece pozitiflerden öğrenebilir miyiz?" Derste GRPO'nun orijinal makalesinde de GRPO'nun RFT'yi (doğruları pekiştirme) geçtiği ve süreç gözetiminden bir miktar kazanç geldiği söyleniyordu.

## Vaka 3: Qwen3

Dersin "en yeni açık akıl yürütme modeli girişimi" dediği Qwen3, düşük veri RLVR için ilginç:

- Zorluk filtrelemesi, Kimi gibi best-of-n ile; ayrıca **CoT olmadan zaten doğru bulunan** örnekleri çıkarma ve doğrulama verisine çok benzeyenleri çıkarma.
- CoT kalitesi için manuel filtreleme (tahmin etmek ile gerçekten doğru çözmek ayrımı).
- **GRPO ile yalnızca 3995 örnek** üzerinde RL.

Qwen3'e özgü yenilikler: **Düşünme modu füzyonu** (düşünen ve düşünmeyen veriyi etiketlerle karıştırmak, ve özel bir dizeyle erken durdurma ile CoT uzunluğunu kontrol etmek) ve test zamanı ölçekleme. Aşama sırası: Akıl yürütme RL, sonra RLHF, ardından distilasyon. Derste önemli bir not: Genel amaçlı RLHF sonrasında matematik/STEM yetenekleri biraz **düşüyor**; yani aşamalar birbirinin yetenek kazanımını bozabiliyor.

Ders ayrıca Qwen3 Coder Next'i işliyor: Midtraining'de uzun bağlamlı GitHub depo verisi, sentetik ajan yörüngeleri; uzman modellerin distilasyonu ve 800 bin otomatik SWE-bench tarzı görev üzerinde ajan RL.

## Kendi çalışmama dönersek

Kendi araç çağırma modelimde ödülü şöyle düşünüyorum: Çağrı geçerli JSON mu, doğru araç mı, argümanlar doğru mu. Bunlar doğrulanabilir ödül. Dersten çıkardığım kontrol listesi kısa: Ödül gerçekten doğrulanabilir mi? Her prompt'un grubunda hem doğru hem yanlış var mı? Std'ye bölüyor ve uzunluğa göre normalize ediyor muyum, bunun yan etkisini biliyor muyum? Doğru cevap tesadüfen bulunabilir mi? Format ödülü bir vekildir, ona fazla güvenmemeli.

## Sonuç

1. **RLVR, ödülü vekil olmaktan çıkarıyor.** Ders 15'teki aşırı optimizasyon problemine dar alanlarda bir çözüm: Optimize ettiğin şey, istediğin şey.
2. **GRPO basit ama kusursuz değil.** Değer modelini grup ortalamasıyla değiştirmek ucuz; ama std'ye bölme ve uzunluk normalizasyonu hedefe yanlılık sokuyor. Baseline'ın **geçerli** olması için eylemden bağımsız olması gerekiyor.
3. **Veri seçimi algoritmadan az önemli değil.** Hem Kimi hem Qwen3 zorluk filtreleyerek "hepsi doğru/hepsi yanlış" gruplardan kaçınıyor; 3995 örnek gibi küçük bir sayı bile iş görebiliyor.
4. **Gözlemleri abartmamak lazım.** "Aha anı" ve uzayan CoT'ler için derste bile alternatif açıklamalar var.

Bir şeyi de açıkça söyleyeyim: Bu yazıdaki p değerleri, avantaj hesapları ve uzunluk ödülü tablosu öğretmek için kurduğum örneklerdir; makalelerin gerçek deney sonuçları değildir. Derste verilen sayıları (3995, 600 bin, 200 bin, 800 bin, 1000 örnek) ise slayt metninden aktardım, orijinal makalelerden ayrıca doğrulamadım.
