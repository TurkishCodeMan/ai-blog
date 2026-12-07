---
title: "CS336 Ders 15: Pretraining Bitti, Peki Modeli Nasıl Asistana Çeviriyoruz? SFT, RLHF ve DPO"
date: "2026-12-07"
excerpt: "Stanford CS336 Ders 15 notlarım: ham bir dil modelini talimat izleyen bir asistana çeviren SFT, midtraining, RLHF ve DPO adımlarını, küçük sayısal örneklerle ve nerede yanılttıklarıyla birlikte anlattım."
tags: ["LLM", "CS336", "Post-training", "SFT", "RLHF", "DPO"]
published: true
---

# CS336 Ders 15: Pretraining Bitti, Peki Modeli Nasıl Asistana Çeviriyoruz? SFT, RLHF ve DPO

Kendi küçük fine-tuning deneylerimi yaparken aklıma hep şu soru takılıyordu: Elimde, internetten öğrendiği her şeyi "devam ettirebilen" bir model var. Ona "Bana sağlıklı kalmak için üç tavsiye ver" yazdığımda bazen cevap vermiyor, soruyu başka sorularla sürdürüyor. Bunu bir asistana çevirmek için tam olarak **ne yapıyoruz?** Hangi veriyle, hangi kayıp fonksiyonuyla, ve neden tek bir adım yetmiyor?

Bu yazı, Stanford CS336 "Language Modeling from Scratch" (Spring 2026) 15. dersin ("After pretraining: mid/post-training") notlarımın düzenlenmiş hali. Dersin slaytlarında formüllerin çoğu görsel olarak duruyor; bu yüzden formülleri standart halleriyle kendim yazdım ve her sayısal örneği Python ile kontrol ettim. Yazıda "derste vurgulanan" ile "benim türetmem/yorumum" ayrımını açıkça belirtmeye çalıştım.

Önce dersin kendi itirafı: **post-training hakkında açık bilgi çok az.** Hoca, ChatGPT öncesi dönemde zengin bilgi olduğunu (Stiennon 2020 RLHF makalesi, Bai 2022 Anthropic HH gibi, anotasyon yönergeleriyle birlikte) ama modern dönemde açık kaynakta çoğunlukla distilasyon yapıldığını, kapalı kaynakta ise verinin "gizli sos" sayıldığını söylüyor. Yani aşağıda anlatılanların bir kısmı kamuya açık kanıtlara, bir kısmı "herkes böyle yapıyor ama yazmıyor" bilgisine dayanıyor.

## Standart reçete: önce taklit, sonra pekiştirme

Ders, InstructGPT'deki iki aşamalı şemayla başlıyor:

| Aşama | Ne yapıyor? | Bakış açısı |
|---|---|---|
| SFT (supervised fine-tuning) | İstenen davranışın örneklerini taklit ettiriyor | Üretici modelleme |
| RLHF | Bir ödülü (insan tercihi) maksimize ettiriyor | Optimizasyon |

Dersteki ayrım bence bütün konunun anahtarı:

```
Taklit (SFT):      p_hat(y|x)  ~  p*(y|x)       (referans dağılımı taklit et)
Optimizasyon (RL): max_p  E_p[ R(y, x) ]        (ölçebildiğin bir ödülü maksimize et)
```

SFT'de model bir referans dağılımdan örnek ister; yani birinin o cevabı yazmış olması gerekir. RL'de ise dil modeli bir dağılımın tahmincisi olmaktan çıkıp bir **politika (policy)** olur: Ödülü yüksek olan çıktıyı üretmesi istenir.

## Bölüm 1: SFT verisi neye benziyor?

Derste açık dünyada SFT verisinin evrimi sırayla sayılıyor: FLAN, Self-Instruct, Alpaca, ShareGPT/Vicuna, Open Assistant, WizardLM, Tulu 3, Nemotron (araç kullanımı dahil). Üç veri kümesinden örnekler gösteriliyor ve bence çok öğretici:

- **FLAN:** Büyük ölçüde NLP benchmark verilerinin şablonlanmış hali ("Bu metin neyle ilgili? OPTIONS: World, Sports, Business..."). Geçerli veri, ama dersteki ifadeyle "kimse bir NLP benchmark'ıyla konuşmak istemez."
- **Alpaca:** Kısa, düzenli cevaplar ("Sağlıklı kalmak için üç ipucu ver" gibi).
- **Open Assistant:** İnsanların yazdığı uzun, ayrıntılı cevaplar; bir örnekte atıf (referans) bile var.

Derste bu veri kümelerinin hangi eksenlerde farklılaştığı özetleniyor: "chattiness" (konuşkanlık), ayrıntı düzeyi ve araç kullanımı. Son yıllarda SFT'nin giderek araç kullanımı ve ajan (agentic) uygulamalarına kaydığı da vurgulanıyor. Dersteki örneklerden biri, bir kodlama ajanının `todowrite` ve `skill` gibi araçları çağırdığı Nemotron-SFT-OpenCode verisi. Bu, benim kendi araç çağırma (tool-use) fine-tuning çalışmamda yaşadığım şeyle birebir örtüşüyor: Veri artık sadece "soru-cevap" değil, "doğru aracı doğru argümanlarla çağır" davranışı.

### SFT kaybı: sadece cevabın token'ları

SFT'nin matematiği sıradan dil modellemeyle aynı, tek fark kaybın nerede hesaplandığı:

```
L_SFT = - (1/|y|) * sum_{t=1..|y|} log p_theta( y_t | x, y_<t )
```

Toplam yalnızca **cevap** (y) token'ları üzerinden alınır; soru (x) token'ları maskelenir. (Bu ayrıntıyı derste değil, standart uygulamadan biliyorum; bazı kütüphaneler varsayılan olarak prompt'u da kayba katar, ayarı kontrol etmek lazım.)

Küçük bir örnek. Modelin 4 token'lık bir cevapta doğru token'lara verdiği olasılıklar 0,5 / 0,25 / 0,8 / 0,1 olsun:

| Token | p(doğru) | -ln p |
|---:|---:|---:|
| 1 | 0,50 | 0,693 |
| 2 | 0,25 | 1,386 |
| 3 | 0,80 | 0,223 |
| 4 | 0,10 | 2,303 |

Ortalama kayıp = (0,693 + 1,386 + 0,223 + 2,303) / 4 = 1,151. Bunun üssü `exp(1,151) ≈ 3,16`, yani modelin bu cevaptaki perplexity'si yaklaşık 3,16: "Her adımda kabaca 3 eşit olası seçenek arasında kalmış gibi."

### Stil, uzunluk ve "hangi cevap daha iyi?" yanılgısı

Derste şöyle bir bulgu işleniyor: Modeller cevap uzunluğu açısından birbirinden çok farklı, ve **tercihe dayalı değerlendirmede** (hem insan hem GPT tabanlı) güçlü bir uzunluk etkisi var (Dubois ve arkadaşları 2023). Buna karşılık bu stil faktörleri, standart benchmark skorlarını (çoğunlukla) pek etkilemiyor.

Bunun pratik anlamı ben için şu: Bir sohbet modelini "arena" tarzı karşılaştırmayla ölçüyorsan, modelin daha uzun yazması kaliteli olmasından bağımsız puan getirebilir. Veri seçerken de "uzun cevap = iyi cevap" tuzağına düşmemek gerek.

### Bilgi ekleyen SFT halüsinasyon yaptırabilir mi?

Ders bunu "folklor" olarak sunuyor: Model bilmediği gerçekler üzerinde fine-tune edilirse halüsinasyon artar (Schulman 2023 ve Gekhman 2023 anılıyor). Çıkarımlar:

1. Kuyruk (tail) bilgisi üzerinde fine-tune etmek istemeyebilirsin, kullanım senaryon o olsa bile.
2. Prensipte "doğruluk geri bildirimi" veren RL tarzı yöntemler yardımcı olabilir.
3. Dil modellerinde bilgi depolama ve çıkarma "karışık ve nüanslı".

Slaytlardaki Open Assistant örneği iyi bir mini vaka: Cevapta uydurma görünebilecek bir akademik atıf var. Soru şu: Model burada ne öğreniyor? Belirli bir makaleyi mi, yoksa "istenince atıf biçiminde bir şey üret" davranışını mı? Model o makaleyi gerçekten bilmiyorsa, ikincisini öğrenip içeriği uydurması beklenir. (Bu yorum benim; derste soru olarak bırakılmış.)

### Güvenlik verisi: azı çok işe yarıyor

Dersin en dikkat çekici sayılarından biri: Güvenlik açısından **yaklaşık 500 örnekle** belirgin iyileşme görülmüş; Alpaca tarzı 500 örnek eklemek modellerin güvenlik yönergelerini izlemesini sağlamış (slaytlarda hate speech ve Anthropic HH üzerinde gösteriliyor). Llama 2'de güvenlik SFT örnek sayısının "birkaç bin" mertebesinde olduğu belirtiliyor, ama ayrıntı seyrek.

### SFT özeti (derste verilen üç madde)

> 1. SFT, yeni davranış eklemekten çok pretraining'deki davranışı **çıkarırken** en iyi çalışır.
> 2. (Olgusal olarak doğru!) veri eklemek bazen zarar verebilir.
> 3. Doğru türden az miktarda veri (güvenlik, talimat izleme, stil) büyük fark yaratır, ama uzun kuyruk daha çok veriden yararlanır.

## Midtraining: talimat verisini pretraining'e karıştırmak

SFT'yi akademik ortamda "gradient descent yap, bitti" diye yapıyoruz. Ama bol hesaplama ve veri varsa talimat verisini ölçeklendirmek istersin; o zaman felaket unutma (catastrophic forgetting) sorunu çıkar. Dersteki "giderek yaygınlaşan fikir" şu üç adım:

```
1. Web / pretraining verisiyle ön eğitim
2. Talimat verisini pretraining karışımına kat (midtraining)
3. Kısa, gerçek bir talimat ayarı turu yap
```

Dersin ifadesiyle bu, birçok şirketin bildiği ama belgelemediği bir reçete; minicpm ve jetMoE gibi yayımlanmış örnekler var. Ders 16'daki Qwen3 Coder vakasında midtraining'in somut içeriği de görülüyor (GitHub depo düzeyi uzun bağlam verisi, sentetik ajan yörüngeleri vb.). Yani "midtraining" sadece teorik bir kavram değil.

## Bölüm 2: RLHF, yani taklitten optimizasyona

### Neden taklit yetmiyor? "G-V boşluğu"

Derste bunun adı **G-V gap** (generation-validation). Fikir: İnsanlar bir çıktıyı **yazmaktan** çok **seçmekte** iyidir. Dersteki örnek, haber özetleme çalışması (Zhang ve arkadaşları 2023): Dil modellerinin özetleri, insanların kendi yazdığı referans özetlerden daha çok tercih edilebiliyor. Yani SFT'nin "referans cevabı taklit et" hedefi, insanın aslında tercih ettiği şeyin üst sınırını koyuyor. Tercih verisi bu sınırı kaldırıyor.

### Tercih verisi nasıl toplanıyor?

Standart kurulum "ikili tercih": Aynı prompt'a iki cevap, anotatör hangisinin daha iyi olduğunu seçiyor. Derste şu noktalar işleniyor:

- **Yönergeler önemli:** InstructGPT ve Bard anotasyon yönergeleri örnek olarak gösteriliyor.
- **Anotatörler ve platformlar:** Modern dönemde uzman anotasyonuna kayış var, ücretler platforma göre çok değişiyor; kitle kaynaklı çalışmada kaliteyi doğrulamak ve yapay zeka kullanımını denetlemek zor, etik sorunlar da ayrı bir slaytta.
- **Demografi modeli kaydırıyor** (Santurkar ve arkadaşları 2023) ve **anotatörler üslubu belirliyor** (Hosking, Blunsom, Bartolo 2024).
- **LM ile üretilen geri bildirim:** GPT-4'ün ikili tercih verme konusunda şaşırtıcı derecede iyi olduğu gösteriliyor; sistem düzeyinde sıralama korelasyonu neredeyse mükemmel, anotatörler arası uyum düzeyine yakın. Bu yüzden UltraFeedback, Zephyr, Tulu 3, Olmo gibi çalışmalarda yapay zeka geri bildirimi sık kullanılıyor. Constitutional AI de kendi kendini eğitme örneği olarak anılıyor.
- **Uzunluk etkisi RLHF'in çok önemli bir yan sonucu** (Singhal ve arkadaşları 2024, Chen ve arkadaşları 2024).

Buradan çıkan ders: RLHF'in kalitesi algoritmadan önce **veriden** geliyor, ve veri bir sürü gizli etkenle (anotatör, uzunluk, üslup) karışık.

## Bölüm 3: PPO, kısa ve mantıklı sürüm

Derste PPO "orijinal ve çok titiz" yaklaşım olarak kısaca geçiliyor, ayrıntılı kod incelemesi Ders 16'ya bırakılıyor. Konsept üç denemeden oluşuyor:

1. **Politika gradyanı:** `grad E[R(z)] = E[ R(z) * grad log p_theta(z) ]`. Doğru ama varyansı çok yüksek.
2. **TRPO:** Problemi mevcut politika etrafında doğrusallaştır.
3. **PPO:** Olasılık oranını (ratio) bir epsilon aralığında kırp.

Dil modelinde ödül yapısı şöyle kuruluyor (InstructGPT/Stiennon'dan, standart halini yazıyorum):

```
Toplam ödül = r_phi(x, y)  -  beta * KL( pi_theta || pi_ref )
```

Ödül modeli, cevabın sonunda bir skor veriyor; KL cezası ise modelin başlangıç (SFT) modelinden çok uzaklaşmasını engelliyor. Neden gerekli? Çünkü ödül modeli kusurlu bir vekil. KL olmazsa politika, ödül modelinin açıklarını bulup oradan puan toplar.

Uygulamada (derste AlpacaFarm kodu üzerinden gösteriliyor, Ders 16'da ayrıntılı) bu KL token başına ekleniyor, tam ödül ise son token'a konuyor. Küçük bir örnek kuralım. 4 token'lık bir cevapta politika ile referans modelin log-olasılıkları:

| Token | log pi_theta | log pi_ref | fark (KL tahmini) |
|---:|---:|---:|---:|
| 1 | -1,2 | -1,5 | +0,3 |
| 2 | -0,5 | -0,9 | +0,4 |
| 3 | -2,0 | -1,8 | -0,2 |
| 4 | -0,3 | -0,6 | +0,3 |

Farkların toplamı 0,8. `beta = 0,05` ve ödül modeli skoru 2,0 ise token başına ödüller `-beta * fark`: -0,015, -0,020, +0,010 ve son token'da `-0,015 + 2,0 = 1,985`. Toplam: 1,96. Gördüğün gibi KL cezası bu örnekte küçük ama sürekli işleyen bir "ayak freni"; ödül ise tek bir yerde, sondan geliyor.

Dersin dürüst notu: "PPO'yu uygulamak için bir blog yazısının peşine düşüyorsan başın belada demektir" tarzı bir ima var (slayttaki metin dağınık okunuyor, o yüzden birebir alıntılamıyorum). Karmaşık bir uygulama, değer (value) modeli, ek ayarlar... Bu da DPO'nun çıkış noktası.

## Bölüm 4: DPO, ödül modelsiz RLHF

Derste "PPO'yu sadeleştirmek" şöyle çerçeveleniyor: Ödül modelini kaldır, çevrimiçi (on-policy) kısımları (rollout, dış döngü) kaldır; bunun yerine **iyi çıktının log-olasılığına gradyan adımı, kötü çıktıya negatif gradyan adımı** (uygun ağırlıkla) at.

Türetmenin üç adımı (derste "key steps" olarak veriliyor):

1. Parametrik olmayan varsayım: Politika sınıfı bütün politikalar olsun. O zaman KL'li RLHF hedefinin maksimize edicisi kapalı formda bulunur ve ödül, politika cinsinden yazılabilir (örtük ödül).
2. Ödülü politika ile parametrele.
3. Bu ödülü, ikili tercih (Bradley-Terry) olabilirlik kaybıyla eğit. Bu, aynı zamanda politikayı optimize eder.

Sonuç (standart DPO kaybı):

```
L_DPO = - log sigmoid( beta * [ (log pi_theta(y_w|x) - log pi_ref(y_w|x))
                              - (log pi_theta(y_l|x) - log pi_ref(y_l|x)) ] )
```

`y_w` seçilen (kazanan), `y_l` reddedilen (kaybeden) cevap. Parantez içindeki farkların her biri "referansa göre ne kadar olasılık artırdım" demek.

### Sayısal örnek: DPO adım adım

`beta = 0,1` alalım. Bir çiftte cümle düzeyinde log-olasılıklar (varsayımsal):

| | Politika | Referans | Fark |
|---|---:|---:|---:|
| Seçilen (y_w) | -12 | -13 | +1 |
| Reddedilen (y_l) | -15 | -14 | -1 |

Marj = `beta * (1 - (-1)) = 0,1 * 2 = 0,2`. Kayıp `-ln(sigmoid(0,2)) = 0,598`. Başlangıçta politika referansa eşitken marj 0 olur ve kayıp `-ln(0,5) = 0,693`. Biraz eğitimden sonra seçilenin log-olasılığı -11'e çıkıp reddedilenin -18'e düştüğünü düşünelim: Farklar +2 ve -4, marj `0,1 * 6 = 0,6`, kayıp 0,437. Model hata yapıp sıralamayı ters çevirmiş olsaydı (seçilen -14, reddedilen -13; farklar -1 ve +1) marj -0,2 ve kayıp 0,798 olurdu.

Gradyanın ağırlığı da öğretici. Derste "pozitife pozitif gradyan, negatife negatif gradyan, ödül modelinin **tahmin hatasıyla ölçeklenmiş**" deniyor. Formül olarak ağırlık `sigmoid(-marj)`:

| Durum | Marj | Gradyan ağırlığı |
|---|---:|---:|
| Eğitim başı (politika = referans) | 0 | 0,500 |
| Sıralama yanlış | -0,2 | 0,550 |
| Orta ilerleme | +0,2 | 0,450 |
| İyi ilerleme | +0,6 | 0,354 |

Yani model çifti doğru sıraladıkça o çiftten gelen gradyan sönüyor, yanlış sıraladığı çiftlere daha çok ağırlık veriyor. Bu, DPO'nun neden "kendiliğinden bir müfredat" gibi çalıştığını da açıklıyor. (Burada marjın küçük olması `beta = 0,1` seçiminden. Gerçekte log-olasılık farkları çok daha büyük olabilir.)

### DPO'nun sınırları (derste vurgulananlar)

- **Çevrimdışı:** Veri bir kez toplanıyor; politika geliştikçe bu veri onun dağılımından uzaklaşıyor. Yinelemeli yapılarak çevrimiçi hale getirilebilir.
- **Veri ikili tercih formunda olmak zorunda.** Ders 16'da "veri doğası gereği ikili değil" durumlarında (örneğin doğru/yanlış doğrulanabilir görevler) neden başka bir şeye ihtiyaç olduğunu göreceğiz.
- **Varyantlar çok:** Tulu 3'ten iki tanesi anılıyor: referans modelsiz **SimPO** ve **uzunluk normalize edilmiş DPO**. Uzunluk normalizasyonu, az önceki uzunluk etkisi sorununa doğrudan bir cevap.
- Llama'da DPO'nun beklenmedik bir yerde, **uzman iterasyonu (expert iteration) ile birlikte** kullanıldığı gösteriliyor.
- Ve dürüst bir not: "PPO da çalışıyor, hatta bazen daha iyi." RL ile ilgili ampirik sonuçların çoğu deney kurulumunun ayrıntılarına çok bağımlı.

## Bölüm 5: RLHF'te dikkat edilecekler

Dersin son bölümü iki tehlikeyi işliyor:

**1. Aşırı optimizasyon (overoptimization).** Çok farklı RLHF optimizasyon yöntemlerinde, vekil ödül yükselmeye devam ederken gerçek kalite bir noktadan sonra düşüyor (Goodhart yasasının tipik hali). Derste ilginç bir ayrıntı var: Bu davranış insan tercihlerinde ve gürültülü LM tercihlerinde görülüyor, **gürültüsüz LM tercihinde görülmüyor.** Yani sorun kısmen ödülün gürültüsünden geliyor. Bu da Ders 16'nın motivasyonu: Eğer ödülü gürültüsüz, doğrulanabilir hale getirebilirsek aşırı optimizasyon sorunu azalabilir mi?

**2. Mod çökmesi (mode collapse) / entropi kaybı.** RLHF sonrası modeller artık "olasılıksal model" gibi davranmıyor; varsayılan olarak kalibrasyon yok. Yani modelin "yüzde 80 eminim" demesinin istatistiksel bir karşılığı kalmayabiliyor.

## Kendi çalışmama çıkardıklarım

> Veri kalitesi ve biçimi, algoritma seçiminden önce gelir. DPO'yu "daha kolay PPO" diye seçmeden önce, tercih verimin gerçekten ikili ve yeterince temiz olup olmadığına bakmalıyım.

Pratikte: Uzunluğu kontrol etmeden tercih tabanlı skora güvenmiyorum; vekil ödül artarken gerçek kaliteyi ayrıca ölçmüyorsam aşırı optimizasyon riskini hesaba katıyorum.

## Sonuç

Bu dersten üç cümle aklımda kaldı:

1. **SFT taklittir, RLHF optimizasyondur.** İkisi farklı problemleri çözer: Biri "nasıl yazılır", diğeri "hangisi tercih edilir".
2. **RLHF'te veri, algoritmadan daha belirleyici ve daha kirli.** Anotatör, uzunluk ve üslup etkileri model davranışına doğrudan geçiyor.
3. **Ödülü ne kadar iyi ölçersen o kadar çok optimize edebilirsin.** Gürültülü insan tercihlerinde optimizasyon bir yerde çöküyor; bu da bir sonraki dersin, doğrulanabilir ödüllerle RL'in, doğal giriş noktası. O notlarımı da ayrı bir yazıda paylaştım.

Not: Bu yazıdaki sayısal örnekler (SFT kaybı, KL ödülü, DPO marjı) öğretmek için kurduğum varsayımsal örneklerdir; derste verilen sonuçlar değildir. Dersten aktardığım iddiaları slayt başlıklarından ve metinlerinden çıkardım, makale sonuçlarının ayrıntılarını (örneğin ilgili makalelerdeki tam sayılar) ayrıca doğrulamadım.
