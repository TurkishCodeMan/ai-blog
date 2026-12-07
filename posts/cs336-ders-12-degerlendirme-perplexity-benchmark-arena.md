---
title: "CS336 Ders 12: Bir Model 'İyi' mi? Perplexity, Benchmark'lar, Arena ve Değerlendirmeye Güvenmenin Sınırları"
date: "2026-12-07"
excerpt: "İki model arasında yüzde 2'lik bir fark varsa hangisi gerçekten daha iyi? Stanford CS336 Ders 12 notlarım: perplexity, sınav tipi benchmark'lar, Arena ve LLM-as-judge, agent değerlendirmesi, contamination ve güven aralıkları."
tags: ["LLM", "Evaluation", "Benchmark", "CS336"]
published: true
---

# Bir Model "İyi" mi? CS336 Ders 12 Notlarım: Değerlendirme

Bir modelin sayfasında "MMLU: 71,2" yazan bir tablo ile "MMLU: 69,8" yazan başka bir tablo gördüğümde ilk refleksim ilkini seçmek oluyordu. Sonra kendime sordum: Bu 1,4 puan neyin farkı? Bir kez daha ölçsem aynı çıkar mıydı? Soru kümesinde bir şey sızmış olabilir mi? Ve en önemlisi: Ben zaten MMLU çözen bir model mi istiyorum?

Bu yazı, Stanford CS336 (Spring 2026) Ders 12'nin, yani değerlendirme (evaluation) dersinin notlarım. Notebook'umda bu ders için neredeyse hiçbir şey yoktu, o yüzden içeriği ders betiğinden (lecture script) yeniden kurdum. Yazıda iki şeyi ayrı tutmaya çalışacağım: **"Derste vurgulanan"** şeyleri ve **benim kendi hesaplarım ya da açıklamalarım** olanları. İkincisini her seferinde belirteceğim. Formülleri düz metin kod bloğu olarak yazıyorum, aritmetiği Python ile kontrol ettim.

## Dersin çıkış noktası: Soyut kavramdan somut metriğe

Ders, önceki derslerde eğitimin her parçasının (mimari, optimizasyon, sistemler, scaling) konuşulduğunu, geriye "hangi veriyle eğiteceğiz?" sorusunun kaldığını söyleyerek başlıyor. Ama veriden konuşmadan önce şunu netleştirmek gerekiyor: Modelden ne davranış istiyoruz?

Değerlendirme dışarıdan mekanik görünür: prompt'lar tanımla, modele gönder, doğruluğu hesapla. Derste vurgulanan asıl zorluk şu:

> Soyut bir kavramı ("iyi model") somut bir metriğe çevirmek.

Ders bunu dört farklı "iyi" tanımıyla gösteriyor: benchmark'larda başarılı olan model (Artificial Analysis), benchmark'larda başarılı ve ucuz olan model, insanların cevabını tercih ettiği model (Arena) ve insanların gerçekten seçip para verdiği model (OpenRouter). Dördü de makul, dördü de farklı sıralama üretebilir. Dersin sonundaki ana mesaj da bu: **tek bir gerçek değerlendirme yoktur, neyi ölçmek istediğine göre seçersin.**

## Perplexity: En eski ve en pürüzsüz ölçüt

Dil modeli, token dizileri üzerinde bir olasılık dağılımı p(x). Derste verilen tanım:

```
perplexity = ( 1 / p(D) ) ^ ( 1 / |D| )
```

Burada D bir veri kümesi, |D| token sayısı. Yani veri kümesinin toplam olasılığının tersinin token başına geometrik ortalaması. Eğitimde zaten bunu düşürüyoruz, değerlendirmede de test kümesinde ölçüyoruz. Klasik dönem böyle işliyordu: Penn Treebank, WikiText-103, One Billion Word Benchmark gibi veri kümelerinde, eğitim ve test bölmesi aynı dağılımdan. Derste anılan örnek: One Billion Word'de CNN+LSTM modelleriyle perplexity 51,3'ten 30,0'a inmiş.

Perplexity'yi sezgisel kılmak için kendi hesabım (derste yok): Token başına ortalama loss'u doğal logaritma ile `L` dersek perplexity `exp(L)` olur. Çünkü:

```
log perplexity = -(1/|D|) * log p(D) = ortalama token loss = L
```

| Ortalama loss (nat) | Perplexity |
|---:|---:|
| 2,0 | 7,39 |
| 2,3026 | 10,00 |
| 3,0 | 20,09 |

Perplexity 10 demek, modelin her adımda yaklaşık 10 eşit olasılıklı seçenek arasında kaldığı anlamına geliyor. Bu yorum bana her zaman "etkin dallanma faktörü" olarak yardımcı oldu. Loss'u scaling law yazısında da konuşmuştum: loss üstel olarak perplexity'ye dönüşüyor, ama ikisi aynı bilgiyi taşıyor.

Dikkat edilecek yer: perplexity token başına olduğu için **tokenizer değişince sayılar karşılaştırılamaz** hale gelir. Bu derste açıkça geçmiyor, benim ekimim. Farklı tokenizer'lı iki modeli karşılaştırmak istiyorsan bit per byte gibi tokenizer'dan bağımsız bir normalizasyon gerekir.

### GPT-2 ve dağılım dışı değerlendirme

Derste GPT-2 örneği önemli bir kırılmayı gösteriyor: WebText (Reddit'ten linklenen sitelerden 40 GB metin) üzerinde eğitilen GPT-2, standart veri kümelerinde zero-shot, yani **dağılım dışı (out-of-distribution)** değerlendiriliyor. Derste vurgulanan gözlem: Transfer yardımcı olduğu için küçük veri kümelerinde (PTB) iyi çalışıyor, büyük veri kümelerinde (1BW) o kadar değil.

### "Perplexity is all you need" (ders bunu "bilimden çok inanç" diye niteliyor)

Argüman şöyle: Gerçek dağılım t, model p ise en iyi perplexity H(t), ve ancak p = t olduğunda elde edilir. p = t ise her görevi çözersin, çünkü `p(çözüm | problem)` doğru dağılımdır. Dolayısıyla perplexity'yi düşürmeye devam edersek sonunda "AGI'ye ulaşırız". Ders bu argümana kendisi "more faith than science" diyor. Ben de aynı şekilde okuyorum: Doğru bir sınır koşulu ama sonlu veri, sonlu model ve sonlu zamanda bir şey garanti etmiyor.

Ters yönde de bir eleştiri var: **Perplexity ihtiyacından fazlasını ölçüyor.** Ders şu örneği veriyor: "Stanford 1885'te kuruldu" cümlesinde "kuruldu" gibi bazı token'lar ilgili bilgiyle ilgisiz olabilir, ama perplexity hepsini cezalandırır. Çözüm: koşullu perplexity,

```
p( yanıt | prompt ) ^ ( 1 / |yanıt| )
```

(Derste olasılığın üssü bu şekilde yazılmış. Perplexity için tersini alırsın, yönü karıştırma: yüksek olasılık, düşük perplexity.) Ayrıca bazı benchmark'ların kılık değiştirmiş perplexity olduğu da söyleniyor: LAMBADA (boşluk doldurma) ve HellaSwag (çoktan seçmeli cümle tamamlama).

Bir de operasyonel uyarı var: Perplexity liderlik tablosu işletiyorsan kullanıcıların gönderdiği modelin olasılıklarının gerçekten geçerli olduğuna (toplamlarının 1 olduğuna) **güvenmen** gerekiyor. Çünkü `log_prob = LM(test_data)` hesabını sen kendin yapamıyorsun. Aşağı akış görevlerinde ise yanıtı sen üretip doğruluğu kendin hesaplıyorsun, hile payı daha az.

Dersin özeti: Perplexity hâlâ yoğun kullanılıyor (pürüzsüz scaling law'lar sağlıyor), ama "gerçek dünya durumlarını" yakalayan benchmark'lara da ihtiyaç var.

## Sınav tipi benchmark'lar: Kontrol var, gerçekçilik yok

Sınavların iyi tarafı: Konuyu ve zorluğu kontrol edebilirsin, doğru cevap belirsiz değildir, notlandırması kolaydır.

| Benchmark | Derste anlatılan özellik |
|---|---|
| MMLU | 57 konu, çoktan seçmeli, internetten öğrenciler tarafından toplanmış sorular. Adına rağmen dil anlayışı değil bilgiyi ölçüyor |
| MMLU-Pro | Gürültülü/basit soruları atmış, 4 şıkkı 10 şıka çıkarmış, chain of thought ile değerlendirilmiş. Doğruluk 16 ile 33 puan arası düşmüş (derste "16% to 33%" yazıyor) |
| GPQA | 61 doktoralı Upwork yüklenicisinin yazdığı sorular. Doktora uzmanları yüzde 65, Google erişimli uzman olmayanlar 30 dakikada yüzde 34, GPT-4 yüzde 39 |
| HLE (Humanity's Last Exam) | 2500 soru, çok modlu, çoktan seçmeli ve kısa cevap. Soru yazarlarına 500 bin dolarlık ödül havuzu, öncü LLM'lerle filtrelenmiş |

Dersin ortak çıkarımı: Modeller iyileştikçe benchmark'lar doyuyor ve zorluk artıyor. Çoktan seçmeli format istenildiği kadar zor yapılabilir. Ama gerçek kullanımı yakalamıyor: Gerçek kullanım açık uçlu ve çoğu zaman tek doğru cevabı yok.

### MMLU-Pro'daki 10 şık neden önemli? (kendi hesabım)

Şık sayısı sadece soruyu zorlaştırmıyor, **rastgele tahmin tabanını** da değiştiriyor: 4 şıkta tesadüfen yüzde 25, 10 şıkta yüzde 10. Yani 4 şıklı bir testte "yüzde 70" ile tabandan 45 puan yukarıdasın, 10 şıklı testte aynı skor tabandan 60 puan yukarısı. Derste şık sayısının tabanı değiştirdiği ayrıca söylenmiyor, ama doyma ve ayırt edicilik tartışmasının parçası bence.

## Benchmark skorundaki fark ne zaman gürültüdür? (kendi hesabım)

Bu bölüm derste yok. Ders sadece raporlama normu olarak "insanlar güven aralığı raporlamalı" diyor. Ben bunu sayıya dökmek istedim, çünkü açılış sorumun cevabı burada.

N soruluk bir testte gerçek doğruluğu p olan bir modelin ölçülen doğruluğunun standart hatası (sorular bağımsız varsayımıyla):

```
SE = sqrt( p * (1 - p) / N )
%95 aralık ≈ ölçülen ± 1,96 * SE
```

Ölçülen doğruluk %70 olsun:

| Soru sayısı N | SE | %95 aralık |
|---:|---:|---:|
| 100 | 0,0458 | 61,0 - 79,0 |
| 500 | 0,0205 | 66,0 - 74,0 |
| 1.000 | 0,0145 | 67,2 - 72,8 |
| 14.000 | 0,0039 | 69,2 - 70,8 |

Bir model için 1.000 soruda yaklaşık ±2,8 puan. İki modelin farkı için daha da kötü: Bağımsız iki ölçümün farkının standart hatası `sqrt(2) * SE`, yani 1.000 soruda iki model de %70 çevresindeyse fark için yaklaşık ±4,0 puan. Başlangıçtaki 71,2 ile 69,8 farkı (1,4 puan), 1.000 soruluk bir testte bu yüzden gürültüden ayırt edilemez.

Bu hesabın iki dürüst kusuru var. Birincisi, aynı soruları iki modele de sorduğumuzda sonuçlar eşleşiktir (paired), bu da farkın varyansını genelde küçültür. Yani gerçek belirsizlik bağımsız hesaptan daha az olabilir. İkincisi, MMLU gibi kümelerde sorular birbirinden bağımsız örnekler değil, etiket gürültüsü ve hatalı sorular da var. Bu yüzden bu rakamları "kabaca ölçek" diye alıyorum.

### pass@k: Kod gibi görevlerde k denemenin başarısı (kendi eklemem)

Derste pass@k formülü geçmiyor (agent benchmark'ları ve ilerideki derste "pass@100" ifadesi geçiyor), ama kod ve agent değerlendirmelerinde çok görüldüğü için ekliyorum. Her problem için n örnek üretip c tanesini doğru bulduysan, k denemeden en az birinin doğru olma olasılığının yansız tahmini:

```
pass@k = 1 - C(n - c, k) / C(n, k)
```

Örnek: n = 10, c = 3.

| k | pass@k |
|---:|---:|
| 1 | 0,300 |
| 2 | 0,533 |
| 5 | 0,917 |
| 10 | 1,000 |

Naif hesap `1 - 0,7^5 = 0,832` olurdu. Gerçeğe (0,917) uzak, çünkü örnekleri yerine koyarak çekiyormuş gibi davranıyor. n = 10 örnekte 3 doğru varsa 5'lik bir çekilişte hepsi yanlış olma ihtimali kombinasyonla hesaplandığında daha da küçük. Not: Bu tahminin kendisi de n küçükken gürültülü.

## Açık uçlu sohbet: Arena, Elo ve LLM-as-judge

Ders şu soruyla başlıyor: Kimse AI asistanına çoktan seçmeli sınav sorusu sormuyor. "Pancar salatasına keçi peyniri ekleyeceğim, hangi otlar uyar?" gibi sorunun tek doğru cevabı yok. Açık uçlu cevabı nasıl değerlendiririz?

### Chatbot Arena (şimdiki adıyla Arena AI)

Derste anlatılan veri toplama: İnternetten rastgele biri prompt yazıyor, anonim iki rastgele modelden cevap alıyor, hangisinin daha iyi olduğunu seçiyor. Sıralama ikili karşılaştırmalardan Elo modeliyle çıkarılıyor:

```
P(A, B'yi yener) = 1 / ( 1 + 10^( (ELO_B - ELO_A) / 400 ) )
```

Modelin parametreleri (her modelin Elo'su), gözlenen ikili karşılaştırmaların olasılığını maksimize edecek şekilde uydurulur. Elo farkının ne anlama geldiğini hesapladım:

| Elo farkı (A - B) | A'nın kazanma olasılığı |
|---:|---:|
| 0 | %50,0 |
| 100 | %64,0 |
| 200 | %76,0 |
| 400 | %90,9 |

Yani 100 puanlık bir Elo farkı, "A 10 karşılaşmanın yaklaşık 6,4'ünü kazanır" demek. Liderlik tablosunda yan yana duran modellerin 10-20 puanlık farkları ise yüzde 51-53 mertebesinde kazanma oranına karşılık geliyor, ve bunlar da bir güven aralığıyla gelmeli.

Derste sayılan özellikler: Gerçek dünya prompt'ları (kullanıcılara ücretsiz, gerçekten kullanma teşviki var), model eklendikçe dinamik, her modele aynı prompt'u vermek zorunda değilsin (insan puanladığı için önemli). Sorular ise açık: Bu insanlar kim, önyargıları ne, spam var mı? Tercih ikili ve **stil ile doğruluğu karıştırıyor**. İnsan doğruluğu nasıl değerlendiriyor, dalkavukluğa (sycophancy) açık mı?

### AlpacaEval ve WildBench: İnsanı LLM ile değiştirmek

- **AlpacaEval (2023):** 805 talimat, ölçüt, baz modele (GPT-4 preview) karşı kazanma oranı; hakem de GPT-4 preview. Derste vurgulanan problem: LLM hakemler uzun cevapları kayırıyor ve bu liderlik tablosunun oyunlanmasına yol açmış. AlpacaEval 2.0 bu yanlılığı regresyonla düzeltiyor. "Metriği nasıl değerlendiririz?" sorusuna cevap: Arena (insan) ile korelasyon.
- **WildBench:** 1M insan-sohbet botu konuşmasından 1024 örnek, hakem GPT-4 turbo, bir kontrol listesi (checklist) ile, yani "hakem için CoT" gibi. Arena ile iyi korelasyonlu; derste "fiili sağduyu kontrolü" olarak anılıyor.

Burada kendi çıkarımım: 805 prompt'luk bir kazanma oranı için %50 civarında SE `sqrt(0,5*0,5/805) = 0,0176`, yani ±3,5 puanlık %95 aralık. Bu iki model arasında 3 puan farkı olan bir AlpacaEval sıralamasına temkinli bakmak gerektiğini gösteriyor (örneklerin bağımsız olduğu varsayımıyla; bu da kaba bir ölçek).

Dersin özeti bence çok işe yarar:

> Benzer cevaplar arasındaki ikili karşılaştırmalar daha yüksek sinyal verir. İnsan ya da LLM hakem, önyargılara dikkat et. Kontrol listesi/rubric güvenilirliği artırır.

## Agent değerlendirmesi: Ne söylediğini değil, ne yaptığını ölç

Derste geçiş şöyle: Önce modelin ne **söylediğini** değerlendirdik, şimdi ne **yaptığını**. Agent = dil modeli + scaffold (LM'yi nasıl kullanacağına karar veren mantık).

| Benchmark | Derste anlatılan |
|---|---|
| SWE-Bench | 12 Python deposundan 2294 görev. Kod tabanı ve issue verilir, PR gönderilir, metrik birim testleri |
| Terminal-Bench | Terminal ortamları. 93 katkıcıdan 229 görev toplanmış, 89 görev Terminal-Bench 2.0'ı oluşturuyor |
| CyBench | 40 CTF görevi, zorluk ölçüsü olarak ilk çözüm zamanı |
| MLE-Bench | 75 Kaggle yarışması (model eğitmek, veri işlemek gerekiyor) |

Scaffold bölümünde sayılan teknikler: açık planlama (todo listesi), hiyerarşik delegasyon (alt agent'lar, temiz bağlam), kalıcı bellek (dosya okuma/yazma), "aşırı bağlam mühendisliği" (süreç hakkında daha çok açık talimat).

Ana çıkarım, benim için en kritik olanı: **Agent değerlendirmek, scaffold ile dil modelini birlikte değerlendirmektir.** Aynı model iki farklı scaffold ile iki farklı sayı verir. Bir benchmark tablosunda yalnızca model adı yazıyorsa, scaffold bilgisi eksik demektir.

## Saf akıl yürütme ve güvenlik (kısaca)

**ARC-AGI:** Dersin söylediğine göre insanlar için yüzde 100 çözülebilir, YZ için zor, her görev benzersiz olduğundan ezberlemek yardım etmiyor. ARC-AGI-1 (2019), ARC-AGI-2 (Mart 2025, çok adımlı akıl yürütme), ARC-AGI-3 (Mart 2026, etkileşimli ortamlar). Derste vurgulanan: Önceden eğitilmiş dil modelleri iğneyi oynatmadı, akıl yürütme modelleri (o1, o3) işleri uçurmaya başladı. Hedef bilgiyi akıl yürütmeden ayırmak (bunu yapmak zor) ve insan akıl yürütmesiyle sınırlı kalıyor.

**Güvenlik:** HarmBench (510 zararlı davranış), AIR-Bench (düzenleyici çerçeve ve şirket politikalarından 314 risk kategorisi, 5694 prompt). Jailbreak: GCG, güvenliği aşan prompt'ları otomatik optimize ediyor ve açık ağırlıklı modellerden (Llama) kapalı modellere (GPT-4) aktarılıyor. Derste "güvenlik nedir?" sorusunun kendisi bağlama bağlı sayılıyor: Siyaset, hukuk ve toplumsal normlar ülkeden ülkeye değişiyor, riskler de çok çeşit (halüsinasyon, dalkavukluk, suça yardım...). Ayrıca çift kullanım (dual-use) konusu: Yetenekli bir siber güvenlik agent'ı hem sisteme sızmak hem de sızma testi için kullanılabilir.

## Gerçekçilik (ecological validity)

Ders şu kavramı tanıtıyor: Bir değerlendirme gerçek kullanımı ne kadar yakalıyor? GPQA gibi sınavlar gerçek kullanımdan uzak, Arena prompt'ları gerçek ama dağılım kontrolsüz. Daha gerçekçi örnekler: GDPVal (ABD GSYH'sine göre en büyük 9 sektörden 44 meslek, görevleri yaklaşık 14 yıllık deneyimli profesyoneller hazırlamış), MedHELM (29 klinisyenden 121 klinik görev, standart sınavların yerine), Clio (gerçek kullanıcı verisini dil modeliyle analiz edip genel örüntüleri paylaşıyor). Ders dürüstçe ekliyor: **gerçekçilik ve mahremiyet bazen birbiriyle çelişiyor.**

## Değerlendirme geçerli mi? Contamination ve veri kalitesi

Makine öğrenmesi 101: Test kümesinde eğitme. Foundation model öncesinde ImageNet ve SQuAD'da net train-test bölmeleri vardı. Bugün "internette eğitiyoruz ve veriyi söylemiyoruz."

Derste sıralanan dört yol:

1. **Modelden çıkarım:** Veri noktalarının değiştirilebilirliğinden (exchangeability) yararlanarak train-test örtüşmesini modelden tahmin etmek.
2. **Raporlama normları:** Sağlayıcılar train-test örtüşmesini raporlasın, insanlar güven aralığı raporlasın.
3. **Taze değerlendirmeler:** LiveCodeBench, UncheatableEval gibi yeni web sayfalarını kazıyanlar. Uyarı: Zaman damgaları kopyalama yüzünden her zaman güvenli değil.
4. **Özel değerlendirmeler:** Şirket içi kod tabanları, kişisel yazılar. Derste "perplexity için en kolayı" deniyor.

Veri kalitesi tarafı: SWE-Bench'in düzeltilip SWE-Bench Verified'ın çıkarılması, benchmark'ların "Platinum" sürümleri, ve agent benchmark'larında yetersiz test senaryoları ya da önemsiz bir agent'ın görevi çözebilmesi gibi sorunlar. Docent, agent izlerini LLM ile inceleyip problemleri tespit etmek için anılıyor.

Benim bu bölümden çıkardığım pratik kural: **Bir benchmark sonucunu okurken önce "bu test kümesi eğitim verisinde olabilir mi" diye sor.** Cevap bilinmiyorsa skoru üst sınır gibi oku.

## Ne için, neyi değerlendiriyoruz?

Ders, değerlendirmenin dört farklı amacını sıralıyor:

1. Kullanıcı ya da şirket bir satın alma kararı veriyor (A modeli mi B modeli mi, örn. müşteri hizmetleri botu için).
2. Araştırmacılar modelin ham yeteneğini ölçmek istiyor.
3. Bir modelin fayda ve zararlarını anlamak istiyoruz (iş ve politika nedenleriyle).
4. Model geliştiriciler iyileştirmek için geri bildirim istiyor.

Ve **neyi** değerlendirdiğimiz: Foundation model öncesinde **yöntemleri** değerlendiriyorduk (standart train-test bölmeleri). Bugün çoğunlukla **modelleri/sistemleri** (her şey serbest). İstisna: nanoGPT speedrun. Veri sabit, hedef belirli bir validation loss'a ulaşma süresi. Yöntem değerlendirmek algoritmik yeniliği teşvik eder, model/sistem değerlendirmek son kullanıcıya yararlıdır. Her iki durumda da **oyunun kuralları açıkça tanımlanmalı.**

## Kendi kontrol listem

Derse göre ve kendi eklemelerimle, bir sonucu okurken ya da kendi değerlendirmemi kurarken sorduğum sorular:

| Soru | Neden |
|---|---|
| Ölçmek istediğim şey ne, metrik onu gerçekten ölçüyor mu? | Soyut kavram, somut metrik uçurumu |
| Kural belirli mi: yöntem mi, model mi, agent mı? | Scaffold ve veri farkı skoru belirler |
| Fark güven aralığının içinde mi? | 1.000 soruda ±2-4 puan |
| Test kümesi eğitimde olabilir mi? | Contamination |
| Hakem insan ya da LLM ise yanlılığı (uzunluk, stil) kontrol edilmiş mi? | AlpacaEval örneği |
| Hedef kullanıma ne kadar benziyor? | Ekolojik geçerlilik |
| Test kümesinin kendisi hatasız mı? | Verified/Platinum sürümler |

## Takeaway

Bu dersten aklımda kalan tek cümle şu: **Bir sayı, onu üreten soruyla birlikte anlamlıdır.** Perplexity pürüzsüz ve eğitime yakın olduğu için scaling ve geliştirme sırasında vazgeçilmez. Sınav benchmark'ları kontrollü ama gerçek kullanımdan uzak. Arena gerçek ama gürültülü ve stile duyarlı. Agent skorları model kadar scaffold'u da ölçüyor. Hepsinin üstüne, bilmediğimiz bir eğitim verisi var.

Artık bir tablo gördüğümde şu sırayla düşünüyorum: Ne ölçülmüş, kural ne, fark gürültüden büyük mü, ve ben aslında hangi karar için bakıyorum? Cevaplar belli değilse tablo bana bilgi değil, süs veriyor.

Bir sonraki yazıda dersin devamı niteliğindeki veri konusuna geçiyorum: Eğitim verisi nereden geliyor?
