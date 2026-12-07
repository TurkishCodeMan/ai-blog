---
title: "CS336 Ders 13: Eğitim Verisi Nereden Geliyor? Common Crawl, Kitaplar, Kod ve Telif Meselesi"
date: "2026-12-07"
excerpt: "'Modeller tüm internetle eğitiliyor' cümlesi neden yanlış? Stanford CS336 Ders 13 notlarım: crawler'ın sınırları, telif ve fair use, Common Crawl, Wikipedia, GitHub ve C4'ten FineWeb, DCLM ve Nemotron-CC'ye veri kümelerinin evrimi."
tags: ["LLM", "Pretraining", "Data", "Common Crawl", "CS336"]
published: true
---

# Eğitim Verisi Nereden Geliyor? CS336 Ders 13 Notlarım

Bir dil modelini sıfırdan eğitmeyi düşündüğüm dönemde, mimari, optimizer ve dağıtık eğitim konularını bir şekilde öğrendiğimi hissettim. Sonra basit bir soru aklıma geldi: **Veri nerede?** "Internet'te" demek kolay. Peki ben bir sabah kalkıp "internet verisi" indirmek istesem tam olarak ne yapardım, hangi komutu çalıştırırdım ve onu indirmeye hakkım var mı?

Bu yazı, Stanford CS336 (Spring 2026) Ders 13'ün notlarım. Notebook'umda bu ders için neredeyse hiç not yoktu, bu yüzden içeriği ders betiğinden yeniden kurdum. Yazı boyunca iki şeyi ayrı tutacağım: **derste vurgulanan** bilgiler ve **kendi hesapladığım ya da yorumladığım** şeyler. Sayısal örneklerin aritmetiğini Python'da kontrol ettim.

Bir uyarı: Telif bölümü hukuki tavsiye değil. Derste anlatılanın benim anladığım özeti, ve bu alan hızla değişiyor.

## Dersin tezi: Veri gökten düşmez

Ders şu iddiayla açılıyor: Dil modeli eğitiminde doğru yapılması gereken en önemli şey veri. Gerekçelerden biri, şirketlerin ne açıkladığına bakmak. Llama 3 gibi açık ağırlıklı modeller mimariyi ve hatta eğitim prosedürünü ayrıntılı paylaşıyor, ama veri hakkında neredeyse hiçbir bilgi vermiyor. Derste sayılan gizlilik nedenleri iki tane: rekabet ve telif sorumluluğu.

Bir başka vurgu: Mimari ve sistem işleri belli bir noktada çözülür, ama veri **uzun kuyruklu bir problem** ve insan emeğiyle ölçekleniyor. Foundation model öncesinde veri işi, denetimli öğrenme için ağır etiketlemeydi. Şimdi etiketleme azaldı ama kürasyon ve temizlik devam ediyor.

### Eğitim aşamaları

Derste anlatılan üç aşama:

| Aşama | Veri |
|---|---|
| Pre-training | Ham metin (örn. web dokümanları) |
| Mid-training | Yetenekleri artırmak için yüksek kaliteli veri |
| Post-training | Sohbet kayıtları ya da pekiştirmeli öğrenme |

Çizgiler pratikte bulanık ve daha fazla aşama olabilir, ama genel eğilim şu: **Eğitim boyunca büyük miktarda düşük kaliteli veriden küçük miktarda yüksek kaliteli veriye gidiyoruz.** Terminoloji de verilmiş: Base model pre-training ve mid-training sonrası, instruct/chat model post-training sonrası. Ders, base modellerin giderek yayımlanmadığını da söylüyor.

Ders bu üç aşamayı OLMo 2 üzerinden örnekliyor: Pre-training, Dolmino ile mid-training, Tulu ile post-training. Yani her aşamanın ayrı bir veri kümesi var ve her birinin nasıl seçildiği ve işlendiği ayrı bir soru. Bu ve sonraki ders o soruyu cevaplıyor.

## "İnternetin tamamı" yanlış bir ifade

Sık duyulan cümle: "Dil modelleri tüm internetle eğitiliyor." Ders bunu iki adımda inceltiyor. Birincisi, internet değil herkese açık web. İkincisi, o da tam doğru değil. Web canlı sunuculardan oluşuyor:

```
$ curl https://cs336.stanford.edu/
```

Canlı sunucuda eğitemezsin. Bir **crawler** gerekiyor: Tohum kümesinden başlayıp sayfaları keşfediyor ve indiriyor. Ama keşfettiğin her şeyi indirip eğitemezsin, çünkü:

- **Dinamik içerik:** Birçok site artık bir uygulama. URL değişmiyor, içeriğe ulaşmak için düğmelere tıklamak ve form göndermek gerekiyor (derste Discord ve wandb örnek).
- **Kimlik doğrulama:** Giriş ve çoğu zaman ödeme gerekiyor (Facebook, X, LinkedIn, NYTimes).
- **Teknik kısıtlar:** `robots.txt` (gönüllü bir kural), Cloudflare gibi bot tespiti ve CAPTCHA, IP ya da ülke engelleri, hız limitleri.
- **Hukuki kısıtlar:** Kullanım şartları botla indirmeyi yasaklayabilir, kopyalama lisansın olmayabilir.

Derste "decline of consent" çalışması anılıyor: C4, RefinedWeb ve Dolma'daki URL'lerin robots.txt ve kullanım şartı kısıtlamalarına bakılmış ve kısıtlamaların zamanla arttığı gösterilmiş. Ayrıca iyi davranmayan crawler'lar sunucu yükünü artırıp siteye maliyet çıkarabiliyor.

**Gölge kütüphaneler** (Library Genesis, Z-Library, Anna's Archive, Sci-Hub) de teknik olarak web'in parçası. Derste şöyle özetleniyor: Telifi ve ödeme duvarlarını aşıyorlar, kapatma emirleri ve davalarla karşılaştılar. Bazıları bunun "serbest olması gerekeni serbest kıldığını" savunuyor, ama hukuk açısından bu korsanlık ve telif ihlali. Derste verilen ölçek: LibGen yaklaşık 4M kitap (2019), Sci-Hub yaklaşık 88M makale (2022).

## Telif: Ne kullanabilirim?

Derste telif hukuku (ABD odaklı) şöyle özetleniyor.

- Fikri mülkiyetin amacı yaratıcılığı teşvik etmek. Türleri: telif hakkı, patent, ticari marka, ticari sır.
- Telif hakkı "sabitlenmiş özgün eserler"i koruyor. Fikirleri değil **ifadeyi** (quicksort fikri serbest, onu yazan kod değil). Koleksiyonlar (örn. telefon rehberleri) seçim ya da düzenlemede yaratıcılık yoksa korunmuyor.
- Kapsam 1909'da "yayımlanmış"tan 1976'da "sabitlenmiş"e genişledi. **Kayıt zorunlu değil** (patentin aksine), eşik çok düşük (web siteniz bile telifli). Dava açabilmek için kayıt gerekiyor (derste 65 dolar).
- Derste süre "75 yıl" olarak anılıyor, sonra kamu malı oluyor (Shakespeare, Beethoven, Project Gutenberg'in çoğu). Not: Bu süre yargı bölgesine ve eser türüne göre değişiyor, genel kural yazarın ömrü artı 70 yıl gibi bir düzen, ben "75" rakamına kesin gözle bakmıyorum.

Dersin sonucu: **İnternetteki hemen her şey telifli.** Telifli bir eseri kullanmanın iki yolu var: lisans almak ya da fair use'a başvurmak.

### Lisanslar

"Lisans, dava açmama sözüdür" diye bir tanım geçiyor derste. Creative Commons (Lessig ve Eldred, 2001) serbest dağıtımı mümkün kılıyor: Wikipedia, Khan Academy, Flickr'dan 307 milyon görsel, YouTube'dan 10 milyon video gibi. Birçok geliştirici de doğrudan lisans anlaşması yapıyor: Google-Reddit, OpenAI-Shutterstock, OpenAI-StackExchange.

### Fair use (bölüm 107)

Dört faktör: kullanımın amacı ve niteliği (eğitsel ve dönüştürücü kullanım lehine), eserin niteliği (olgusal lehine), kullanılan miktar (parça lehine), piyasaya etkisi. Derste örnekler: bir filmi izleyip özet yazmak, algoritmayı yeniden yazmak (ifadeyi kopyalamamak), Google Books'un alıntı göstermesi.

Dikkatimi çeken iki nokta oldu:

> Telif kelimesi kelimesine ezberleme değil, anlam (ve ekonomi) ile ilgilidir.

Harry Potter'ın olay örgüsü ve karakterleri telif konusu olabilir, parodi muhtemelen fair use. Dil modelleri için derste sıralanan değerlendirmeler: Verinin kopyalanması (eğitimin ilk adımı) zaten bir ihlal olabilir, model dönüştürücü olmalı (genel fikri, örneğin büyücüleri öğrenmeli, somut ifadeyi, yani Harry Potter'ı değil), ve modeller, telif hukukundan bağımsız olarak, yazarların ve sanatçıların piyasasını etkileyebilir. Üstüne **kullanım şartları** ek kısıt koyabilir: Derste örnek, YouTube'un Creative Commons lisanslı videolarda bile indirmeyi yasaklaması.

### Davalar (derste anlatıldığı kadarıyla)

- **NYT v. OpenAI (2023):** Makalelerin eğitim ve yeniden üretimi iddiası.
- **Bartz ve diğerleri v. Anthropic:** Milyonlarca kitabı korsanla edinme ve eğitim iddiası. Derste anlatılan: 2025 özet kararı eğitimin fair use olduğunu, ama korsan kopyaların (eğitim yapılmasa bile) olmadığını söylemiş, satın alınıp taranan kopyalar da fair use ama "çok geç". Sonuç: 1,5 milyar dolarlık uzlaşma.
- **Kadrey ve diğerleri v. Meta:** 2025 özet kararı, bu örnekte kitaplarla eğitimin fair use olduğu yönünde. Torrent iddiası beklemede.

Dersin özeti: Şimdiye kadar eğitim (belirli örneklerde) fair use sayıldı ama genelde belirsiz, korsan kitap açıkça yasadışı, alan hızla evriliyor. Ben bu bölümden hukuk değil, **mühendislik kararı** çıkarıyorum: Verinin nereden geldiğini kaydet. "Nereden aldım?" sorusunun cevabı sonradan lazım olabilir.

## Common Crawl: Herkesin başlangıç noktası

Common Crawl, 2007'de kurulan kâr amacı gütmeyen bir kuruluş. Derste verilen rakamlar: Yaklaşık her ay bir crawl (3 ile 5 milyar sayfa ekliyor), toplamda 300 milyar sayfa. Nisan 2026 crawl'ı 2,19 milyar sayfa ve 372,2 TB.

Bir sayfanın ortalama büyüklüğü (kendi hesabım):

```
372,2 TB / 2,19 milyar sayfa ≈ 170 KB / sayfa
```

Yani sayfa başına yaklaşık 170 KB ham HTTP yanıtı. Bunun büyük kısmı işaretleme, script ve stil. Gerçek metin çok daha küçük. Bu hesabın nedeni şu: Ham büyüklük ile eğitilebilir metin miktarı arasında büyük bir fark var, ve aşağıdaki "huni" bu farkı gösteriyor.

Common Crawl, Apache Nutch kullanıyor: Tohum URL'lerden (en az yüz milyonlarca) başla, kuyruktan bir URL çek, indir, bağlantıları kuyruğa ekle. Derste sayılan politikalar: seçim (hangi sayfalar), nezaket (robots.txt, sunucuyu aşırı yükleme), tekrar ziyaret (sayfa ne sıklıkla değişiyor). Zorluk: URL'ler dinamik ve birçok URL aslında aynı içeriğe çıkıyor.

### WARC mi WET mi?

İki format var: **WARC** ham HTTP yanıtı (HTML), **WET** metne çevrilmiş hali ve bu dönüşüm kayıplı. Derste HTML'den metne çevirme aracının önemi vurgulanıyor (trafilatura, resiliparse, jusText): DCLM çalışması dönüşümün aşağı akış görev doğruluğunu etkilediğini gösteriyor. The Pile ekibi WARC'tan jusText ile metin çıkarmanın WET'ten daha iyi olduğunu, RefinedWeb de WARC'tan trafilatura kullandığını söylüyor.

Bu bana şu dersi verdi: Boru hattının en başındaki "sıradan" bir adım, sonraki hiçbir adımın telafi edemeyeceği kayıp yaratabilir.

## Daha özel kaynaklar

- **Wikipedia:** 2001'de kuruldu, derste 2026 Mayıs itibarıyla 361 dil sürümünde 67 milyon makale. Özgün düşünce yok, "belirginlik" (notability) kriteri var, periyodik dump'lar yayımlanıyor (crawl gerekmiyor). Derste geçen ilginç bir yan not: **veri zehirleme.** Dump alınmadan hemen önce kötü niyetli düzenleme yapıp geri alınmadan dump'a girmesini sağlamak mümkün. Çıkarım: Yüksek kaliteli kaynaklar bile kötü içerik taşıyabilir.
- **GitHub:** 2008'de kuruldu, derste 420 milyondan fazla depo (28 milyon herkese açık). Çok kopya var (fork'lar). İzin verilen: permissif lisanslı (MIT, Apache) herkese açık depolara. Depo git protokolüyle, metadata (issue, PR, yorum) GitHub API ve GitHub Archive ile. Software Heritage ise depo odaklı bir kâr amacı gütmeyen arşiv.
- **arXiv:** 1991'den beri, yaklaşık 3M gönderi, LaTeX kaynak isteğe bağlı, hakemlik değil hafif onay süreci, yazar lisans seçiyor (tüm haklar saklı ya da CC-BY gibi), toplu indirme Amazon S3'ten.

## Veri kümelerinin evrimi: Tablo

Dersin büyük kısmı, modellerin eğittiği veri kümelerini kronolojik anlatıyor. Derste verilen sayılarla bir özet:

| Veri kümesi (yıl) | Ana fikir | Derste verilen boyut |
|---|---|---|
| BERT (2019) | Wikipedia + BooksCorpus, dizi olarak cümle değil doküman | BooksCorpus: 7K kitap, 985M kelime (ToS ihlali nedeniyle kaldırıldı) |
| WebText / GPT-2 (2019) | Reddit'te ≥3 karma alan gönderilerin linkleri (kalite vekili) | 8M sayfa, 40 GB |
| CCNet (2019) | Common Crawl'ı dedup, dil tespiti, Wikipedia'ya benzeyen metinleri KenLM ile seç | |
| C4 / T5 (2019) | Kural tabanlı filtreleme | 806 GB, 156B token |
| GPT-3 (2020) | CC (sınıflandırıcıyla), WebText2, Books1/2, Wikipedia | 570 GB, 400B token |
| The Pile (2021) | 22 yüksek kaliteli alan, gönüllü topluluk | 825 GB (~275B token) |
| MassiveText / Gopher (2021) | Kurallar, SafeSearch ile toksisite | 10,5 TB, Gopher 300B token ile eğitildi |
| LLaMA (2022) | CCNet + C4 + GitHub + Wikipedia + kitaplar + arXiv + StackExchange | 1,2T token |
| RefinedWeb (2023) | "Web verisi yeter", ML tabanlı filtre yok | 600B yayımlandı (5T'den) |
| FineWeb | 95 CC dump'ı | 15T token |
| Dolma (2024) | Reddit, PeS2o, C4, Gutenberg, Wikipedia; Bloom filtre ile dedup | 3T token |
| DCLM (2024) | Kalite sınıflandırıcısı ile filtre | Havuz 240T, baseline 3,8T |
| Nemotron-CC (2024) | Daha az agresif filtre, sentetik yeniden yazım | 6,3T (kaliteli alt küme 1,1T) |

### Üç ders çıkardım

**1. Filtre felsefesi iki kampa ayrılıyor.** C4, Gopher, RefinedWeb, FineWeb ve Dolma bilerek model tabanlı filtre kullanmıyor (kurallar ve sezgiler). GPT-3, LLaMA ve DCLM model tabanlı kullanıyor. Derste ikincisinin norm haline geldiği söyleniyor. RefinedWeb'in gerekçesi derste "önyargıları önlemek". Bir sonraki yazıda bu sınıflandırıcıların nasıl çalıştığına bakacağım.

**2. C4'ün kuralları ne kadar kaba, ama etkili.** Derste verilen kurallar: noktalama ile biten ve en az 5 kelimeli satırları tut, 3 cümleden az sayfaları at, "kötü kelime" içeren sayfaları at, `{` içeren sayfayı at (kod yok), "lorem ipsum" ve "terms of use" gibi ifadeleri at, dil için langdetect ile İngilizce olasılığı en az 0,99. Sonuç: Nisan 2019 Common Crawl'ın 1,4 trilyon token'ından 806 GB metin (156B token) kalıyor.

**3. Huni ne kadar dar.** Derste verilen sayılardan kendi hesapladığım "geçen oran":

| Süreç | Oran |
|---|---:|
| C4: 1,4T token'dan 156B | %11,1 |
| DCLM: 240T havuzdan 3,8T | %1,6 |
| Nemotron-CC: 6,3T içinden kaliteli alt küme 1,1T | %17,5 |
| The Stack: 51B dosyadan 5B benzersiz | %9,8 |

C4 için bayt/token: `806 GB / 156B token ≈ 5,2 bayt/token`. Dikkat: C4'ün 1,4T'si ham toplam, 156B'si filtrelenmiş, ve bu iki sayının aynı tokenizer ya da aynı sayma yöntemiyle verildiğini bilmiyorum. Bu yüzden yüzdeleri kaba büyüklük olarak alıyorum.

Önemli nokta: DCLM'in %1,6'sı ile Nemotron-CC'nin yaklaşımı zıt yönler. Derste Nemotron-CC'nin gerekçesi: FineWeb-Edu ve DCLM filtreleri verinin yaklaşık %90'ını atıyor, daha fazla token lazım ama kaliteyi koruyarak. Bu yüzden jusText seçmişler (daha çok token döndürdüğü için), sınıflandırıcıları birleştirmişler (Nemotron-340B-instruct ile eğitici değer puanlaması, ardından hızlı modele damıtma, artı DCLM sınıflandırıcısı), ve düşük kaliteli veriyi LM ile yeniden yazdırıp yüksek kaliteli veriden LM ile görev (soru-cevap vb.) üretmişler. Karşılaştırma için derste: Llama 3 15T, Qwen3 36T token ile eğitilmiş.

Yani ölçek ile kalite arasında bir gerilim var, ve bunu scaling law yazısındaki "tekrar eden veri değerini yitirir" fikriyle bağlıyorum (bu bağlantı benim, derste açıkça kurulmadı): Çok seçici filtre az token bırakırsa uzun eğitimde tekrar başlıyor.

## Kod verisi: The Stack

Derste The Stack (v1) şöyle anlatılıyor: GitHub Archive'dan depo adları (2015 ile 2022), 137M depo `git clone` edilmiş, **51B dosya, bunların yalnızca 5B'si benzersiz**. Sadece permissif lisanslılar tutulmuş (go-license-detector), yakın kopyalar MinHash ve Jaccard benzerliğiyle atılmış, sonuç 3,1 TB kod.

Benzersizlik oranı (kendi hesabım): 5 / 51 ≈ %9,8. Yani dosyaların yaklaşık on da dokuzu bir başkasının kopyası. Bu, dedup'ın kod için neden "isteğe bağlı bir temizlik" değil zorunlu bir adım olduğunu gösteriyor. Dedup konusu bir sonraki dersin ana başlığı.

Stack v2'de eklenenler: Issue, yorum ve PR'lar GitHub Archive'dan, depolar Software Heritage'dan, dokümantasyon (PyPI, npm, devdocs.io), ikili dosya, kötü amaçlı yazılım ve bot etkinliği temizliği, PII redaksiyonu, nadir dillerde (örn. Nim) kaynak kodu LLVM ara diliyle eşleme, GSM8K gibi mevcut veri kümeleri. PR'lar yapılandırılmış nesneden token dizisine "düzleştiriliyor."

## Kitaplar, StackExchange ve "izinli veri" sorusu

- **Project Gutenberg:** 1971'de başladı, 2025'te yaklaşık 75K kitap, telif temizliği yapılmış (çoğu kamu malı). PG-19 2019 öncesi kitaplar.
- **Books3:** Bibliotik gölge kütüphanesinden 196K kitap, telif ihlali ve davalar nedeniyle kaldırıldı. LLaMA, Books3'ü The Pile'dan almış.
- **StackExchange:** Soru-cevap formatı talimat ayarına ve gerçek kullanıma yakın, oy ve etiket gibi metadata ile filtrelenebiliyor, XML dump'lar anonim. LLaMA en büyük 28 siteyi alıp cevapları skora göre sıralamış.
- **CommonPile:** Derste sorulan kilit soru: Yalnızca izinli lisanslı veriyle iyi bir model eğitilebilir mi? 8 TB'lık izinli veri toplanmış. İnceliklerden üçü: **lisans aklama** (telifli işi izinli lisansla yeniden dağıtmak, tespit zor), koleksiyon lisansı (Dolma ODC-By) bireysel eserlere yayılmıyor, ve telifli veriyle eğitilmiş LM'lerden üretilen sentetik verinin durumu belirsiz. Derste sonuç: Makul performans mümkün, ama daha fazla token olmadan rekabet zor.

## Kendi küçük kontrol listem

Ders bana kendi veri toplama işimde şu soruları soracak şekilde bir çerçeve bıraktı:

| Soru | Neden |
|---|---|
| Veri nereden, hangi biçimde (WARC, WET, HTML, PDF)? | Dönüşüm kaybı sonraki her şeyi sınırlar |
| Lisansı ya da fair use gerekçesi ne? | Belirsizse en azından kaydet |
| Kullanım şartı ve robots.txt ne diyor? | Lisans yetmeyebilir |
| Kaç tane benzersiz belge/dosya var? | Ham sayı yanıltıcı (Stack: 51B vs 5B) |
| Filtre ne kadar atıyor ve çeşitlilik ne oluyor? | %90 atan filtre uzun eğitimde tekrara yol açabilir |
| Kaynak kötü içerik ya da zehirleme taşıyabilir mi? | Wikipedia örneği |

## Takeaway

Ders 13'ün özeti dersin kendi cümlesi: **Veri gökten düşmez, ona emek vermek gerekir.** Canlı bir hizmetten ham veriye, oradan işlenmiş veriye (dönüşüm, filtre, dedup) uzanan bir zincir var, ve her halkasında teknik, hukuki ve etik kısıtlar bulunuyor. Boru hattının büyük kısmı hâlâ sezgisel. Bu da hem rahatsız edici hem de umut verici, çünkü iyileştirme için çok alan var.

Benim için asıl değişiklik şu oldu: Bir veri kümesine "token sayısı" kadar "nereden geldi, neyle ve ne kadar elendi" diye de bakıyorum. Bir sonraki yazıda tam olarak o elemenin nasıl yapıldığını anlatıyorum: kalite sınıflandırıcıları, toksisite filtreleri, MinHash ve LSH ile dedup.
