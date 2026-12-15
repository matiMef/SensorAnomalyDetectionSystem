# Plan eksperymentów z wykrywaniem anomalii w sieci czujników IoT

## 1. Cel i założenia

Celem eksperymentów jest ustalenie, w jakim stopniu sposób reprezentacji pomiarów wpływa na reakcję detektora po zmianie warunków pracy czujników. W szczególności sprawdzono, czy przyrosty pozwalają odróżnić krótkotrwałe wstrząsy od utrzymującego się podwyższonego poziomu drgań tła.

* **Punkt odniesienia** — stały przedział wyznaczony oddzielnie dla każdego kanału.
* **Metody porównawcze** — próg przyrostu, próg adaptacyjny, Isolation Forest (IF), One-Class SVM (SVM) i regresja XGBoost.
* **Kanały** — temperatura (°C), wilgotność względna (%), natężenie oświetlenia (lx), wartość skuteczna i maksymalna przyspieszenia (m/s²).
* **Jednostka obserwacji** — wektor pięciu średnich z rozłącznego okna o długości 5 s. Dla MAX uśredniono maksima przesyłane przez węzeł.
* **Dane odniesienia** — pomiary z 25–27 października 2026 r., łącznie 39 h 5 min 16 s. Podział chronologiczny 70/15/15.
* **Dodatkowy eksperyment** — 5 grudnia 2026 r., 7 min 57 s. Zmieniano położenie akcelerometru, zasłaniano i oświetlano czujnik światła oraz wywołano wzrost temperatury i wilgotności. Pomiarów z tej próby nie użyto do uczenia ani kalibracji.

| Zbiór | Kompletne okna | Po filtracji | Wspólne okna | Przeznaczenie |
| :--- | ---: | ---: | ---: | :--- |
| Treningowy | 19 536 | 19 422 | 18 072 | Dopasowanie modeli, median i skal |
| Walidacyjny | 4 213 | 4 213 | 4 108 | Wyznaczenie progów |
| Testowy | 4 214 | 4 214 | 4 130 | Ocena w późniejszym okresie tej samej sesji |
| Eksperymentalny | 94 | 94 | 82 | Reakcja na wymuszone zmiany w osobnej sesji |

Filtr treningowy odrzucił 114 okien z przekroczeniem 99,5. percentyla RMS lub MAX. Wspólny zakres wymaga 12 poprzednich pełnych okien. Po każdej luce historia jest gromadzona od początku.

---

## 2. Zestawienie wariantów

Oznaczenia W1–W10 odpowiadają kolejności w pełnym menu programu. Identyfikatory w drugiej kolumnie są przyjmowane przez opcję `--report`.

| Wariant | Identyfikator | Metoda | Co podlega ocenie | Badane zjawisko |
| :--- | :--- | :--- | :--- | :--- |
| **W1** | `fixed` | Stały przedział | Odległość od mediany treningowej | Zmiana poziomu pomiarów pomiędzy sesjami |
| **W2** | `change` | Próg przyrostu | Bezwzględna różnica dwóch kolejnych średnich | Nagły wzrost lub spadek w ciągu 5 s |
| **W3** | `adaptive` | Próg adaptacyjny | Odległość od mediany poprzednich 60 s | Odchylenie od lokalnych warunków |
| **W4** | `V1` | IF V1 | Pięć średnich | Nietypowe zestawienia wartości |
| **W5** | `V2` | IF V2 | Pięć bezwzględnych przyrostów | Nietypowe zestawienia zmian |
| **W6** | `SVM_V1` | SVM V1 | Standaryzowane średnie | Wyjście poza obszar typowych wartości |
| **W7** | `SVM_V2` | SVM V2 | Standaryzowane bezwzględne przyrosty | Wyjście poza obszar typowych zmian |
| **W8** | `XGB_V1` | XGBoost V1 | Błąd prognozy kolejnej wartości | Możliwość przewidywania poziomu pomiaru |
| **W9** | `XGB_V2` | XGBoost V2 | Błąd prognozy po dodaniu przewidywanego przyrostu do poprzedniego pomiaru | Możliwość przewidywania kierunku i wielkości zmiany |
| **W10** | `IF_TORS` | IF V2 dla trzech torów | Zmiany osobno dla AHT20, BH1750 i ADXL345 | Nietypowe przyrosty w obrębie czujnika |

**Porównania parami.** W4–W5, W6–W7 i W8–W9 pozwalają zbadać wpływ reprezentacji w obrębie tej samej rodziny modeli. W2 stanowi punkt odniesienia dla W9, ponieważ przy prognozie zerowego przyrostu błąd bezwzględny jest równy wielkości zmiany. W9 zachowuje znak przyrostu podczas uczenia.

**W5 i W10** wykorzystują te same bezwzględne przyrosty z 5 s i te same okna treningowe. W5 ocenia pięć kanałów łącznie. W10 dopasowuje osobny model dla temperatury i wilgotności (AHT20), natężenia światła (BH1750) oraz RMS i MAX (ADXL345). Dla każdego toru odejmuje od wyniku nietypowości medianę walidacyjną i dzieli przez różnicę między jego 99. percentylem a medianą. Przy zerowej różnicy używa skali 1. Największy z trzech wyników jest oceną W10. Wspólny próg ustala się z rozkładu maksimum na walidacji. Alarm zgłasza każdy tor, który przekroczył ten próg. Porównanie korzysta z kompletnych okien wszystkich pięciu kanałów.

---

## 3. Procedura uruchomienia

Polecenia należy wykonywać w katalogu głównym repozytorium. Wymagane są pliki `train.csv`, `validation.csv` i `test.csv` w katalogu `data/partitioned/` oraz `data/raw/anomalies_2026-12-05_simulated.csv`. W pliku eksperymentalnym wykorzystano skorygowane znaczniki czasu. Przeniesienie końcowej minuty jest oddzielną operacją wykonywaną w pamięci.

### Warianty W1–W10 — wspólny przebieg

```cmd
python -m pip install pandas scikit-learn joblib xgboost
python compare_features.py
```

Program uczy modele, kalibruje progi i zapisuje wyniki w `results/study/`. Po wyświetleniu zestawienia domyślnie wybrana jest symulacja. Aby odtworzyć główną próbę, należy nacisnąć **E**, zatwierdzić Enterem, następnie wybrać numer metody.

| Klawisz | Zakres |
| :--- | :--- |
| `W` / `T` | Walidacja / test październikowy |
| `E` / `M` | Kolejność chronologiczna / symulacja z dodatkową historią |
| `Z` | Przełączenie między wspólnymi oknami i wszystkimi dostępnymi dla danej metody |
| `1`–`10` | Szczegóły wybranego wariantu |
| `P` / `0` | Porównanie / wyjście z menu |

### Warianty W1–W3 — wpływ odniesienia czasowego

W zbiorze **E** należy kolejno porównać pozycje **1, 2 i 3**. Dla W1 poziom odniesienia jest stały. W2 porównuje wynik z poprzednim oknem. W3 aktualizuje środek przedziału na podstawie poprzedniej minuty. Po skokowej zmianie i stabilizacji sygnału W2 może zakończyć alarm wcześniej niż W3.

### Warianty W4–W7 — wartości i przyrosty

Dla IF ustawiono `random_state=42`. W SVM zastosowano `StandardScaler` oraz `OneClassSVM(nu=0.01)` z jądrem radialnym. Poniższe polecenia wykorzystują zapis z pełnego przebiegu. Jawne wskazanie `--experiment` wybiera kolejność chronologiczną. Opcja `--report` wybiera szczegółowy wydruk jednej metody.

```cmd
set "D=results\study\detector.joblib"
set "ECSV=data\raw\anomalies_2026-12-05_simulated.csv"
python compare_features.py --load "%D%" --experiment "%ECSV%" --report V2
python compare_features.py --load "%D%" --experiment "%ECSV%" --report SVM_V2
```

### Warianty W8–W9 — prognoza wartości i przyrostu

Każdy z pięciu regresorów otrzymuje cały wektor poprzedniego okna. Zastosowano 100 drzew na kanał, głębokość 3, współczynnik uczenia 0,1 i `random_state=42`. Po ustawieniu zmiennych w poprzednim kroku w tym samym oknie CMD można uruchomić oba raporty.

```cmd
python compare_features.py --load "%D%" --experiment "%ECSV%" --report XGB_V1
python compare_features.py --load "%D%" --experiment "%ECSV%" --report XGB_V2
```

### Wariant W10 — raport alarmujących torów

```cmd
python compare_features.py --basic --experiment data/raw/anomalies_2026-12-05_simulated.csv --report IF_TORS --output-dir results/w10
```

Polecenie działa bez XGBoost. W terminalu nawiasy kwadratowe otaczają pomiary należące do torów zgłaszających alarm. Wynik ogólny to `IF_TORS_score`, a przykładowy wynik i decyzja toru to `IF_TORS_ADXL345_score` i `IF_TORS_ADXL345_alarm` w `experiment.csv`. Zapis wykonany przed dodaniem W10 wymaga ponownego treningu, aby uzyskać ten wariant.

### Pliki wynikowe

* `summary.csv` — zestawienie walidacji, testu i eksperymentu dla trzech progów.
* `validation.csv`, `test.csv`, `experiment.csv` — pomiary, flaga `common`, wyniki i decyzje przy 99. percentylu. W tabelach porównawczych uwzględniono wiersze z `common=True`.
* `*_channels.csv` — znormalizowane odchylenia dla trzech reguł progowych.
* `scales.csv`, `thresholds.csv` — parametry normalizacji i wartości progów.
* `replay_summary.csv`, `replay.csv`, `replay_channels.csv` — osobne wyniki symulacji tworzone przy uruchomieniu bez `--experiment`.
* `detector.joblib` — zapis modeli i parametrów. Do odczytu należy stosować własny zaufany plik oraz zgodne wersje bibliotek.

---

## 4. Zbierane metryki i kryteria oceny

1. **Liczba i udział okien alarmowych** — częstość przekroczenia progu w ocenianym zbiorze.
2. **Liczba serii** — liczba ciągów kolejnych okien alarmowych. Przerwa w danych lub okno bez alarmu kończy serię.
3. **Czas trwania serii** — liczba kolejnych okien pomnożona przez 5 s.
4. **Przekroczenia w poszczególnych kanałach** — kilka kanałów może przekroczyć próg w tym samym oknie.
5. **Powtarzalność obliczeń** — liczba rozbieżności pomiędzy analizą całego pliku a oceną kolejnych okien po wczytaniu detektora.

Dla reguł progowych skale wyznaczono jako 99,5. percentyl odpowiednich odchyleń w treningu. Dla XGBoost błędy odniesiono do skali przyrostów. Wynikiem jest największy z pięciu ilorazów. Wspólne modele IF i SVM wyznaczają własne wyniki wielowymiarowe. Dla każdej metody próg dobrano osobno na walidacji. W CSV alarm występuje po ścisłym przekroczeniu progu. W terminalu w W4 i W5 zachowano oryginalny znak wyniku IF i odwrócono nierówność.

**Ograniczenie oceny.** Nie zarejestrowano niezależnych etykiet początku i końca zakłóceń. Nie wyznaczano precyzji, czułości ani F1. Udział okien alarmowych opisuje zachowanie detektora i nie jest miarą trafności.

---

# Podsumowanie eksperymentów W1–W10 i kierunki dalszych badań

## 1. Zestawienie wyników

W komórkach podano **liczbę okien alarmowych / liczbę serii** przy 99. percentylu. Ostatnia kolumna dotyczy oddzielnej symulacji.

| Wariant | Walidacja (4108) | Test (4130) | Eksperyment (82) | Symulacja (81) |
| :--- | ---: | ---: | ---: | ---: |
| **W1** · Stały przedział | 19 / 10 | 3523 / 91 | 82 / 1 | 81 / 1 |
| **W2** · Próg przyrostu | 21 / 18 | 26 / 21 | 42 / 9 | 50 / 7 |
| **W3** · Próg adaptacyjny | 42 / 41 | 91 / 69 | 69 / 6 | 73 / 4 |
| **W4** · IF V1 | 42 / 42 | 36 / 36 | 82 / 1 | 81 / 1 |
| **W5** · IF V2 | 42 / 36 | 43 / 35 | 55 / 13 | 58 / 9 |
| **W6** · SVM V1 | 42 / 41 | 1666 / 694 | 82 / 1 | 81 / 1 |
| **W7** · SVM V2 | 42 / 40 | 45 / 42 | 34 / 8 | 41 / 5 |
| **W8** · XGBoost V1 | 17 / 7 | 3521 / 89 | 24 / 8 | 34 / 7 |
| **W9** · XGBoost V2 | 37 / 35 | 95 / 94 | 64 / 14 | 65 / 11 |
| **W10** · IF V2, trzy tory | 38 / 25 | 52 / 44 | 53 / 13 | 57 / 10 |

### Wpływ kalibracji progu

Liczby w komórkach oznaczają okna alarmowe dla kolejnych percentyli walidacyjnych. Zakres okien nie zmienia się pomiędzy kolumnami.

| Wariant | Test · 98 | Test · 99 | Test · 99,5 | Eksperyment · 98 | Eksperyment · 99 | Eksperyment · 99,5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **W1** · Stały przedział | 3704 | 3523 | 3523 | 82 | 82 | 82 |
| **W2** · Próg przyrostu | 26 | 26 | 26 | 42 | 42 | 42 |
| **W3** · Próg adaptacyjny | 147 | 91 | 44 | 72 | 69 | 66 |
| **W4** · IF V1 | 85 | 36 | 22 | 82 | 82 | 82 |
| **W5** · IF V2 | 88 | 43 | 23 | 67 | 55 | 45 |
| **W6** · SVM V1 | 2067 | 1666 | 1408 | 82 | 82 | 82 |
| **W7** · SVM V2 | 87 | 45 | 26 | 35 | 34 | 34 |
| **W8** · XGBoost V1 | 3703 | 3521 | 3521 | 31 | 24 | 24 |
| **W9** · XGBoost V2 | 150 | 95 | 44 | 66 | 64 | 51 |
| **W10** · IF V2, trzy tory | 113 | 52 | 15 | 64 | 53 | 42 |

### Wyniki w rozbiciu na kanały

W każdej komórce zachowano kolejność **W1 / W2 / W3**.

| Wielkość | Test (4130) | Eksperyment (82) |
| :--- | ---: | ---: |
| Temperatura | 3519 / 14 / 14 | 1 / 21 / 50 |
| Wilgotność | 0 / 1 / 26 | 15 / 24 / 42 |
| Oświetlenie | 0 / 0 / 0 | 2 / 6 / 5 |
| RMS | 0 / 7 / 24 | 82 / 24 / 34 |
| MAX | 6 / 9 / 36 | 82 / 4 / 16 |

### Reakcja w wybranych przedziałach

Podano liczbę okien z alarmem dowolnego pochodzenia. Przedziały wybrano po obejrzeniu danych, a ich końce są wyłączne. Czas lokalny w Polsce (UTC+1).

| Wariant | Wstrząsy (6) | Oświetlenie (5) | Temperatura i wilgotność (7) | Mniejsza zmienność (36) |
| :--- | ---: | ---: | ---: | ---: |
| **W1** · Stały przedział | 6 | 5 | 7 | 36 |
| **W2** · Próg przyrostu | 6 | 5 | 7 | 9 |
| **W3** · Próg adaptacyjny | — | 5 | 7 | 24 |
| **W4** · IF V1 | 6 | 5 | 7 | 36 |
| **W5** · IF V2 | 6 | 5 | 7 | 19 |
| **W6** · SVM V1 | 6 | 5 | 7 | 36 |
| **W7** · SVM V2 | 6 | 5 | 7 | 5 |
| **W8** · XGBoost V1 | 6 | 3 | 7 | 1 |
| **W9** · XGBoost V2 | 6 | 4 | 7 | 24 |
| **W10** · IF V2, trzy tory | 6 | 5 | 7 | 12 |

Wstrząsy w przedziale 20:16:25–20:16:55 poprzedzały początek wspólnych 82 okien. Znak „—” oznacza brak pełnej historii. Kolejne przedziały obejmują oświetlenie (20:17:20–20:17:45), temperaturę i wilgotność (20:17:45–20:18:20) oraz mniejszą zmienność (20:21–20:24).

---

## 2. Diagnoza wyników i ograniczenia wariantów

### W1 — stałe granice

* **Obserwacja.** W teście październikowym 3519 okien przekroczyło granicę temperatury. W grudniu oba kanały drgań przekraczały granice przez wszystkie 82 wspólne okna.
* **Interpretacja.** Zmiana położenia akcelerometru mogła wpłynąć na poziom tła. Nie wykonano osobnej próby pozwalającej oddzielić wpływ położenia od innych różnic pomiędzy sesjami.
* **Weryfikacja.** Powtórzyć nagranie przy tym samym mocowaniu, a następnie zmienić wyłącznie położenie czujnika.

### W2 i W3 — przyrost i odchylenie od lokalnej mediany

Przy wzroście temperatury z 25,10 do 26,81°C w ciągu 5 s przekroczono próg przyrostu 0,03°C. Stała górna granica wynosiła około 28,06°C. Dopiero pomiar 28,14°C przekroczył tę granicę. W3 wskazał 50 okien dla temperatury, a W2 wskazał 21. Długotrwałe odchylenie od wcześniejszej mediany może obejmować także powrót do temperatury początkowej.

### W4 i W5 — Isolation Forest

Po zastosowaniu przyrostów w grudniu uzyskano 55 okien w 13 seriach zamiast jednej ciągłej serii 82 okien. W teście październikowym liczba wskazań wzrosła z 36 do 43. Warto sprawdzić, czy dodatkowe krótkie serie odpowiadają rzeczywistym zmianom.

### W6 i W7 — One-Class SVM

Po zmianie reprezentacji liczba okien alarmowych w teście spadła z 1666 do 45. W7 wskazał 5 z 36 okien w spokojniejszym odcinku i wszystkie 7 okien w okresie zmian temperatury oraz wilgotności. Wynik uzasadnia włączenie W7 do kolejnej próby z etykietami.

W raportach W4–W7 nawiasy kwadratowe wskazują przekroczenia pomocniczej reguły W1 lub W2. Model ocenia pięć cech łącznie, dlatego możliwy jest alarm bez wyróżnionej wartości.

### W8 i W9 — XGBoost

W8 wskazał tylko 24 okna w grudniu, ale aż 3521 w teście październikowym. W9 wskazał odpowiednio 64 i 95 okien. W dalszej analizie należy zestawić błędy prognozy z błędem prostego założenia, że następny pomiar pozostanie równy poprzedniemu.

### W10 — osobne modele dla trzech czujników

W10 wskazał 52 okna w październikowym teście wobec 43 dla W5. W grudniowym odcinku mniejszej zmienności wskazał 12 z 36 okien wobec 19 dla W5. ADXL345 zgłosił wszystkie 6 okien wstrząsów, BH1750 wszystkie 5 okien zmian oświetlenia, a AHT20 wszystkie 7 okien zmian temperatury i wilgotności. W części tych okien alarm zgłaszały także inne tory. W następnej próbie warto wymuszać po jednej zmianie i na podstawie niezależnych oznaczeń porównać, czy alarm zgłosił właściwy tor i po jakim czasie.

---

## 3. Wpływ przygotowania danych na interpretację wyników

### Dobór kanałów

W porównaniu na 4124 wspólnych oknach testowych po wyłączeniu ciśnienia liczba okien alarmowych W2 spadła z 90 do 26, a dla W8 wzrosła z 2645 do 3516. Ciśnienie wyłączono ze względu na trudność powtarzalnego wymuszenia i zweryfikowania zakłócenia. Po przejściu na pięć kanałów pełny zakres porównania wzrósł do 4130 okien.

### Początek rejestracji

W oknie 20:16:55 średnie oświetlenie wynosiło 0,16 lx. Wspólny zakres rozpoczął się o 20:17:20, dlatego w tej części widoczny jest późniejszy rozbłysk do 370,02 lx, a wcześniejsze zaciemnienie można obejrzeć w pełnym przebiegu. W symulacji 12 końcowych okien przeniesiono na początek jako historię. Po pominięciu sztucznego połączenia pozostało 81 wspólnych okien. Wykorzystanie przyszłych odczytów ogranicza tę symulację do analizy rozruchu.

### Weryfikacja zapisu modeli

Po ponownym wczytaniu detektorów oceniono kolejno 82 okna dla dziesięciu metod. Wszystkie 820 decyzji metod i 246 decyzji poszczególnych torów W10 było zgodnych z analizą pliku.

---

## 4. Plan dalszych eksperymentów

### Etap 1 — rejestracja oznaczonych zdarzeń

1. Rozpocząć każdą sesję co najmniej minutę przed pierwszym wymuszeniem. Po luce ponownie zgromadzić 12 pełnych okien.
2. Zarejestrować oddzielnie wstrząs, przemieszczenie akcelerometru, zaciemnienie, rozbłysk i zmianę temperatury. Pomiędzy próbami pozostawić czas na stabilizację.
3. Zapisać w niezależnym dzienniku godzinę rozpoczęcia i zakończenia, rodzaj wymuszenia i identyfikator próby. Oznaczyć również okresy kontrolne bez wymuszeń.

### Etap 2 — próba orientacji i mocowania ADXL345

Celem próby jest sprawdzenie, czy obrót modułu zmienia poziom RMS i MAX w spoczynku oraz czy detektor nadal odróżnia kontrolowane stuknięcia od tła. Jedną serię wykonać w kolejności A1–B–C–A2. Powtórzyć całą serię w osobnej sesji, aby sprawdzić powtarzalność uzyskanych różnic.

| Próba | Orientacja modułu | Rola w porównaniu |
| :--- | :--- | :--- |
| A1 | Płasko, płytką do góry. | Pomiar odniesienia. |
| B | Obrót o 90° względem A1 wokół tej samej, oznaczonej osi uchwytu. | Sprawdzenie pracy modułu na boku. |
| C | Obrót o 180° względem A1 wokół tej samej osi. | Sprawdzenie pracy modułu płytką do dołu. |
| A2 | Powrót do orientacji A1. | Sprawdzenie powtarzalności po ponownym zamocowaniu. |

#### Przygotowanie stanowiska

1. Zaznaczyć położenie modułu, oś obrotu oraz punkt stuknięcia na stanowisku. Użyć tego samego sztywnego uchwytu, podłoża, sposobu dokręcenia i mocowania przewodu. Zapisać ustawienia akcelerometru i wersję oprogramowania ESP32. Jeżeli obrót wymaga innego uchwytu, zaznaczyć to w dzienniku i interpretować wynik jako łączny wpływ orientacji i mocowania.
2. Zachować ustawienia i położenie pozostałych czujników oraz możliwie stałe warunki oświetlenia i otoczenia. Rejestrator powinien zapisywać komplet pięciu kanałów, ponieważ główny detektor ocenia je wspólnie. Jeżeli oprogramowanie ESP32 umożliwia odczyt osi X, Y i Z, zapisać je dodatkowo do diagnostyki obok standardowych RMS i MAX.
3. Rozpoczynać osobne nagranie CSV po ustawieniu modułu albo oznaczać granice prób w rejestracji ciągłej. Do analizy pojedynczego ustawienia wydzielić jego cały fragment wraz z historią i zapasem po ostatnim stuknięciu. Okres przekładania modułu oznaczyć osobno. Jeżeli wystąpi luka, przez którą zabraknie pełnej historii przed odcinkiem kontrolnym lub stuknięciem, powtórzyć próbę i odnotować przyczynę.

#### Przebieg pojedynczej próby

| Czas od rozpoczęcia nagrania | Czynność |
| :--- | :--- |
| 0–75 s | Zbierać historię przy nieruchomym module. |
| 75–195 s | Rejestrować odcinek kontrolny bez wymuszeń. |
| Około 200, 220 i 240 s | Wykonać trzy lekkie stuknięcia w oznaczonym punkcie stanowiska. Użyć tego samego narzędzia i sposobu wymuszenia. |
| Do co najmniej 260 s | Kontynuować rejestrację, aby zaobserwować wygaszenie alarmu. |

W dzienniku zapisać identyfikator sesji i ustawienia, nazwę pliku z pomiarami, początek oraz koniec odcinka kontrolnego, rzeczywiste czasy stuknięć i uwagi o montażu, przerwach lub zakłóceniach w otoczeniu. Znaczniki zapisywać w UTC z tego samego zegara co rejestrator albo z urządzenia wcześniej z nim zsynchronizowanego. Zaplanowane sekundy służą do prowadzenia próby. Do oceny użyć rzeczywiście zapisanej godziny każdego zdarzenia.

Przykładowy format niezależnego dziennika to `sesja,proba,plik,typ,czas_od_utc,czas_do_utc,uwagi`. Dla odcinka kontrolnego wypełnić oba czasy, a dla pojedynczego stuknięcia wystarczy `czas_od_utc`. Zachować dziennik razem z oryginalnym CSV.

#### Ocena z zapisanym detektorem

Każde nagranie ocenić na tym samym zestawie modeli i progów z wcześniejszej kalibracji. Poniższe polecenie ocenia nagranie A1.

```bash
python compare_features.py --load results/study/detector.joblib --experiment adxl-A1.csv --output-dir results/adxl-A1
```

Dla pozostałych prób zmienić nazwę nagrania i katalog wyników. Odczytać `experiment.csv` z każdego katalogu. Zestawić co najmniej regułę przyrostu (`change_alarm`), IF V2 (`V2_alarm`) i SVM V2 (`SVM_V2_alarm`). Próg stały (`fixed_alarm`) można wykorzystać jako punkt odniesienia dla zmian poziomu tła.

| Wielkość | Zasada porównania |
| :--- | :--- |
| Poziom drgań tła | Wyznaczyć mediany RMS i MAX w pełnych oknach 5 s zawartych w odcinku kontrolnym. |
| Alarmy w spoczynku | Podać liczbę i udział okien alarmowych oraz liczbę serii. Porównywać metody na tych samych dostępnych oknach (`common=True`) i podać ich liczbę. |
| Wykryte stuknięcia | Zaliczyć jedno trafienie, jeśli nowa seria alarmowa rozpocznie się w oknie zawierającym rzeczywisty czas stuknięcia albo w następnym oknie. Alarm trwający przed stuknięciem odnotować osobno. Podać stosunek trafień do zarejestrowanych stuknięć. |
| Czas reakcji | Dla wykrytego stuknięcia odjąć jego czas od końca pierwszego okna nowej serii. Jest to oszacowanie na podstawie danych z okien 5 s. |

Porównać A1 z A2 przed interpretacją B i C. Jeżeli po powrocie do A poziom tła lub częstość alarmów wyraźnie się zmieni, sprawdzić powtarzalność mocowania i warunki otoczenia, a następnie powtórzyć serię. Wpływ mocowania ocenić osobno przy stałej orientacji, zmieniając wyłącznie badany element mocowania.

Jeżeli docelowy montaż jest stały, zebrać kilka niezależnych sesji normalnej pracy w tym ustawieniu. Jeżeli różne orientacje należą do normalnej eksploatacji, uwzględnić je w osobnych sesjach treningowych i walidacyjnych. Próg ustalić po treningu na walidacji. W końcowym porównaniu dotychczasowego i ponownie dopasowanego detektora wykorzystać tę samą odłożoną wcześniej sesję testową. Wynik ocenić łącznie po liczbie wykrytych zdarzeń i alarmach w odcinkach spokojnych.

### Etap 3 — ocena detekcji i pracy ciągłej

Przed testem ustalić zasadę dopasowania serii alarmowych do zdarzeń. Proponowane kryterium to co najmniej jedno wspólne okno i dopasowanie jeden do jednego. Osobno raportować alarmy bez dopasowania, pominięte zdarzenia i podział pojedynczego zdarzenia na wiele serii. Obliczyć precyzję, czułość, F1, liczbę fałszywych alarmów na godzinę obserwacji kontrolnej oraz opóźnienie pierwszego alarmu. Następnie sprawdzić przetwarzanie kolejnych okien z MQTT i sposób prezentacji zdarzeń w panelu HMI.

