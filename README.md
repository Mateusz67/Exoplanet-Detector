# Detekcja egzoplanet w krzywych blasku teleskopu Kepler: 1D-CNN vs Box Least Squares (BLS)

Projekt porównuje podejście uczenia głębokiego (**jednowymiarowa sieć konwolucyjna 1D-CNN**) z klasyczną metodą astronomiczną (**Box Least Squares – BLS** z biblioteki `astropy`) w zadaniu wykrywania tranzytów egzoplanet na silnie niezbalansowanym zbiorze danych z teleskopu Kepler.

Szczególny nacisk położono na uniknięcie **paradoksu accuracy** (klasyfikator przewidujący zawsze „brak planety” osiąga **99,26%** dokładności przy 0% wykrytych planet), eliminację wycieku danych oraz rzetelną ocenę w **5-foldowej stratyfikowanej walidacji krzyżowej** na pełnym zbiorze danych.

---

## 1. Zbiór danych i metodologia

### Zbiór danych
Wykorzystano zbiór **Exoplanet Hunting in Deep Space** (*Kepler Labelled Time Series Data*, Kaggle). Aby uniknąć niestabilnej oceny na oryginalnym pliku testowym (570 gwiazd i zaledwie 5 planet, gdzie pojedyncza obserwacja zmienia *Recall* o 20 p.p.), oba pliki (`exoTrain.csv` oraz `exoTest.csv`) połączono w jeden pełny zbiór:

* **Łączna liczba gwiazd:** `5 657`
* **Gwiazdy z potwierdzoną egzoplanetą (klasa `1`):** `42` (`0,74%` zbioru)
* **Gwiazdy bez planety (klasa `0`):** `5 615` (`99,26%` zbioru)
* **Długość pojedynczej krzywej blasku:** `3 197` punktów pomiarowych (krok próbkowania Keplera *Long Cadence*: ~29,4 min ≈ `0,02043` dnia, łączny czas obserwacji ~65,3 dnia).

### Protokół walidacji (bez wycieku danych)
Zastosowano **5-foldową stratyfikowaną walidację krzyżową (`StratifiedKFold`, `n_splits=5`, `seed=42`)**, dzięki czemu każda z 42 planet trafia dokładnie raz do zbioru testowego (8–9 planet na fold):

1. **Podział wewnątrz foldu:** część treningowo-walidacyjna (80% danych) jest dodatkowo stratyfikowanie dzielona w proporcji `80/20` na zbiór **treningowy** oraz **walidacyjny** (`VALIDATION_SPLIT = 0.20`, ~6–7 planet na walidacji).
2. **Augmentacja (oversampling) wyłącznie na danych treningowych foldu:** każda planeta w zbiorze treningowym jest 15-krotnie powielana (`AUGMENTATION_FACTOR = 15`) z zachowaniem fizyki okresowego tranzytu: odwrócenie osi czasu, losowe cykliczne przesunięcie fazowe (`np.roll`) oraz słaby szum gaussowski (`0.02 * std`). Zbiory walidacyjny i testowy pozostają całkowicie niezmienione.
3. **Przetwarzanie wstępne (niezależne dla każdej gwiazdy):** dla sieci CNN usuwany jest długookresowy trend filtrem ruchomym (`uniform_filter1d`, okno 151 próbek), a następnie każda krzywa jest standaryzowana indywidualnie względem mediany i odchylenia standardowego.
4. **Wybór progu decyzyjnego wyłącznie na walidacji:** dla **obu metod (CNN i BLS)** próg decyzyjny maksymalizujący `F1-Score` jest dobierany wyłącznie na nieaugmentowanym zbiorze walidacyjnym danego foldu, a następnie stosowany na nieznanym zbiorze testowym.

### Porównywane metody
* **Sieć 1D-CNN (`src/model_builder.py`):**
  * 3 bloki konwolucyjne `Conv1D` (32 → 64 → 128 filtrów o szerokościach `kernel_size = 11, 7, 5`), każdy z `BatchNormalization`, `MaxPooling1D(4)` oraz `Dropout(0.2 / 0.25 / 0.3)`.
  * Równoległa agregacja `GlobalAveragePooling1D` + `GlobalMaxPooling1D` (uchwycenie zarówno tła, jak i lokalnych dołków tranzytowych), warstwa `Dense(64)` + `Dropout(0.4)` oraz wyjście `sigmoid`.
  * Trening z optymalizatorem `Adam` (`lr=1e-3`), wagami klas (`class_weight="balanced"` liczonymi wyłącznie na treningu foldu) oraz `EarlyStopping` i `ReduceLROnPlateau` monitorującymi `val_pr_auc`.
* **Klasyczny Box Least Squares – BLS (`astropy.timeseries.BoxLeastSquares`):**
  * Dla każdej krzywej usuwany jest trend wielomianem 2. stopnia, po czym wyznaczany jest periodogram BLS (`minimum_period=0.5 d`, `maximum_period=20.0 d`, czasy trwania tranzytu `0.04–0.25 d`, `frequency_factor=5.0`).
  * Jako ciągły wynik pewności detekcji (odpowiednik prawdopodobieństwa z sieci CNN, umożliwiający obliczenie pełnej krzywej PR-AUC) wyznaczany jest współczynnik **SDE** (*Signal Detection Efficiency*):

    $$\text{SDE} = \frac{\max(P) - \operatorname{median}(P)}{\operatorname{std}(P)}$$

---

## 2. Wyniki (5-fold Stratified CV)

### Zestawienie główne: średnia ± odchylenie standardowe z 5 foldów

| Metryka | Sieć 1D-CNN (średnia ± std) | Box Least Squares – BLS (średnia ± std) |
| :--- | :---: | :---: |
| **PR-AUC** *(kluczowa metryka)* | **0,4851 ± 0,3182** | 0,2573 ± 0,1002 |
| **ROC-AUC** | **0,9683 ± 0,0358** | 0,8022 ± 0,0669 |
| **Recall (Czułość)** | **0,3778 ± 0,3051** | 0,1944 ± 0,1094 |
| **Precision (Precyzja)** | **0,5356 ± 0,3539** | 0,3602 ± 0,3799 |
| **F1-Score** | **0,4354 ± 0,3178** | 0,2253 ± 0,1374 |
| Próg decyzyjny (z walidacji) | 0,9505 ± 0,0706 | 20,5585 ± 3,1597 |

### Wyniki dla poszczególnych foldów (1D-CNN vs BLS)

| Fold | CNN PR-AUC | CNN Recall | CNN Precision | CNN F1 | BLS PR-AUC | BLS Recall | BLS Precision | BLS F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 0,2266 | 0,1111 | 0,2000 | 0,1429 | 0,1391 | 0,0000 | 0,0000 | 0,0000 |
| **Fold 2** | 0,7549 | 0,7778 | 0,7778 | 0,7778 | 0,4111 | 0,2222 | 1,0000 | 0,3636 |
| **Fold 3** | 0,4481 | 0,2500 | 0,5000 | 0,3333 | 0,2392 | 0,2500 | 0,1818 | 0,2105 |
| **Fold 4** | 0,8610 | 0,6250 | 1,0000 | 0,7692 | 0,2160 | 0,2500 | 0,3333 | 0,2857 |
| **Fold 5** | 0,1347 | 0,1250 | 0,2000 | 0,1538 | 0,2811 | 0,2500 | 0,2857 | 0,2667 |

### Podsumowanie zbiorcze Out-Of-Fold (wszystkie 5 657 gwiazd / 42 planety)

| Metoda | TP (wykryte planety) | FN (przegapione) | FP (fałszywe alarmy) | TN | OOF Recall | OOF Precision | OOF F1 | OOF PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1D-CNN** | **16 / 42** | 26 | **12** | 5 603 | **0,3810** | **0,5714** | **0,4571** | **0,3210** |
| **BLS (SDE)** | 8 / 42 | 34 | 18 | 5 597 | 0,1905 | 0,3077 | 0,2353 | 0,2473 |

*(Pełne dane liczbowe zapisano w pliku [`assets/cv_results_summary.json`](assets/cv_results_summary.json).)*

---

## 3. Wykresy

### Krzywa Precision–Recall: 1D-CNN vs BLS (wynik ciągły)
![Krzywa Precision-Recall: 1D-CNN vs BLS](assets/pr_curve_cnn_vs_bls.png)

* **Obserwacja:** przy bardzo niskim *Recall* (`< 0,20`) klasyczny algorytm **BLS** osiąga niemal 100% precyzji — najsilniejsze, idealnie okresowe tranzyty generują bardzo wysokie piki SDE bez fałszywych alarmów. Powyżej `Recall ≈ 0,20` precyzja BLS gwałtownie spada (poniżej 10% przy `Recall = 0,35`), podczas gdy **1D-CNN** utrzymuje stabilną precyzję rzędu `40–45%` aż do `Recall = 0,60`, osiągając prawie dwukrotnie wyższy średni `CV PR-AUC` (`0,485` vs `0,257`).

### Zbiorcze macierze pomyłek (Out-Of-Fold, 5 657 gwiazd)
![Macierze pomyłek CNN vs BLS](assets/confusion_matrix.png)

* Sieć **1D-CNN** poprawnie wykryła **dwukrotnie więcej egzoplanet** niż BLS (`16/42` vs `8/42`), generując przy tym mniej fałszywych alarmów (`12` vs `18` na 5 615 gwiazd bez planety).

### Analiza przypadków: gdzie CNN wygrywa z BLS, a gdzie przegrywa
![Studia przypadków CNN vs BLS](assets/cnn_vs_bls_cases.png)

1. **Próbka `#26` (prawdziwa planeta — przewaga względna CNN nad BLS):** nieregularne, mocno pofalowane tło gwiazdowe i zaszumiony profil sygnału sprawiają, że w periodogramie BLS brak wyraźnego dominującego piku (`BLS SDE = 4,86`), podczas gdy sieć CNN ocenia ją relatywnie wyżej w rankingu (mimo niskiej bezwzględnej pewności `P_CNN = 0,046` wynikającej z trudnego, zaszumionego tła).
2. **Próbka `#7` (prawdziwa planeta — zdecydowana wygrana BLS):** bardzo wyraźny, ściśle okresowy ciąg wąskich tranzytów co `P = 4,16` dnia. Składanie fazowe BLS daje ogromny pik w periodogramie (`BLS SDE = 20,40`, widoczne są także harmoniczne przy `8,32 d` i `12,48 d`), natomiast sieć 1D-CNN zaniża prawdopodobieństwo (`P_CNN = 0,161`).
3. **Próbka `#4007` (brak planety — odporność BLS na pojedynczy artefakt):** pojedynczy, silny skok instrumentalny w okolicach 18. dnia myli sieć konwolucyjną, prowadząc do fałszywego alarmu (`P_CNN = 0,919`). Algorytm BLS całkowicie odrzuca tę anomalię (`BLS SDE = 3,48`), ponieważ zakłócenie nie ma charakteru okresowego.

### Przebieg treningu sieci 1D-CNN (5 foldów + średnia)
![Historia treningu 1D-CNN](assets/history.png)

* Funkcja straty zbiega stabilnie na zbiorze treningowym i walidacyjnym, a walidacyjne `PR-AUC` rośnie systematycznie wraz z kolejnymi epokami. Widoczne skoki na wykresie `Val Recall` wynikają z małej liczby planet w pojedynczym zbiorze walidacyjnym (~6–7 obiektów na fold).

---

## 4. Wnioski

1. **Paradoks accuracy i konieczność walidacji krzyżowej:**
   Przy udziale planet wynoszącym `0,74%` zwykłe *accuracy* jest bezwartościowe (zawsze wynosi >99%). Przejście z oryginalnego podziału (5 planet w teście) na **5-foldową stratyfikowaną walidację krzyżową (42 planety)** ujawniło wysoką wariancję wyników między foldami (np. dla CNN `PR-AUC` wahało się od `0,135` w Fold 5 do `0,861` w Fold 4, dając `0,485 ± 0,318`). Pojedynczy mały zbiór testowy daje więc silnie niestabilną i zbyt optymistyczną ocenę modelu.
2. **Przewaga 1D-CNN w średniej czułości i PR-AUC:**
   Sieć 1D-CNN przewyższa klasyczny BLS w każdej uśrednionej metryce: niemal dwukrotnie wyższy `PR-AUC` (`0,485 ± 0,318` vs `0,257 ± 0,100`), wyższy `ROC-AUC` (`0,968 ± 0,036` vs `0,802 ± 0,067`) oraz dwukrotnie więcej wykrytych planet (`16/42` vs `8/42`) przy mniejszej liczbie fałszywych alarmów (`12` vs `18`).
3. **Komplementarność obu metod:**
   Analiza krzywej PR oraz konkretnych krzywych blasku pokazuje, że metody uzupełniają się:
   * **BLS** jest bezkonkurencyjny dla idealnie okresowych, wąskich tranzytów (np. próbka `#7`) i z natury odporny na pojedyncze artefakty instrumentalne (próbka `#4007`), ale traci skuteczność przy silnie zmiennym tle gwiazdowym.
   * **1D-CNN** znacznie lepiej generalizuje na bardziej zaszumione i nieregularne krzywe blasku, ale bywa podatna na pojedyncze ostre skoki jasności oraz na zmienność kalibracji prawdopodobieństw między foldami (stąd niższe zbiorcze `OOF PR-AUC = 0,321` względem średniego `CV PR-AUC = 0,485` i wysoka czułość progu wybieranego na zaledwie ~6–7 planetach walidacyjnych).
4. **Kierunek dalszego rozwoju:**
   Naturalnym kolejnym krokiem byłoby połączenie obu podejść w **model hybrydowy** (np. wykorzystanie periodogramu/fazy z BLS jako dodatkowej cechy dla sieci neuronowej lub weryfikacja kandydatów sieci CNN pod kątem okresowości przez BLS) oraz kalibracja prawdopodobieństw sieci (np. *Platt scaling*) w celu stabilniejszego doboru progu decyzyjnego.

---

## 5. Struktura projektu i dane

```text
├── assets/
│   ├── pr_curve_cnn_vs_bls.png    # Krzywe Precision-Recall (5 foldów + OOF)
│   ├── confusion_matrix.png       # Zbiorcze macierze pomyłek OOF (5657 gwiazd)
│   ├── cnn_vs_bls_cases.png       # Analiza 3 przypadków (CNN vs BLS)
│   ├── history.png                # Przebieg uczenia CNN (5 foldów + średnia)
│   └── cv_results_summary.json    # Zapisane wyniki liczbowe (mean ± std, per-fold, OOF)
├── data/                          # (poza repo) exoTrain.csv, exoTest.csv, cache BLS
├── models/                        # (poza repo) zapisane modele .keras
├── src/
│   ├── config.py                  # Ścieżki, parametry 5-fold CV, CNN i BLS
│   ├── data_processor.py          # Łączenie zbiorów, podział foldów, augmentacja, detrending
│   ├── model_builder.py           # Architektura 1D-CNN oraz równoległy klasyfikator BLS
│   ├── trainer.py                 # Potok 5-fold Stratified CV, dobór progów na walidacji, raport JSON
│   └── visualizer.py              # Generowanie wykresów do assets/
└── requirements.txt
```

Ze względu na rozmiar pliki `exoTrain.csv` i `exoTest.csv` ze zbioru [Exoplanet Hunting in Deep Space (Kaggle)](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data) nie są przechowywane w repozytorium — do odtworzenia eksperymentu należy umieścić je w katalogu `data/` i uruchomić `python src/trainer.py`.
