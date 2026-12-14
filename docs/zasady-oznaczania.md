# Zasady oznaczania wad (CVAT)

Cel: spójne ramki na wszystkich zdjęciach - od nich zależy, czego model się nauczy i jak liczymy recall.

## Ustawienia projektu w CVAT

* Jedna etykieta: **`wada`** (typ: rectangle / prostokąt). Nie dodawaj innych etykiet.
* Narzędzie: **prostokąt** (nie poligon, nie elipsa).
* Eksport: **„YOLO 1.1”** albo **„Ultralytics YOLO Detection 1.0”** - oba obsługuje `scripts/split_by_part.py`.
* Nazwy plików **przed wgraniem** do CVAT: `<IDczęści>_<cokolwiek>.jpg`, np. `P017_ujecie03.jpg`.
  ID części nie może zawierać podkreślnika (`_`) przy domyślnym wzorcu `^(?P<part>[^_]+)_`.
  Ten sam fizyczny element = to samo ID na wszystkich jego zdjęciach (inaczej podział train/test będzie
  miał przeciek i wynik będzie zawyżony).

## Co JEST wadą (zaznaczamy)

* rysy (także bardzo cienkie, widoczne tylko pod pewnym kątem światła),
* zacieki, krople, „firanki” lakieru,
* wgniecenia i wybrzuszenia (także bez uszkodzenia lakieru),
* kratery, pęcherze, „skórka pomarańczy” wyraźnie odbiegająca od reszty powierzchni,
* wtrącenia zatopione **w** lakierze (pyłek pod lakierem), odpryski, przetarcia do podkładu,
* każda inna wada powłoki, którą kontroler jakości by odrzucił.

## Co NIE jest wadą (NIE zaznaczamy - te zdjęcia są cenne jako negatywy)

* woda, krople wody, zacieki po wodzie,
* kurz, brud, włosy, opiłki **leżące na** powierzchni (dają się zdmuchnąć / zetrzeć),
* odciski palców, smugi, ślady po ściereczce,
* odbicia światła, lamp, otoczenia, refleksy,
* krawędzie części, otwory, przetłoczenia konstrukcyjne, naklejki, oznaczenia.

W razie wątpliwości „wada czy zabrudzenie?” - zapisz ID zdjęcia w arkuszu wątpliwości i zapytaj doktoranta;
nie zgaduj. Lepiej sprawdzić część fizycznie (przetrzeć) i wrócić do zdjęcia.

## Jak rysować ramki

1. **Każda widoczna wada dostaje ramkę** - także mała, częściowo widoczna przy krawędzi zdjęcia, nieostra.
2. **Jedna długa, ciągła rysa = JEDNA długa ramka** od początku do końca rysy (nawet jeśli ramka wychodzi
   ukośnie przez pół zdjęcia). Nie dziel jej na kawałki.
3. Rysa **przerwana** (wyraźna przerwa, dwa osobne ślady) = dwie ramki.
4. Ramka ciasno obejmuje wadę: 2-5 px zapasu, bez dużych marginesów tła.
5. Skupisko wielu drobnych kraterów / pęcherzy tuż obok siebie (nie da się ich rozdzielić) = jedna ramka na
   całe skupisko; wyraźnie oddzielone = osobne ramki.
6. Wgniecenie: ramka obejmuje cały widoczny obszar deformacji (zwykle widoczny po zniekształceniu odbić).
7. Wady nakładające się (rysa przez zaciek) - osobne ramki, mogą na siebie zachodzić.
8. Zdjęcie bez wad: **nie dodawaj żadnej ramki**, ale **zostaw zdjęcie** w zadaniu (negatyw).

## Kontrola jakości oznaczeń

* Co 50 zdjęć druga osoba przegląda losowe 10 (zgodność z zasadami, brakujące wady).
* Przed eksportem: filtr „zdjęcia bez ramek” w CVAT - upewnij się, że są to świadome negatywy, a nie
  pominięte zdjęcia.
* Po eksporcie: `python scripts/split_by_part.py ...` - raport `split_report.json` pokazuje liczbę ramek
  i części w każdym podziale.
