# LabAI — zasady projektu (stan: 2026-11-16)

## Czym jest
Lokalny asystent badań biomedycznych. WSL2 Ubuntu, i5-12400F, 16 GB RAM, RTX 3060 12 GB.
- Ollama po stronie Windows (zadanie harmonogramu "Ollama LabAI"), modele na D:\ollama.
  Czat, ekstrakcja grafu i weryfikacja: qwen35-rag (9B, kontekst 64k). Embeddingi: qwen3-embedding:0.6b.
- Qdrant :6333 (kolekcje labai_docs, labai_memory). Usługa FastAPI :9000 (app/labai_service.py).
- Okno: C:\Users\<użytkownik>\labai\labai_win.py (z WSL: /mnt/c/Users/<użytkownik>/labai/labai_win.py), plik CRLF.
  Komendy: /kag, /research, /queue, /code, /remember, /memory.
- Vault Obsidiana: ~/labai/vault -> /mnt/c/Users/<użytkownik>/LabAI/vault (research/, graf/, zrodla/).

## Moduły (app/)
- research.py + sci_search.py: 5 źródeł (Europe PMC, Semantic Scholar z kluczem, Crossref, arXiv, PubMed),
  reviewer.py, verify.py, contradictions.py. Prace zapisywane w data/research/.
- graph.py: ekstrakcja encji i relacji do vault/graf; stan w vault/graf/.przetworzone.json;
  znaki relacji (+)/(−) po korekcie kag.fix_sign. communities.py: osie mechanizmów.
- kag.py: planer → łączenie encji → rozumowanie na grafie → wyszukiwanie sterowane grafem
  + dowody dla ogniw grafu → odpowiedź → weryfikacja zdań z cytatami (bez warstwy meta)
  → strażnik luk → strażnik cytatów genów → zapis przypadku i pomiarów.
- queue_runner.py: kolejka; aktualizacja grafu po każdym temacie; ponowne próby, gdy Ollama nie odpowiada.

## Polecenia
- labai-check [--cases]   składnia, testy deterministyczne, regresja na przypadkach
- labai-commit "opis"     zapis w historii git, tylko gdy kontrola przechodzi
- labai-restart           restart usługi, tylko gdy kontrola przechodzi (w terminalu usługi)
- labai-history           ostatnie zmiany; cofnięcie pliku: git -C ~/labai checkout -- app/plik.py
- kagsave nazwa           zapis ostatniej odpowiedzi /kag jako przypadku testowego
- labai-expect [nazwa]    oznaczenie zdań złych i dobrych → data/cases/expect.json
- labai-metrics [--last N]  trendy jakości KAG z data/kag_metrics.jsonl
- tail -8 ~/labai/data/queue.log   postęp kolejki

## Obieg przy błędzie (zapadka)
kagsave nazwa → labai-expect → labai-check --cases → labai-commit "przypadek: nazwa".
Reguła, której system jeszcze nie spełnia, trafia do znanych problemów (todo) i pokaże NAPRAWIONE.

## Zasady zmian w kodzie (z błędów, które się zdarzyły)
1. Nigdy nie wycinać ani nie edytować plików według indeksów znaków. Tylko skrypty łatek:
   pełne dosłowne zamiany stary→nowy, assert na kotwicy, ochrona przed podwójnym nałożeniem.
2. Każdą łatkę najpierw sprawdzić na kopii lub atrapie; potem labai-check, labai-commit, labai-restart.
3. Progi i kryteria ustalać PRZED testem. Oceniać na świeżych próbkach, nie na danych,
   na których poprawkę projektowano. Wynik zależny od modelu potwierdzić co najmniej 2 przebiegami,
   zanim reguła stanie się twarda.
4. Porównania pojedynczych odpowiedzi „przed/po" są zdominowane przez zmienność modelu.
   Używać zapisanych przypadków (identyczny prompt) albo trendów z labai-metrics.
5. Wyjście Pythona przez potok jest buforowane — do podglądu na żywo: python -u.
6. Vault to dowiązanie do folderu Windows: find wymaga -L; ls -t bywał tam zawodny — używać find -newermt.
7. Artefakty kopiowania: gołe adresy WWW zamieniają się przy wklejaniu do czatu w linki markdown,
   a przy zawijaniu linii w terminalu giną spacje. O treści pliku rozstrzygają grep i liczby,
   nie wklejony tekst. W poleceniach adresy składać z kawałków.
8. Sekrety tylko w ~/.labai_secrets (chmod 600), nigdy w repozytorium ani kopiach; klucze ze zmiennych
   środowiskowych (S2_API_KEY). Usługę uruchamiać z terminala, który je wczytał.
9. Komputer nie zasypia przy zasilaniu z sieci (kolejki nocne). Gdy Ollama nie odpowiada, z WSL:
   powershell.exe -NoProfile -Command 'Start-ScheduledTask -TaskName "Ollama LabAI"'
   Nigdy nie instalować drugiej Ollamy w Ubuntu.
10. Cały kod po angielsku: komentarze, docstringi, komunikaty, prompty, nazwy testów i zmiennych.
   Pilnuje tego tools/lang_check.py w labai-check (więc i w labai-commit/labai-restart). Polski zostaje
   tylko z oznaczeniem `pl-ok` i powodem: słowa dopasowywane do tego, co wpisuje użytkownik, istniejące
   nazwy folderów/plików na dysku (graf, zrodla, rozmowy...), odczyt danych zapisanych przez starsze wersje.
   LABAI.md (ten dziennik) zostaje po polsku.

## Decyzje oparte na danych (nie otwierać bez nowych danych)
- Wnioskowanie po znakach relacji (odwrotna inżynieria, pętle): odrzucone. Trafność znaków 67–80%
  przy progu 80%; ścieżka dwuetapowa poprawna w ok. 58–68%. Wrócić tylko z lepszym modelem ekstrakcji
  (LABAI_GRAPH_MODEL + protokół tools/arm.py).
- qwen3:14b do ekstrakcji: brak wykazanej przewagi. Tryb myślenia: puste odpowiedzi w budżecie 4000
  tokenów — odrzucony.
- Model ABC: odłożony; ponowić tools/diag.py przy ok. 6000 encji (próg: ≥5 kandydatów z ≥3
  niezależnymi połączeniami).
- Weryfikator: ⚠ widoczne w odpowiedziach (reguła: >1/3 fałszywych alarmów → tryb na życzenie).

## Znane problemy
- Przesady typu „central/primary mechanism" nie są łapane (todo_flag w expect.json).
- Zdania-wnioski bez cytatu nie przechodzą weryfikacji.
- Powtarzające się nazwy społeczności.
- Tryb /code: app/code_mode.py poza repozytorium i nieprzetestowany (usługa działa bez niego).

## Przełącznik research/KAG (2026-11-16)
- /research temat: podobny i świeży raport (podobieństwo >= 0.81, wiek <= 180 dni) -> odpowiedź z biblioteki (KAG),
  w przeciwnym razie research. /research! temat: zawsze nowy research.
- Decyzje w data/route_log.jsonl; próg: LABAI_ROUTE_SIM, wiek: LABAI_ROUTE_MAX_DAYS.
- Encje z grafu NIE decydują: ogólne pojęcia (T cells, metabolic reprogramming) udawały pokrycie tematów nigdy niebadanych.
- Tematy kalibracyjne w expect.json (_router): po zbadaniu tematu z listy "research" przenieś go do "kag".

## Pułapki środowiska (2026-12-09, po godzinie diagnozy)
- `qwen35-rag` (qwen3.5:9b, multimodalny) NIE mieści się na RTX 3060 z num_ctx 65536.
  Działa z 16384. Objaw: `cudaMalloc failed` mimo ~10 GB wolnego VRAM, w komunikacie slowo "projector".
- `OLLAMA_MAX_LOADED_MODELS` musi być 2, nie 1: czat i embeddingi działają naprzemiennie,
  a przy limicie 1 Ollama przeładowuje modele i wyszukiwanie w bibliotece pada z ResponseError.
  Model embeddingów waży 0,6 GB, więc oba mieszczą się bez problemu.
- Zadanie harmonogramu "Ollama LabAI" potrafi wystartować w sesji, w której proces jest
  nieubijalny ("Odmowa dostępu") i blokuje kartę. Do zmiany: "Uruchom tylko gdy użytkownik zalogowany".
- Docker Desktop nie startuje po restarcie Windows. Bez niego nie ma Qdranta, czyli nie ma
  ani czatu, ani KAG, ani researchu. Kandydat do zastąpienia natywnym Qdrantem w Ubuntu (oszczędza 2-3 GB RAM).
- Przy 16 GB RAM Firefox potrafi zająć 5 GB i zagłodzić Ollamę ("failed to allocate buffer" = brak RAM, nie VRAM).
- Rozróżnienie błędów: `cudaMalloc failed` = VRAM; `cpu_buffer_type_alloc_buffer` = RAM.
- Start od zera: `labai-start` (tools/start.sh) sprawdza Ollamę, Qdranta i usługę po kolei.
- W VS Code: "WSL: Connect to WSL", folder ~/labai. Nigdy przez \\wsl$ ani z OneDrive.

## Moduł propozycji przeglądów (app/review_ideas.py)
Wybór tematów obliczalny, model tylko formułuje tezę. Sygnały: spór (>=2 pary sprzecznych
ustaleń z raportów), pomost między społecznościami grafu, masa prac w bibliotece, nasycenie
(istniejące przeglądy z Europe PMC/PubMed). Każda propozycja MUSI mieć spór - propozycje
budowane z samego pomostu dawały bełkot ("ROS" trafiało w Robot Operating System).
Uruchomienie: cd ~/labai/app && python3 -u review_ideas.py 5
