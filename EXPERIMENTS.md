# EXPERIMENTS.md — Dziennik eksperymentów mini-vLLM

Chronologiczny zapis hipotez, implementacji, audytów i pomiarów wydajności dla kolejnych etapów projektu `mini-vLLM` (`Qwen/Qwen2.5-0.5B`).

---

## Etap 1 — Inspekcja `.safetensors`, `ModelConfig` i `load_weights`

* **Status:** Ukończony (3/3 testy `pytest` zielone)
* **Hipoteza:** Użycie formatu `.safetensors` (`safe_open` opartego na `mmap`) pozwoli zmapować ~1 GB wag `Qwen2.5-0.5B` w czasie rzędu kilkunastu milisekund bez narzutu `pickle`, a poprawne podpięcie `tie_word_embeddings` pomiędzy `model.embed_tokens.weight` i `lm_head.weight` wyeliminuje duplikację macierzy słownika `[151936, 896]` w pamięci.
* **Co wdrożono:** Parser `ModelConfig.from_json` w `src/mini_vllm/config.py`, loader wag `load_weights` z obsługą wielu shardów i współdzieleniem wskaźnika pamięci (`data_ptr()`) w `src/mini_vllm/loader.py`, zestaw testów referencyjnych `tests/test_loader.py` oraz skrypt `scripts/inspect_weights.py`.
* **Kluczowa obserwacja:** Zdecydowaną większość parametrów małego modelu `Qwen2.5-0.5B` stanowią warstwy **MLP (`63.52%` — `627.57 MB`)** oraz **macierz Embeddingu (`27.56%` — `272.27 MB`)**, podczas gdy wszystkie 24 warstwy **Attention (dzięki GQA 14:2) ważą łącznie tylko `8.92%` (`88.14 MB`)**, a normy `RMSNorm` zaledwie `0.01%` (`0.09 MB`). Brak weight tyingu powiększyłby zużycie pamięci o ponad jedną czwartą (`+27.56%`).
* **Metryki:**
  * Czas mapowania wag (`safe_open` na CPU): **`11.34 ms`**
  * Klucze `state_dict` / unikalne bufory: **`291` / `290`**
  * Unikalne parametry: **`494 032 768`** (`torch.bfloat16`)
  * Zajętość pamięci z weight tyingiem: **`988.07 MB`** (`942.29 MiB`)
  * Zajętość pamięci bez weight tyingu: **`1260.33 MB`** (`1201.95 MiB`) — **oszczędność `272.27 MB` (`259.66 MiB`)**

---

## Etap 2 — Tokenizacja Byte-Level BPE i warstwa `Embedding`

* **Status:** Ukończony (5/5 testów `pytest` zielone)
* **Hipoteza:** Bezpośrednie indeksowanie wierszy macierzy `embed_tokens.weight` (`[151936, 896]`, `bfloat16`) odwzoruje wsad tokenów `[B, S]` na ciągły tensor `[B, S, D]` bitowo identycznie z `transformers` przy zerowym koszcie arytmetycznym (`0 FLOPs`) i bez alokacji pośredniej macierzy *one-hot*, zachowując współdzielony adres `data_ptr()` z `lm_head.weight`.
* **Co wdrożono:** Wrapper `Tokenizer` w `src/mini_vllm/tokenizer.py` (obsługa Byte-Level BPE, szablonu ChatML oraz zbioru `stop_token_ids = {151643, 151645}`), własna klasa `Embedding` w `src/mini_vllm/layers.py` z walidacją wymiarów, typów całkowitych i zakresu `[0, vocab_size)` oraz zestaw 5 testów referencyjnych w `tests/test_embedding.py`.
* **Kluczowa obserwacja:** Słownik tokenizera Qwen2.5 liczy `151 665` tokenów, lecz macierz osadzeń jest dopadowana do `151 936` (`1187 × 128`) pod wyrównanie kafelków GEMM na GPU oraz zapas na tokeny specjalne. Dla wsadu `[4, 1024]` indeksowanie kopiuje jedynie `7.34 MB` (`0 FLOPs`), podczas gdy jawna reprezentacja *one-hot* `[4, 1024, 151936]` w `bfloat16` wymagałaby `1.24 GB` pamięci i `1.12 TFLOPs`. Na GPU warunki postaci `if (input_ids < 0).any():` wymuszają synchronizację strumienia CPU–GPU (`DtoH`), dlatego w produkcyjnych pętlach dekodowania walidację zakresów wykonuje się na wejściu silnika na CPU.
* **Metryki:**
  * Zgodność z `AutoModelForCausalLM.get_input_embeddings()`: **100% zgodności bitowej (`torch.equal`, `atol=0, rtol=0`)**
  * Ciągłość wyjścia i zero-copy wag: **`out.is_contiguous() == True`**, **`emb.weight.data_ptr() == lm_head.weight.data_ptr()`**
  * Czas wykonania pełnego zestawu `tests/test_embedding.py` (5 testów na CPU): **`29.87 s`** (z wczytaniem modelu referencyjnego)
