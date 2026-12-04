# PORR — Równoległy algorytm PSO (Particle Swarm Optimization)

Proceduralna (bezobiektowa) implementacja algorytmu optymalizacji rojem cząstek (PSO) w języku Rust, przygotowana w wersji sekwencyjnej oraz dwóch wariantach równoległych korzystających ze wspólnej bazy obliczeniowej (`init_swarm`, `update_swarm`, `update_best`, `is_converged`).

## Tryby wykonania

* **`seq`** (`run_pso_seq`) — czysta implementacja sekwencyjna stanowiąca punkt odniesienia $T(n, 1)$.

**Etap I (wątki i procesy współbieżne):**
* **`threads`** (`run_pso_par`) — wątki współbieżne (`std::thread::scope`) i pamięć dzielona z podwójnym buforowaniem (*ping-pong*), wyrównaniem linii cache (`#[repr(align(64))]`) oraz hybrydową barierą aktywną (`SpinBarrier`).
* **`processes`** (`run_pso_processes`) — prawdziwe procesy współbieżne systemu operacyjnego uruchamiane przez `std::process::Command`, komunikujące się z koordynatorem binarnym protokołem przez potoki (`stdin`/`stdout`).

**Etap II (komunikaty i zdalne wywołania):**
* **`channels`** (`run_pso_channels`) — przesyłanie komunikatów przez kanały (`std::sync::mpsc`) w modelu koordynator–pracownicy (bez `Mutex`, `RwLock` i barier).
* **`rpc`** (`run_pso_rpc`) — zdalne wywołania procedur (`Init`, `Step`, `Stop`) po sieci TCP (`std::net::TcpStream` / `TcpListener` z `TCP_NODELAY`) na niezależnych serwerach roboczych (lokalnie lub na osobnych maszynach w sieci).

## Funkcje testowe

* **`generalized-rosenbrock`**:
  $$f(x) = 1 + \sum_{i=2}^{d} \left[100(x_i - x_{i-1}^2)^2 + (1 - x_{i-1})^2\right]$$
  Minimum globalne: $x^* = (1, 1, \dots, 1)$, $f(x^*) = 1.0$.
* **`penalty`**:
  $$f(x) = \sum_{i=1}^{d} \frac{(x_i - 1)^2}{10^5} + \left(\sum_{i=1}^{d} x_i^2 - 0.25\right)^2$$
  Minimum globalne leży w pobliżu sfery $\sum_{i=1}^{d} x_i^2 = 0.25$ (dla $d = 3$: $x^* \approx (0.2887, 0.2887, 0.2887)$, $f(x^*) \approx 1.517934 \times 10^{-5}$).

## Pomiar czasu i wzór na przyspieszenie

Przyspieszenie wyznaczane jest zgodnie ze wzorem:

$$S(n, p) = \frac{T(n, 1)}{T(n, p)}$$

gdzie:
* $n$ — rozmiar problemu (np. liczba cząstek `-p` przy ustalonym wymiarze `-d`),
* $p$ — liczba wątków roboczych (`-t`),
* $T(n, 1)$ — całkowity czas wykonania wersji sekwencyjnej (`Total time` dla `--mode seq`),
* $T(n, p)$ — całkowity czas wykonania wersji równoległej dla $p$ wątków (`Total time` dla `--mode threads` lub `--mode channels`, obejmujący również narzut tworzenia wątków i synchronizacji).

Program wypisuje trzy metryki czasowe oraz liczbę wykonanych iteracji:
- **`Total time`** — całkowity czas wykonania algorytmu (wartość podstawiana do wzoru na $S(n, p)$).
- **`Seq time`** — łączny czas części nieskalowalnej i narzutu synchronizacji (`Total time - Parallel time`), obejmujący walidację, alokację struktur, tworzenie i łączenie wątków, redukcję `g_best`, finalizację oraz komunikację (bariery i blokady w `threads` albo kanały i pracę koordynatora w `channels`). W trybie `seq` jest równy `Total time`.
- **`Parallel time`** — łączny czas czystych obliczeń skalowalnych na pod-roju (inicjalizacja, aktualizacja pozycji i prędkości, lokalne `p_best` oraz sprawdzanie zbieżności, mierzone na wątku `thread_id == 0`). W trybie `seq` wynosi `0`.
- **`Iterations`** — faktyczna liczba wykonanych iteracji (do kontroli warunku stopu między uruchomieniami).

> **Uwaga do benchmarków:** PSO jest algorytmem stochastycznym, więc kryterium zbieżności `epsilon` może zatrzymywać różne uruchomienia po innej liczbie iteracji. Aby porównać czyste przyspieszenie obliczeń $S(n, p)$ przy identycznej liczbie operacji, w testach wydajnościowych ustawiaj `-e 0` (wymusza wykonanie dokładnie `-m` iteracji).

## Weryfikacja poprawności wyniku

Po zakończeniu obliczeń i zatrzymaniu pomiaru czasu (bez wpływu na $T(n, p)$) program automatycznie sprawdza poprawność znalezionego rozwiązania $x$, wypisując dwie normy euklidesowe:

* **`Grad norm`** — norma euklidesowa gradientu $\|\nabla f(x)\|_2$, pełniąca rolę residuum warunku koniecznego istnienia minimum ($\nabla f(x^*) = 0$).
* **`Error norm`** — odległość euklidesowa od analitycznego minimum globalnego $\|x - x^*\|_2$, gdzie:
  * dla `generalized-rosenbrock`: $x^* = (1, 1, \dots, 1)$,
  * dla `penalty`: $x^* = (t^*, t^*, \dots, t^*)$, przy czym $t^*$ jest wyznaczane numerycznie (metodą Newtona) jako dodatni pierwiastek równania $2d(t^*)^3 + (10^{-5} - 0.5)t^* - 10^{-5} = 0$.

Wartości obu norm bliskie `0` potwierdzają zbieżność roju do właściwego minimum.

## Argumenty CLI

| Flaga | Opis | Wartość domyślna |
| :--- | :--- | :--- |
| `-p, --particles <N>` | Liczba cząstek w roju | *wymagane* |
| `-d, --dimensions <D>` | Wymiar przestrzeni | *wymagane* |
| `-f, --heuristic <FN>` | Funkcja celu (`generalized-rosenbrock` \| `penalty`) | *wymagane* |
| `--mode <MODE>` | Tryb wykonania (`seq` \| `threads` \| `processes` \| `channels` \| `rpc`) | `seq` |
| `-t, --threads <T>` | Liczba wątków lub procesów (ignorowana dla `seq` i `rpc`) | `1` |
| `--rpc-server <ADDR>` | Uruchamia proces jako serwer RPC nasłuchujący na `host:port` | *brak* |
| `--workers <LISTA>` | Adresy serwerów RPC rozdzielone przecinkiem (dla `--mode rpc`) | *brak* |
| `-w, --w <VAL>` | Współczynnik bezwładności | `0.5` |
| `--c1 <VAL>` | Współczynnik kognitywny | `2.0` |
| `--c2 <VAL>` | Współczynnik społeczny | `2.0` |
| `-e, --epsilon <VAL>` | Próg zatrzymania dla maksymalnej prędkości ($L_\infty$) | `1e-6` |
| `-m, --max-iter <N>` | Maksymalna liczba iteracji | `10000` |
| `--min-bound <VAL>` | Dolna granica losowania pozycji początkowych | `-5.0` |
| `--max-bound <VAL>` | Górna granica losowania pozycji początkowych | `5.0` |

## Kompilacja i testy

Kompilacja z pełną optymalizacją (`--release` jest obowiązkowe przy pomiarach czasu):

```bash
cargo build --release
```

### 1. Szybki test poprawności (tryby lokalne)

Oczekiwane wyniki (oraz `Grad norm` i `Error norm` bliskie `0`):
* `generalized-rosenbrock` ($d = 3$): `1.000000e0` w `[1.0000, 1.0000, 1.0000]`
* `penalty` ($d = 3$): `~1.517934e-5` w `[0.2887, 0.2887, 0.2887]`

```bash
for fn in generalized-rosenbrock penalty; do
  echo "=== $fn | seq ==="
  ./target/release/porr -p 200 -d 3 -f "$fn" --mode seq

  for mode in threads processes channels; do
    echo "=== $fn \vert{}$mode (t=4) ==="
    ./target/release/porr -p 200 -d 3 -f "$fn" --mode "$mode" -t 4
  done
done
```

### 2. Benchmark skalowania i narzutu synchronizacji (tryby lokalne)

Flaga `-e 0` wymusza stałą liczbę iteracji (`-m 2000`), dzięki czemu wszystkie warianty wykonują identyczną liczbę operacji. Uruchomienie z `-t 1` pozwala zmierzyć sam narzut synchronizacji/IPC względem czystego `--mode seq` ($T(n, 1)$). Liczbę rdzeni sprawdzisz komendą `nproc`, a czas trwania dopasujesz zmianą `-p` lub `-m`.

```bash
FN=generalized-rosenbrock # lub: penalty

echo "=== seq — T(n, 1) ==="
./target/release/porr -p 20000 -d 30 -m 2000 -e 0 -f "$FN" --mode seq

for mode in threads processes channels; do
  for t in 1 2 4 8; do
    echo "=== $mode (t=$t) ==="
    ./target/release/porr -p 20000 -d 30 -m 2000 -e 0 -f "$FN" --mode "$mode" -t "$t"
  done
done
```

### 3. Testy zdalnych wywołań (`rpc`)

Tryb `rpc` wymaga wcześniejszego uruchomienia serwerów roboczych (lokalnie w tle lub na osobnych maszynach w sieci, np. `--rpc-server 0.0.0.0:9001`). Serwery pozostają aktywne między kolejnymi wywołaniami klienta.

```bash
# 1. Start 4 serwerów RPC lokalnie w tle
./target/release/porr --rpc-server 127.0.0.1:9001 &
./target/release/porr --rpc-server 127.0.0.1:9002 &
./target/release/porr --rpc-server 127.0.0.1:9003 &
./target/release/porr --rpc-server 127.0.0.1:9004 &
sleep 0.5

# 2. Test poprawności na 4 serwerach
./target/release/porr -p 200 -d 3 -f generalized-rosenbrock --mode rpc \
  --workers 127.0.0.1:9001,127.0.0.1:9002,127.0.0.1:9003,127.0.0.1:9004
./target/release/porr -p 200 -d 3 -f penalty --mode rpc \
  --workers 127.0.0.1:9001,127.0.0.1:9002,127.0.0.1:9003,127.0.0.1:9004

# 3. Benchmark skalowania (p = 1, 2, 4)
./target/release/porr -p 20000 -d 30 -m 2000 -e 0 -f penalty --mode rpc \
  --workers 127.0.0.1:9001

./target/release/porr -p 20000 -d 30 -m 2000 -e 0 -f penalty --mode rpc \
  --workers 127.0.0.1:9001,127.0.0.1:9002

./target/release/porr -p 20000 -d 30 -m 2000 -e 0 -f penalty --mode rpc \
  --workers 127.0.0.1:9001,127.0.0.1:9002,127.0.0.1:9003,127.0.0.1:9004

# 4. Zatrzymanie lokalnych serwerów
pkill -f "porr --rpc-server"
```