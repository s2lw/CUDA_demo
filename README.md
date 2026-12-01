# Optymalizacja programów CUDA

Kod demonstracyjny redukcji równoległej w CUDA (`V0`–`V4`), testu Occupancy oraz mikrobenchmarku `__shfl_down_sync` i `__reduce_add_sync`.

## Wymagania

- GPU NVIDIA z architekturą `sm_80+` (domyślnie NVIDIA L4: `sm_89`)
- CUDA Toolkit (`nvcc`)
- Python 3: `pip install pandas matplotlib`

## Pliki

- `reduction_bench.cu` – benchmark 5 wersji redukcji tablicy `float` (64 MB) oraz test Occupancy dla `V4` (`BlockSize`: 32–1024). Generuje `results.csv` i `occupancy.csv`.
- `reduction_redux_compute.cu` – mały benchmark compute-bound dla redukcji `unsigned int` w osnowie (`__shfl_down_sync` i `__reduce_add_sync`). Zadziałą tylko dla sm_89 i nowszych.
- `plot1.py`, `plot2.py` – generowanie wykresów z plików CSV.

## Kompilacja (NVIDIA L4, `sm_89`)

```bash
nvcc -O3 -arch=sm_89 --ptxas-options=-v reduction_bench.cu -o reduction_bench
nvcc -O3 -arch=sm_89 reduction_redux_compute.cu -o reduction_redux_compute
```

Dla innej karty graficznej należy zmienić parametr `-arch` (np. `sm_80`, `sm_86`).

## Uruchomienie

```bash
./reduction_bench
python3 plot1.py
python3 plot2.py
./reduction_redux_compute
```
