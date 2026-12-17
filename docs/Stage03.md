# Stage 03: Tensor Operations and Matrix Multiplication

**Status:** Complete. 57 tests pass, 1 skipped (the Hugging Face tokenizer comparison from Stage 02, which still needs its fixture).

## Goal

Build the numerical toolkit that the encoder layers in Stage 04 will be assembled
from, in pure PHP: matrix multiplication, softmax, LayerNorm, GELU and the
reshaping needed for multi-head attention. Make the multiplication, which
dominates the run time, as fast as PHP allows.

## Current inference kernels

`LinearProjections` selects the weight layout for attention and feed-forward
layers. `DenseKernel`, `DenseTallKernel` and `DenseAttentionKernel` specialize
common matrix shapes. `ProjectionBlocks` keeps the weights in smaller groups
of rows. The general matrix path still handles unsupported shapes.

`Activation::gelu()` evaluates the error function inside its matrix loop for
common inputs. It keeps the original GELU formula. The regression tests compare
specialized paths with scalar or general matrix results, including real weights.

The rest of this document records the original design experiments. The timing
estimates below predate the specialized kernels. See [Stage 04](Stage04.md#measurements)
for current encoder timings.

## Original implementation

| Area | Result |
|---|---|
| Storage | `Matrix`: immutable 2-D matrix stored as a list of PHP-array rows, chosen by benchmark |
| Multiplication | One register-blocked kernel (`A·Bᵀ`) serves every multiply in the encoder |
| Speed | **~1,000 MFLOP/s with JIT**, ~140 MFLOP/s without (2.4× and 1.5× faster than a plain dot product) |
| Operations | `linear`, `matmul`, `transpose`, `add`, `scale`, masked `softmaxRows`, `layerNorm`, `sliceColumns`, `concatColumns` |
| GELU | Exact (erf-based) GELU; PHP has no `erf()`, so one was written, accurate to **3e-15** |
| Loader | `ModelLoader::matrix()`, `vector()` and `rowsMatrix()` return weights in the new types |
| Projection | Full 6-layer forward pass for 16 tokens: **~0.36 s with JIT**, ~2.5 s without |
| Tests | 23 new tests: kernel vs a naive triple loop, hand-computed cases, maths properties, real weights |
| Tooling | `composer benchmark` runs every operation of one layer at real sizes |

## Where the time goes

One forward pass for *N* tokens costs about **2 × 21.2 M × N** floating-point
operations in the Linear layers, plus **4 × N² × 384 × 6** in attention. For
sentence-length inputs, over 95% of the time is spent in matrix
multiplication, so that is where the design effort went.

```mermaid
pie showData title "One encoder layer, 16 tokens, JIT on (~61 ms)"
    "FFN up [16,384]·[1536,384]ᵀ" : 18.7
    "FFN down [16,1536]·[384,1536]ᵀ" : 19.1
    "Q, K, V projections" : 14.8
    "Attention output projection" : 4.6
    "GELU" : 2.4
    "Attention maths (12 heads)" : 0.9
    "Add + LayerNorm ×2" : 0.5
```

## Design decision 1: storage layout

Benchmark: the feed-forward multiply `[16, 384] · [1536, 384]ᵀ`, best of three runs,
PHP 8.4.

| Layout and loop | JIT off | JIT on | Memory per float |
|---|---|---|---|
| Rows, `foreach` dot product | 101 MFLOP/s | 407 MFLOP/s | 32 B |
| Flat array, index arithmetic | 69 MFLOP/s | 482 MFLOP/s | 28 B |
| `SplFixedArray`, index arithmetic | 55 MFLOP/s | 158 MFLOP/s | 16 B |
| Packed binary string, unpack rows on demand | 124 MFLOP/s | 518 MFLOP/s | 4 B, but **+700 ms per forward pass** to unpack |
| **Rows, 8 output columns per pass (chosen)** | **147 MFLOP/s** | **985 MFLOP/s** | 32 B |
| 8-row blocks in one array (not adopted, see below) | 115 MFLOP/s | 884 MFLOP/s | 23 B |

- **`SplFixedArray`** has the smallest footprint but is the slowest layout by far.
- **Packed binary strings** were the most attractive memory option. Unpacking
  costs ~12 µs per 384-float row, about 0.7 s per forward pass whatever the text
  length, which doubles the time for short texts.
- **Rows of PHP arrays** read with `foreach` are the fastest access pattern in
  PHP, with or without JIT.

### Why a row costs 32 bytes per float

PHP stores each array element in a 16-byte slot and rounds capacity up to a
power of two. A 384-float row gets 512 slots (8,192 bytes) plus an 8-byte
header. 8,200 bytes doesn't fit in two 4 KiB pages, so the row takes three:
12,288 bytes, or 32 bytes per float. Storing 8 rows in one array (3,072 floats)
wastes less: 23 bytes per float, 30% less memory. It runs at the same speed
with JIT and 9% slower without, but it would need a second matrix type just for
weights. It is recorded here as a **measured, ready-to-use optimisation** in case
memory becomes the constraint. The original matrix layout used 306 MB for encoder weights.

## Original design decision 2: one kernel for every multiply

PyTorch stores a Linear weight as `[out_features, in_features]`, so a layer
computes `x · Wᵀ`. A kernel for **A · Bᵀ** reads both operands row by row, which is
PHP's fast path, and it covers every multiply in the encoder:

| Encoder step | Computed as | Shapes (N tokens) |
|---|---|---|
| Linear layers (Q, K, V, output, FFN) | `linear(x, W, b)` = x · Wᵀ + b | [N,384]·[384,384]ᵀ, [N,384]·[1536,384]ᵀ, [N,1536]·[384,1536]ᵀ |
| Attention scores | Q_h · K_hᵀ | [N,32]·[N,32]ᵀ → [N,N] |
| Attention output | P · V_h = P · (V_hᵀ)ᵀ | [N,N]·[32,N]ᵀ → [N,32] |

### Register blocking

```mermaid
flowchart LR
    subgraph B["B (e.g. W, 1536 rows)"]
        direction TB
        W0["rows j … j+7<br/>held in 8 local variables"]
        W1["next 8 rows"]
        W2["…"]
    end
    subgraph A["A (N token rows)"]
        direction TB
        X0["row 0"]
        X1["row 1"]
        XN["row N−1"]
    end
    subgraph K["inner loop, one pass over a row of A"]
        L["foreach x as k ⇒ v:<br/>s0 += v·w0[k] … s7 += v·w7[k]<br/>(1 load of v, 8 multiply-adds)"]
    end
    W0 --> L
    X0 --> L
    X1 --> L
    XN --> L
    L --> C["C[i][j … j+7]"]
```

Each value of `A` is loaded once and used for 8 multiply-adds, which cuts
interpreter overhead per operation. The 8 weight rows (~25 KB) stay in the CPU
cache while every token row streams past. If the output width isn't a multiple
of 8, the leftover columns are handled one at a time; the tests cover widths 1,
7, 15, 16, 17 and 24.

## Design decision 3: exact GELU with a fast `erf`

`config.json` specifies `"hidden_act": "gelu"`, the **exact** form
`½·x·(1 + erf(x/√2))`, not the tanh approximation. PHP has no `erf()`, and GELU
runs ~150,000 times per 16-token forward pass, so it needs to be both exact and
fast.

```mermaid
flowchart TD
    X["erf(x)"] --> NAN{"NaN or |x| ≥ 6?"}
    NAN -- yes --> SAT["NaN, or ±1 (exact in double precision)"]
    NAN -- no --> LOOK["nearest grid point x₀ = round(32·|x|) / 32<br/>d = |x| − x₀, |d| ≤ 1/64"]
    LOOK --> HORNER["10-term Taylor polynomial around x₀<br/>(Horner's rule, unrolled)"]
    HORNER --> SIGN["apply sign: erf(−x) = −erf(x)"]

    subgraph BUILD["Table: built once, on first call (193 points × 10 coefficients)"]
        REF["erfReference(x₀)<br/>Maclaurin series for |x| below 2.5<br/>continued fraction (Lentz) above"]
        DER["higher derivatives in closed form:<br/>erf⁽ᵐ⁺¹⁾(x) = (−1)ᵐ Hₘ(x) · (2/√π) e^(−x²)<br/>Hₘ = Hermite polynomials"]
    end
    REF -.-> LOOK
    DER -.-> LOOK
```

| Version | Max error vs Python's `math.erf` (14,000 points) | Time per call, JIT off / on |
|---|---|---|
| `erfReference()` (series / continued fraction) | 6.0e-15 | 1,883 ns / 1,092 ns |
| **`erf()` (table + Taylor, used by GELU)** | **2.9e-15** | **269 ns / 116 ns** |

This cut GELU from 16.7 ms to 2.3 ms per layer (JIT on), taking the projected
forward pass from 456 ms to 357 ms. `erfReference()` is kept as the readable
definition that the table is built from and tested against.

## Operations

```mermaid
flowchart TD
    subgraph Stage4["How Stage 04 will combine them: one encoder layer"]
        IN["x [N, 384]"] --> Q["linear → Q"]
        IN --> KK["linear → K"]
        IN --> V["linear → V"]
        Q --> SL["sliceColumns ×12 heads<br/>[N, 32] each"]
        KK --> SL
        V --> SL
        SL --> SC["matmulTransposed(Q_h, K_h)<br/>scale(1/√32)"]
        SC --> SM["softmaxRows(·, attention mask)"]
        SM --> PV["matmulTransposed(P, transpose(V_h))"]
        PV --> CC["concatColumns → [N, 384]"]
        CC --> AO["linear (attention output)"]
        AO --> R1["add(·, x) → layerNorm"]
        R1 --> F1["linear → [N, 1536]"]
        F1 --> G["Activation::gelu"]
        G --> F2["linear → [N, 384]"]
        F2 --> R2["add(·, residual) → layerNorm"]
        R2 --> OUT["x′ [N, 384]"]
    end
```

| Method | Purpose | Notes |
|---|---|---|
| `Operations::matmulTransposed(A, B, bias?)` | A · Bᵀ (+ bias) | The blocked kernel |
| `Operations::linear(x, W, b)` | x · Wᵀ + b | PyTorch convention; bias fused into the kernel |
| `Operations::matmul(A, B)` | A · B | Via `transpose(B)` + the kernel |
| `Operations::transpose(A)` | Aᵀ | |
| `Operations::add(A, B)` | A + B | Embedding sums, residual connections |
| `Operations::scale(A, f)` | f · A | Attention scaling by 1/√32 |
| `Operations::softmaxRows(A, mask?)` | Row-wise softmax | Subtracts the row max (no overflow); masked columns are exactly 0 |
| `Operations::layerNorm(x, γ, β, ε)` | Per-row normalisation | Population variance, as in PyTorch |
| `Operations::sliceColumns(A, start, len)` | Column block | Split into attention heads |
| `Operations::concatColumns([A, B, …])` | Join side by side | Merge attention heads |
| `Activation::gelu(A)` / `geluValue(x)` | Exact GELU | Table-driven `erf` |
| `Activation::erf(x)` / `erfReference(x)` | Error function | Fast / reference |

All operations are pure (inputs are never modified, which a test checks) and
validate shapes up front, so a shape bug raises `InvalidArgumentException`
instead of producing wrong numbers.

## Components

| File | Responsibility |
|---|---|
| `src/Tensor/Matrix.php` | Immutable matrix value object; `fromRows`, `fromFlat`, `zeros`, `row`, `get`, `shape` |
| `src/Tensor/Operations.php` | The kernel and every matrix operation above |
| `src/Tensor/Activation.php` | `erf` (fast and reference) and exact GELU |
| `src/Model/ModelLoader.php` | New: `matrix()`, `vector()`, `rowsMatrix()` |
| `tools/benchmark-tensor.php` | Times every operation of one encoder layer with real weights |

## Usage

```php
use MinilmPhp\Model\ModelLoader;
use MinilmPhp\Tensor\Activation;
use MinilmPhp\Tensor\Operations;

$model = ModelLoader::load(__DIR__ . '/models/all-minilm-l6-v2');

// Embedding lookup for "[CLS] hello world [SEP]": a [4, 384] Matrix.
$x = $model->rowsMatrix('embeddings.word_embeddings.weight', [101, 7592, 2088, 102]);

// Feed-forward up-projection + GELU: [4, 384] → [4, 1536].
$h = Activation::gelu(Operations::linear(
    $x,
    $model->matrix('encoder.layer.0.intermediate.dense.weight'),
    $model->vector('encoder.layer.0.intermediate.dense.bias'),
));
```

## Running with JIT

JIT gave a 5–7× speedup in the original tests. It is part of
OPcache, which ships with PHP:

```bash
# One-off, on the command line
php -d opcache.enable_cli=1 -d opcache.jit=tracing -d opcache.jit_buffer_size=128M your-script.php
```

```ini
; Or permanently, in php.ini
opcache.enable=1
opcache.enable_cli=1
opcache.jit=tracing
opcache.jit_buffer_size=128M
```

```bash
composer benchmark          # tools/benchmark-tensor.php with JIT on, 16 tokens
composer benchmark -- 128   # another sequence length
```

## Verification

| Test file | What it covers |
|---|---|
| `OperationsTest` (12 tests) | Matrix construction and validation; matmul hand-computed; **blocked kernel vs naive triple loop** on 7 random shapes (block-size edges 1/7/8/15/16/17/24, inner size up to 384) to 1e-12; empty shapes; transpose; add/scale; softmax exact values, huge scores (1000+) without overflow, rows sum to 1; masked softmax equals softmax of the unpadded row; LayerNorm hand-computed, mean 0 / variance 1, γ/β; slice/concat round trip; inputs never modified |
| `ActivationTest` (7 tests) | `erf` at 9 published values (±, to 1e-15); tail `1 − erf` at 2.5/3/4 to 1e-16; saturation and NaN; continuity at the 2.5 switch point and monotonicity over [−6, 6]; **fast vs reference** at all 192 grid points, all midpoints and 2,000 random points; GELU at known Φ values; matrix vs scalar GELU |
| `RealWeightsTest` (4 tests) | Real weights: `matrix()`/`vector()`/`rowsMatrix()` shapes and values; embedding stage (word + position + type, LayerNorm) yields mean 0 / variance 1 after undoing γ/β; **blocked kernel vs naive dot products on real FFN weights**; memory of all encoder weights as matrices |

```
OK: 57 passed, 0 failed, 1 skipped, 4297 assertions
```

The real-weights tests run every operation on the real model but cannot yet
check the final numbers; that needs the complete encoder (Stage 04) and the
reference embeddings (Stage 06).

## Measurements

Projected time for a full 6-layer forward pass (`tools/benchmark-tensor.php`
× 6, PHP 8.4, one CPU core):

| Tokens | JIT on | JIT off | Attention share (JIT on) |
|---|---|---|---|
| 8 | 0.18 s | – | <1% |
| 16 | **0.36 s** | **2.5 s** | 2% |
| 64 | 1.5 s | 10.1 s | 4% |
| 128 | 3.1 s | – | 7% |
| 256 (maximum) | 6.7 s | 44.9 s | 14% |

| Metric | Value |
|---|---|
| Kernel throughput, JIT on / off | ~1,000 / ~140 MFLOP/s |
| GELU per layer, 16 tokens, JIT on | 2.3 ms (was 16.7 ms with the series `erf`) |
| Encoder weights as `Matrix` rows | 306 MB (word embeddings excluded) |
| Working memory, one layer, 16 tokens | ~70 MB peak (benchmark script) |

Sentence-length inputs (~10–30 tokens) take well under a second with JIT.
That's usable for batch indexing and for requests that can tolerate it, though
far slower than native runtimes.

## Findings and decisions

1. **JIT is the single biggest factor** (5–7×). The docs and the `composer benchmark`
   script use it, and the README should recommend it.
2. **Row arrays + 8-way blocking** gave the best speed. `SplFixedArray` and packed
   strings, the memory-saving options, cost too much time.
3. **PHP's allocator makes 384-wide rows expensive** (32 B/float). The 8-row block
   layout would save 30% of weight memory at no JIT cost; it is documented
   above and can be adopted if memory becomes the limit.
4. **Exact GELU is affordable.** A table-driven Taylor expansion of `erf` is both
   faster (7–9×) and more accurate than the textbook series.
5. **Testing gotcha:** PHP silently truncates float array keys to integers
   (`[0.5 => …]` becomes `[0 => …]`), which broke the first version of a test
   table. Test data now uses lists of pairs.

## Next: Stage 04

Six transformer encoder layers: build the embedding stage and the
`Attention`, `FeedForward` and `LayerNorm` layer classes from these
operations, as in the diagram above, and run a full forward pass over a
tokenized sentence. Attention masks from `Tokenizer::encodeBatch()` feed straight
into `softmaxRows()`.
