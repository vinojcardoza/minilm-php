# Stage 01: Safetensors Reader and PHP Weight Converter

**Status:** Complete. 15 tests pass, including bit-exact checks against the real model.

## Goal

Get the pretrained all-MiniLM-L6-v2 weights from Hugging Face into a form that
plain PHP can load quickly, without Python, ONNX or any external service.

## What was achieved

| Area | Result |
|---|---|
| Download | `tools/download-model.php` fetches the original model files using only PHP streams |
| Read | `SafetensorsReader` parses the safetensors format and validates it |
| Validate | Every tensor's name, type and shape is checked against `config.json` before anything is written |
| Convert | 101 encoder tensors are written to one compact binary file (`weights.bin`, 86.1 MB) in under 1 second |
| Index | `weights.php` records where each tensor sits; plain PHP, so OPcache can cache it |
| Load | `ModelLoader` reads whole tensors, or single rows of the embedding table |
| Accuracy | Converted weights are **bit-identical** to the originals |
| Tests | Dependency-free test runner; 15 tests, 245 assertions |

## Overall flow

```mermaid
flowchart TD
    HF[("Hugging Face<br/>sentence-transformers/all-MiniLM-L6-v2")]

    subgraph S1["1. Download (tools/download-model.php)"]
        DL["PHP streams over HTTPS<br/>write to .part, then rename"]
    end

    SRC[("models/source/all-MiniLM-L6-v2/<br/>model.safetensors · config.json · vocab.txt<br/>tokenizer files · 1_Pooling/config.json")]

    subgraph S2["2. Convert (tools/convert-weights.php → WeightConverter)"]
        CFG["ModelConfig::fromDirectory<br/>read config.json + sentence_bert_config.json"]
        RD["SafetensorsReader::open<br/>parse and validate header"]
        MAP["Map names<br/>strip 'bert.' prefix if present"]
        VAL{"All 101 expected tensors<br/>present, float, right shape?"}
        ERR["Stop with a list of every mismatch<br/>(nothing is written)"]
        STR["Stream each tensor in 4 MiB chunks<br/>FloatCodec → little-endian F32"]
        DROP["Skip unused tensors<br/>pooler.* · position_ids"]
        WR["Write weights.bin.tmp + weights.php.tmp<br/>with SHA-256 checksums"]
        REN["Rename to final names<br/>copy vocab and config files"]
    end

    OUT[("models/all-minilm-l6-v2/<br/>weights.bin · weights.php<br/>config.json · vocab.txt · ...")]

    subgraph S3["3. Load at runtime (ModelLoader)"]
        LD["ModelLoader::load<br/>check format version + file size<br/>(optional full checksum)"]
        FL["floats(name)<br/>whole tensor → list of floats"]
        RW["rows(name, ids)<br/>embedding lookup, only the rows needed"]
    end

    HF --> DL --> SRC
    SRC --> CFG --> RD --> MAP --> VAL
    VAL -- no --> ERR
    VAL -- yes --> STR
    RD -. "unused tensors" .-> DROP
    STR --> WR --> REN --> OUT
    OUT --> LD
    LD --> FL
    LD --> RW
```

## Safetensors file layout

The reader reads only the header when a file is opened. Tensor bytes are read
on demand.

```mermaid
flowchart LR
    A["8 bytes<br/>header length N<br/>(u64, little-endian)"] --> B["N bytes<br/>JSON header<br/>name → dtype, shape, data_offsets"] --> C["Raw tensor data<br/>row-major, little-endian"]
```

Checks made on open:

- the header length is sensible and lies inside the file
- the header is valid JSON
- every dtype is a known safetensors type
- shapes are lists of non-negative integers
- offsets are ordered and lie inside the data section
- each tensor's byte length equals `product(shape) × element size`

## Converted format

```mermaid
flowchart LR
    subgraph IDX["weights.php (index)"]
        I1["format: 1<br/>dtype: F32<br/>total_bytes<br/>source_sha256<br/>weights_sha256"]
        I2["tensors:<br/>name → shape, offset, length"]
    end
    subgraph BIN["weights.bin (data)"]
        B1["embeddings.* (5 tensors)"] --> B2["encoder.layer.0.* (16 tensors)"] --> B3["..."] --> B4["encoder.layer.5.* (16 tensors)"]
    end
    I2 -- "offset + length" --> BIN
```

- Every tensor is stored as little-endian 32-bit floats, row-major, in
  forward-pass order.
- Linear weights keep the PyTorch layout `[out_features, in_features]`, so a
  layer computes `y = x · Wᵀ + b`.
- Files are written as `*.tmp` and renamed at the end, so an interrupted run
  never leaves a half-written `weights.bin` next to a valid index.

### Tensors kept (101)

| Group | Tensors | Shapes |
|---|---|---|
| Embeddings | word, position, token type, LayerNorm weight/bias | `[30522, 384]`, `[512, 384]`, `[2, 384]`, `[384]` ×2 |
| Per layer ×6 | Q, K, V weight/bias | `[384, 384]`, `[384]` |
| | attention output dense + LayerNorm | `[384, 384]`, `[384]` ×3 |
| | intermediate dense | `[1536, 384]`, `[1536]` |
| | output dense + LayerNorm | `[384, 1536]`, `[384]` ×3 |

Total: **22,565,376 parameters**. That is the checkpoint's 22,713,216 minus the
unused 147,840-parameter pooler.

## Components

| File | Responsibility |
|---|---|
| `src/Model/Safetensors/DType.php` | Safetensors element types and their sizes |
| `src/Model/Safetensors/TensorInfo.php` | Name, dtype, shape and offsets of one tensor |
| `src/Model/Safetensors/FloatCodec.php` | Decodes F32 / F64 / F16 / BF16 bytes; re-encodes as F32 |
| `src/Model/Safetensors/SafetensorsReader.php` | Opens, validates and reads safetensors files (whole or streamed) |
| `src/Model/ModelConfig.php` | Architecture settings; list of the 101 expected tensors and shapes |
| `src/Model/WeightConverter.php` | Validates, converts and writes `weights.bin` + `weights.php` |
| `src/Model/ModelLoader.php` | Runtime access: `floats()`, `rows()`, `row()`, `shape()`, `config()` |
| `tools/download-model.php` | Downloads the original files from Hugging Face |
| `tools/convert-weights.php` | Command-line wrapper around `WeightConverter` |
| `tests/run.php`, `tests/TestCase.php` | Dependency-free test runner and assertions |

## Usage

```bash
composer download-model     # fetch the original files (~91 MB)
composer convert-weights    # convert to models/all-minilm-l6-v2/
composer test               # run the test suite
```

```php
use MinilmPhp\Model\ModelLoader;

$model = ModelLoader::load(__DIR__ . '/models/all-minilm-l6-v2');

$config = $model->config();                 // hiddenSize 384, numLayers 6, ...
$wq     = $model->floats('encoder.layer.0.attention.self.query.weight'); // 147,456 floats
$shape  = $model->shape('encoder.layer.0.intermediate.dense.weight');    // [1536, 384]

// Embedding lookup: decodes only these 3 rows, not the whole 30,522-row table.
$vectors = $model->rows('embeddings.word_embeddings.weight', [101, 7592, 102]);
```

## Verification

| Test file | What it covers |
|---|---|
| `SafetensorsReaderTest` | Header parsing, metadata, all float dtypes, streaming, F16 special values (±∞, NaN, subnormals), 7 kinds of corrupt file |
| `WeightConverterTest` | Full round trip on a small synthetic BERT with mixed F32/F16/BF16 and a `bert.` prefix; unused tensors dropped; missing and transposed tensors reported; missing source files; truncated `weights.bin` detected |
| `RealModelTest` | Real model: architecture (384 / 6 / 12 / 1536 / 256), parameter count, **every tensor bit-exact** against `model.safetensors`, memory budget |

```
OK: 15 passed, 0 failed, 0 skipped, 245 assertions (2.49s, peak 314.4 MB)
```

## Loading weights for inference

The on-disk format has not changed. Existing `weights.bin` and `weights.php`
files work without reconversion. For supported projections, `ModelLoader`
decodes float32 values in pairs and groups complete rows into blocks at
48-output boundaries. This keeps PHP arrays smaller without quantizing the
weights. Word embeddings still come from individual reads. Forked CLI workers
reopen the file so their seeks cannot interfere with one another.

## Original array measurements

The figures below describe loading plain PHP arrays, not the optimized
encoder. See [Stage 04](Stage04.md#measurements) for current load time and memory.

| Metric | Value |
|---|---|
| Conversion time | ~0.9 s |
| `weights.bin` size | 86.1 MB (90,261,504 bytes) |
| Time to load all encoder weights into PHP arrays | ~0.7 s |
| Memory for encoder weights (word embeddings excluded) | ~293 MB |
| Memory saved by reading embedding rows on demand | ~330 MB |

## Findings and decisions

1. **Weights in PHP arrays take more memory than estimated.** Each float uses a
   16-byte slot, and PHP rounds array storage up to a power of two. Every weight
   matrix in this model is an unlucky size (1536 × 384 = 589,824 values get room
   for 1,048,576), so the encoder weights take ~293 MB instead of the ideal
   ~173 MB. `SplFixedArray` measures exactly 16 bytes per value but is slower to
   access. **This is the main design choice for Stage 03**, to be settled by
   benchmarking both.
2. **The word-embedding table is never loaded whole.** It holds half of the
   model's parameters, but each sentence only needs a few dozen of its rows.
   `rows()` seeks straight to them.
3. **No external test framework.** PHPUnit needs `ext-dom`, which is not
   installed on the development machine, so a small built-in runner is used
   instead. The package needs nothing beyond Composer's autoloader.
4. **The converted index is PHP, not JSON.** `weights.php` returns an array,
   so OPcache keeps it in shared memory between requests.

## Next: Stage 02

WordPiece tokenizer:

- clean the text, lowercase it and strip accents (Unicode NFD)
- split on punctuation and around CJK characters
- greedy longest-match WordPiece with `##` continuation pieces and `[UNK]`
- add `[CLS]` / `[SEP]` and truncate to 256 tokens
- check token ids against the reference `tokenizer.json`
