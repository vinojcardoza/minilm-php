# MiniLM-PHP

Sentence embeddings with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
in **pure PHP**: no Python, no ONNX, no native extensions, no external API.

```php
$model = MiniLM::load(__DIR__ . '/models/all-minilm-l6-v2');
$vector = $model->embed('The weather is lovely today.');   // 384 floats
```

It produces the same embeddings as the original sentence-transformers model:
all 25 published reference similarities are reproduced to 4 decimals
([accuracy report](docs/Stage06.md)).

## Requirements

- PHP ≥ 8.2 with `ext-intl` and `ext-mbstring` (both standard)
- Start with `memory_limit=512M` for inference. Large corpora need more memory.
- Recommended: OPcache tracing JIT. Disable Xdebug when measuring performance.

## Installation

```bash
composer require vinojcardoza/minilm-php
vendor/bin/minilm-download-model    # original files from Hugging Face (~91 MB)
vendor/bin/minilm-convert-weights   # → models/all-minilm-l6-v2/ (PHP weight format)
```

The model files are not part of the package. Both commands write to
`models/` under the current directory; pass paths to choose another place:

```bash
vendor/bin/minilm-download-model storage/minilm-source
vendor/bin/minilm-convert-weights storage/minilm-source storage/minilm
```

## Working on this repository

```bash
composer install
composer download-model      # original files from Hugging Face (~91 MB)
composer convert-weights     # → models/all-minilm-l6-v2/ (PHP weight format)
```

## Usage

```php
use MinilmPhp\Model\MiniLM;
use MinilmPhp\Tasks\Embeddings;
use MinilmPhp\Tasks\Similarity;

$model = MiniLM::load(__DIR__ . '/models/all-minilm-l6-v2');   // Load once and reuse.

// Embeddings (unit-length, 384 dimensions)
$embeddings = new Embeddings($model);                        // Caches up to 1,000 texts.
$v = $embeddings->embed('The weather is lovely today.');
$blob = Embeddings::toBinary($v);                            // 1,536 bytes for storage
$v = Embeddings::fromBinary($blob);

// Similarity and semantic search
$similarity = new Similarity($embeddings);
$similarity->compare('The weather is lovely today.', "It's so sunny outside!");   // 0.666
$similarity->rank('A man is eating pasta.', $documents, topK: 3);
// [['index' => …, 'text' => …, 'score' => 0.7035], …]
```

## Stream embeddings

Run from the directory containing `models/all-minilm-l6-v2`. In a source checkout,
replace `vendor/bin/minilm-embed` with `bin/minilm-embed`.

```bash
printf 'First sentence\nSecond sentence\n' | php -d memory_limit=512M vendor/bin/minilm-embed
```

The command writes one JSON vector per line in input order. For bulk jobs,
see [input formats and parallel workers](docs/Stage05.md#streaming-embeddings).

## Enabling JIT

```ini
; php.ini
opcache.enable=1
opcache.enable_cli=1
opcache.jit=tracing
opcache.jit_buffer_size=128M
memory_limit=512M
```

## Performance

On an Apple M4 with PHP 8.4.28 and tracing JIT, `composer accuracy` loaded
the model in 0.15 s and reported 207 MiB of PHP memory after loading.

| Text length | One embedding, best of three after warmup |
|---|---:|
| 5 tokens | 17 ms |
| 20 tokens | 44 ms |
| 56 tokens | 126 ms |

See [Stage 06](docs/Stage06.md#performance-summary) for comparisons with the original version.

Good for indexing, background jobs and moderate request volumes. For
high-throughput serving, a native runtime will be much faster.

## How it works

```mermaid
flowchart LR
    T["text"] --> TOK["WordPiece tokenizer"]
    TOK --> EMB["embeddings"]
    EMB --> L["6 × transformer layer<br/>(12-head attention, GELU FFN)"]
    L --> P["mean pooling"]
    P --> N["L2 normalise"]
    N --> V["384-dim vector"]
```

## Stages

The model was built in six stages, each with its own document.

### 1. Safetensors reader and PHP weight format ([docs/Stage01.md](docs/Stage01.md))

Reads Hugging Face's `model.safetensors` directly in PHP and converts the 101
encoder tensors into one compact float32 file (`weights.bin`, 86 MB). An index
(`weights.php`) records where each tensor starts. The converter checks every
tensor's shape against `config.json`, and the converted weights are
bit-identical to the original. The 30,522-row word-embedding table is never
loaded whole; only the rows for the current tokens are read.

### 2. WordPiece tokenizer ([docs/Stage02.md](docs/Stage02.md))

A PHP copy of the Hugging Face tokenizer this model uses. It cleans the text,
strips accents and lowercases it, splits words and punctuation, and breaks
words into vocabulary pieces (`unaffable` → `una ##ffa ##ble`). It then adds
`[CLS]`/`[SEP]` and truncates to 256 tokens. It handles Unicode edge cases
such as Greek sigma, zero-width characters and CJK text, and processes about
1.2 million tokens per second.

### 3. Tensor operations ([docs/Stage03.md](docs/Stage03.md))

The maths toolkit: matrix multiplication, softmax, LayerNorm, GELU and the
reshaping needed for attention heads. Generated kernels handle common projection shapes.
Other shapes use the general matrix operations. PHP has no `erf()`, so the exact GELU uses a
custom one, accurate to 3e-15.

### 4. Six transformer encoder layers ([docs/Stage04.md](docs/Stage04.md))

These operations assembled into the full BERT encoder: embeddings followed
by six layers of 12-head self-attention and a feed-forward block, each with a
residual connection and LayerNorm. The classes map one-to-one onto Hugging
Face's `BertModel`, support attention masks for padding, and can return the
output of every layer for debugging.

### 5. Mean pooling and the public API ([docs/Stage05.md](docs/Stage05.md))

Averages the token vectors into one sentence vector and scales it to unit
length, as sentence-transformers does. Then wraps everything in a small API:
`MiniLM` (text → vector), `Embeddings` (cache, 1,536-byte storage format) and
`Similarity` (compare, rank, semantic search).

### 6. Accuracy benchmarking ([docs/Stage06.md](docs/Stage06.md))

Compares the PHP output with the original Python model. All 25 published
reference similarities are reproduced to 4 decimals, with errors no larger
than the rounding of the published values. A per-dimension comparison against
reference vectors is ready, using a development-only script that needs Python.

## Development

```bash
composer test               # test suite (with JIT)
composer accuracy           # accuracy + performance report
composer encode -- "text"   # inspect tokens, hidden states and embedding
composer benchmark          # time each tensor operation
```

Optional reference data (development only, needs Python once):

```bash
pip install sentence-transformers
composer reference-embeddings   # per-dimension reference vectors
composer tokenizer-fixtures     # reference token ids
```

## License

Apache-2.0. The all-MiniLM-L6-v2 model weights are also Apache-2.0.
