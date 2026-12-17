<?php

declare(strict_types=1);

namespace MinilmPhp\Model;

use InvalidArgumentException;
use MinilmPhp\Tensor\Matrix;
use MinilmPhp\Tensor\ProjectionBlocks;
use RuntimeException;

/**
 * Reads model weights produced by WeightConverter.
 *
 * The index (weights.php) is loaded on construction; tensor data in
 * weights.bin is read only when asked for. Tensors are returned as flat,
 * zero-indexed, row-major lists of floats: for a [rows, cols] tensor, element
 * (r, c) is at index r * cols + c.
 *
 * Memory: PHP stores each float in a 16-byte slot, and array capacity is
 * rounded up to a power of two, so a decoded tensor takes up to ~7x its F32
 * size on disk. Large lookup tables, above all the 30,522 x 384 word-embedding
 * table (~330 MB if fully decoded), should therefore be read with rows(), which
 * decodes only the rows needed for the current tokens.
 *
 * Example:
 *
 *   $model = ModelLoader::load('models/all-minilm-l6-v2');
 *   $wq    = $model->floats('encoder.layer.0.attention.self.query.weight'); // 147,456 floats
 *   $emb   = $model->rows('embeddings.word_embeddings.weight', [101, 7592, 102]);
 */
final class ModelLoader
{
    /** @var resource Open read-only handle to weights.bin. */
    private $handle;

    /**
     * Use load() to construct.
     *
     * @param string   $directory Converted model directory.
     * @param resource $handle    Open handle to weights.bin (ownership is transferred).
     * @param array<string, array{shape: list<int>, offset: int, length: int}> $tensors Index from weights.php.
     * @param ModelConfig $config Architecture parsed from config.json.
     */
    private function __construct(
        private readonly string $directory,
        $handle,
        private readonly array $tensors,
        private readonly ModelConfig $config,
    ) {
        $this->handle = $handle;
    }

    /**
     * Open a converted model directory.
     *
     * Always checks the format version and that weights.bin has the size the
     * index expects (catches truncated or stale files cheaply).
     *
     * @param string $directory      Directory written by WeightConverter.
     * @param bool   $verifyChecksum Also SHA-256 the whole weights.bin against the index (reads ~90 MB).
     *
     * @return self Loader ready to read tensors.
     *
     * @throws InvalidArgumentException If the directory holds no converted model.
     * @throws RuntimeException         If the files are from another format version, truncated or corrupt.
     */
    public static function load(string $directory, bool $verifyChecksum = false): self
    {
        $directory = rtrim($directory, '/');
        $indexPath = "{$directory}/weights.php";
        $binPath = "{$directory}/weights.bin";
        if (!is_file($indexPath) || !is_file($binPath)) {
            throw new InvalidArgumentException(
                "No converted model in {$directory}; run tools/convert-weights.php first"
            );
        }

        // weights.php is plain PHP returning an array, so OPcache caches it.
        $manifest = require $indexPath;
        if (!is_array($manifest) || ($manifest['format'] ?? null) !== WeightConverter::FORMAT_VERSION) {
            throw new RuntimeException("Unsupported weights format in {$indexPath}");
        }
        if (filesize($binPath) !== $manifest['total_bytes']) {
            throw new RuntimeException("weights.bin size does not match index (truncated or stale file?)");
        }
        if ($verifyChecksum && hash_file('sha256', $binPath) !== $manifest['weights_sha256']) {
            throw new RuntimeException('weights.bin checksum mismatch');
        }

        $handle = fopen($binPath, 'rb');
        if ($handle === false) {
            throw new RuntimeException("Cannot open {$binPath}");
        }

        return new self($directory, $handle, $manifest['tensors'], ModelConfig::fromDirectory($directory));
    }

    /**
     * Release the weights.bin handle.
     */
    public function __destruct()
    {
        if (is_resource($this->handle)) {
            fclose($this->handle);
        }
    }

    /** @internal Forked processes must not share a seek offset for lazy lookups. */
    public function reopenAfterFork(): void
    {
        $handle = fopen($this->directory . '/weights.bin', 'rb');
        if (!$handle) {
            throw new RuntimeException('Cannot reopen weights.bin');
        }
        fclose($this->handle);
        $this->handle = $handle;
    }

    /**
     * Architecture hyper-parameters from the copied config.json.
     *
     * @return ModelConfig Model hyper-parameters.
     */
    public function config(): ModelConfig
    {
        return $this->config;
    }

    /**
     * The converted model directory (also holds vocab.txt and the tokenizer files).
     *
     * @return string Directory path, without trailing slash.
     */
    public function directory(): string
    {
        return $this->directory;
    }

    /**
     * All tensor names, in storage (forward-pass) order.
     *
     * @return list<string> Tensor names.
     */
    public function names(): array
    {
        return array_keys($this->tensors);
    }

    /**
     * Whether a tensor with this name exists.
     *
     * @param string $name Tensor name, e.g. "embeddings.LayerNorm.weight".
     *
     * @return bool True if the tensor is in the index.
     */
    public function has(string $name): bool
    {
        return isset($this->tensors[$name]);
    }

    /**
     * Shape of a tensor, e.g. [1536, 384].
     *
     * @param string $name Tensor name.
     *
     * @return list<int> Dimensions, outermost first.
     *
     * @throws InvalidArgumentException If the tensor does not exist.
     */
    public function shape(string $name): array
    {
        return $this->entry($name)['shape'];
    }

    /**
     * Decode a whole tensor as a flat row-major list.
     *
     * @param string $name Tensor name, e.g. "encoder.layer.0.attention.self.query.weight".
     *
     * @return list<float> All elements, row-major.
     *
     * @throws InvalidArgumentException If the tensor does not exist.
     * @throws RuntimeException         On I/O errors.
     */
    public function floats(string $name): array
    {
        $entry = $this->entry($name);

        return $this->decode($entry['offset'], $entry['length']);
    }

    /**
     * Decode a 2-D tensor as a Matrix, e.g. a Linear weight [out_features, in_features].
     *
     * @param string $name 2-D tensor name, e.g. "encoder.layer.0.intermediate.dense.weight".
     *
     * @return Matrix The tensor, one Matrix row per tensor row.
     *
     * @throws InvalidArgumentException If the tensor is missing or not 2-D.
     * @throws RuntimeException         On I/O errors.
     */
    public function matrix(string $name): Matrix
    {
        $shape = $this->shape($name);
        if (count($shape) !== 2) {
            throw new InvalidArgumentException("{$name} is not a 2-D tensor");
        }

        [$rows, $cols] = $shape;
        $entry = $this->entry($name);
        if ($rows <= 0 || $cols <= 0 || $entry['length'] !== $rows * $cols * 4) {
            return Matrix::fromFlat($this->floats($name), $rows, $cols);
        }

        // Unpack directly into rows. A tensor-sized flat array would have to
        // be reindexed and then copied again by array_chunk().
        $bytes = $this->readBytes($entry['offset'], $entry['length']);
        $format = 'g' . $cols;
        $data = [];
        for ($i = 0; $i < $rows; ++$i) {
            $data[] = array_values(unpack($format, $bytes, $i * $cols * 4));
        }

        return new Matrix($data, $rows, $cols);
    }

    /**
     * @internal Decode an encoder projection into 48 parallel streams.
     *
     * Physical row s holds logical rows s, s+48, s+96, ... . Both dense
     * tile widths divide 48, so all weights in a tile share one offset.
     * The ordinary matrix() API always returns the original logical shape.
     */
    public function projection(string $name): Matrix
    {
        $entry = $this->projectionEntry($name);
        [$rows, $cols] = $entry['shape'];

        return $this->projectionBlock($entry['offset'], intdiv($rows, 48), $cols);
    }

    /** @internal Split long projection streams only at 48-output boundaries. */
    public function projectionBlocks(string $name): ProjectionBlocks
    {
        $entry = $this->projectionEntry($name);
        [$rows, $cols] = $entry['shape'];
        $offset = $entry['offset'];
        $parts = [];
        $remaining = intdiv($rows, 48);
        while ($remaining > 0) {
            // Keep complete rows under packed-array capacity steps. For
            // 12,288 floats this gives 21+10+1 rows of 384 or 5+2+1 of 1536.
            $limit = $remaining * $cols > 8192 ? 8192 : 4096;
            $size = min($remaining, max(1, intdiv($limit, $cols)));
            $parts[] = $this->projectionBlock($offset, $size, $cols);
            $offset += $size * 48 * $cols * 4;
            $remaining -= $size;
        }

        return new ProjectionBlocks($parts, $cols);
    }

    /** @return array{shape: list<int>, offset: int, length: int} */
    private function projectionEntry(string $name): array
    {
        $entry = $this->entry($name);
        $shape = $entry['shape'];
        if (count($shape) !== 2 || $shape[0] < 48 || $shape[0] % 48 !== 0 || $shape[1] <= 0
            || $entry['length'] !== $shape[0] * $shape[1] * 4) {
            throw new InvalidArgumentException("Invalid projection shape or size for {$name}");
        }

        return $entry;
    }

    private function projectionBlock(int $offset, int $segments, int $cols): Matrix
    {
        $rowBytes = $cols * 4;
        $bytes = $this->readBytes($offset, 48 * $segments * $rowBytes);
        // Don't autoload the dense kernels at model load. The pair loop pays
        // off only with the IR JIT. P requires a 64-bit PHP integer.
        $pairs = PHP_INT_SIZE === 8 && PHP_VERSION_ID >= 80400 && ($segments * $cols) % 2 === 0
            && function_exists('opcache_get_status') && !ini_get('opcache.restrict_api')
            && (opcache_get_status(false)['jit']['on'] ?? false);
        $streams = [];
        if ($pairs) {
            for ($s = 0; $s < 48; ++$s) {
                $stream = '';
                for ($i = $s * $rowBytes; $i < strlen($bytes); $i += 48 * $rowBytes) {
                    $stream .= substr($bytes, $i, $rowBytes);
                }
                $streams[] = self::decodePairs($stream);
            }
        } else {
            // In the interpreter, unpack rows at byte offsets and let
            // array_merge reindex their one-based keys in a single pass.
            $format = (pack('f', 1.0) === pack('g', 1.0) ? 'f' : 'g') . $cols;
            for ($s = 0; $s < 48; ++$s) {
                $pieces = [];
                for ($i = $s * $rowBytes; $i < strlen($bytes); $i += 48 * $rowBytes) {
                    $pieces[] = unpack($format, $bytes, $i);
                }
                $streams[] = array_merge(...$pieces);
            }
        }

        return new Matrix($streams, 48, $segments * $cols);
    }

    /**
     * Unpack one little-endian integer per two F32s. For a normal F32,
     * the 24-bit significand times a signed power of two is exact in a
     * PHP double. Delegate the whole stream to g for zeros, subnormals,
     * infinities and NaNs. Never retain the intermediate integers.
     *
     * @return list<float>
     */
    private static function decodePairs(string $bytes): array
    {
        static $scale = null;
        if ($scale === null) {
            // Index by sign and biased exponent. Remove the bias of 127
            // and account for the 23 fraction bits in the integer below.
            $scale = [];
            for ($i = 0; $i < 512; ++$i) {
                $scale[] = ($i < 256 ? 1.0 : -1.0) * 2.0 ** (($i & 255) - 150);
            }
        }
        $data = [];
        foreach (\unpack('P*', $bytes) as $pair) {
            $lo = ($pair >> 23) & 511;
            $hi = ($pair >> 55) & 511;
            if (($lo & 255) === 0 || ($hi & 255) === 0 || ($lo & 255) === 255 || ($hi & 255) === 255) {
                return array_values(unpack('g*', $bytes));
            }
            $data[] = (($pair & 0x7fffff) | 0x800000) * $scale[$lo];
            $data[] = ((($pair >> 32) & 0x7fffff) | 0x800000) * $scale[$hi];
        }

        return $data;
    }

    /**
     * Decode a 1-D tensor, e.g. a bias or LayerNorm parameter.
     *
     * @param string $name 1-D tensor name, e.g. "encoder.layer.0.output.dense.bias".
     *
     * @return list<float> The values.
     *
     * @throws InvalidArgumentException If the tensor is missing or not 1-D.
     * @throws RuntimeException         On I/O errors.
     */
    public function vector(string $name): array
    {
        if (count($this->shape($name)) !== 1) {
            throw new InvalidArgumentException("{$name} is not a 1-D tensor");
        }

        return $this->floats($name);
    }

    /**
     * Selected rows of a 2-D tensor as a Matrix: an embedding lookup.
     *
     * @param string    $name 2-D tensor name, e.g. "embeddings.word_embeddings.weight".
     * @param list<int> $ids  Row indices (token ids, positions, ...).
     *
     * @return Matrix Shape [count($ids), columns], rows in the order given.
     *
     * @throws InvalidArgumentException If the tensor is missing, not 2-D, or an id is out of range.
     * @throws RuntimeException         On I/O errors.
     */
    public function rowsMatrix(string $name, array $ids): Matrix
    {
        return new Matrix($this->rows($name, $ids), count($ids), $this->shape($name)[1]);
    }

    /**
     * Decode selected rows of a 2-D tensor: an embedding lookup.
     *
     * Each row is read with one seek + read, so cost is proportional to
     * count($ids), not to the table size. Duplicate ids are allowed.
     *
     * @param string    $name 2-D tensor name, e.g. "embeddings.word_embeddings.weight".
     * @param list<int> $ids  Row indices (token ids, positions, ...).
     *
     * @return list<list<float>> One row per id, in the order given.
     *
     * @throws InvalidArgumentException If the tensor is missing, not 2-D, or an id is out of range.
     * @throws RuntimeException         On I/O errors.
     */
    public function rows(string $name, array $ids): array
    {
        $entry = $this->entry($name);
        if (count($entry['shape']) !== 2) {
            throw new InvalidArgumentException("{$name} is not a 2-D tensor");
        }
        [$numRows, $width] = $entry['shape'];
        $rowBytes = $width * 4; // F32

        $out = [];
        foreach ($ids as $id) {
            if ($id < 0 || $id >= $numRows) {
                throw new InvalidArgumentException("Row {$id} out of range for {$name} ({$numRows} rows)");
            }
            $out[] = $this->decode($entry['offset'] + $id * $rowBytes, $rowBytes);
        }

        return $out;
    }

    /**
     * Decode a single row of a 2-D tensor. Shorthand for rows($name, [$id])[0].
     *
     * @param string $name 2-D tensor name.
     * @param int    $id   Row index.
     *
     * @return list<float> The row's values.
     *
     * @throws InvalidArgumentException If the tensor is missing, not 2-D, or $id is out of range.
     */
    public function row(string $name, int $id): array
    {
        return $this->rows($name, [$id])[0];
    }

    /**
     * Index entry for a tensor.
     *
     * @param string $name Tensor name.
     *
     * @return array{shape: list<int>, offset: int, length: int} Shape plus byte offset and length in weights.bin.
     *
     * @throws InvalidArgumentException If the tensor does not exist.
     */
    private function entry(string $name): array
    {
        return $this->tensors[$name] ?? throw new InvalidArgumentException("Tensor not found: {$name}");
    }

    /**
     * Read $length bytes at absolute $offset in weights.bin and decode them as F32.
     *
     * @param int $offset Absolute byte offset in weights.bin.
     * @param int $length Number of bytes to read; a multiple of 4.
     *
     * @return list<float> Decoded values.
     *
     * @throws RuntimeException On seek/read errors.
     */
    private function decode(int $offset, int $length): array
    {
        // 'g*' = little-endian F32; unpack() keys start at 1.
        return array_values(unpack('g*', $this->readBytes($offset, $length)));
    }

    private function readBytes(int $offset, int $length): string
    {
        if ($length === 0) {
            return '';
        }
        if (fseek($this->handle, $offset) !== 0) {
            throw new RuntimeException('Seek failed in weights.bin');
        }

        // fread() may return short reads; loop until the buffer is complete.
        $bytes = '';
        while (strlen($bytes) < $length) {
            $chunk = fread($this->handle, $length - strlen($bytes));
            if ($chunk === false || $chunk === '') {
                throw new RuntimeException('Unexpected end of weights.bin');
            }
            $bytes .= $chunk;
        }

        return $bytes;
    }
}
