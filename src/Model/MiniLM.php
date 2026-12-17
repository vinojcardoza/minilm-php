<?php

declare(strict_types=1);

namespace MinilmPhp\Model;

use InvalidArgumentException;
use MinilmPhp\Layers\Encoder;
use MinilmPhp\Pooling\MeanPooling;
use MinilmPhp\Pooling\Normalize;
use MinilmPhp\Tokenizer\Tokenizer;

/**
 * The complete all-MiniLM-L6-v2 sentence-embedding model: text in, 384 floats out.
 *
 *   text ─▶ Tokenizer ─▶ Encoder (embeddings + 6 layers) ─▶ MeanPooling ─▶ Normalize ─▶ vector
 *
 * This reproduces sentence-transformers' SentenceTransformer.encode() for
 * this model: modules.json chains Transformer → Pooling (mean) → Normalize.
 *
 * Example:
 *
 *   $model = MiniLM::load(__DIR__ . '/models/all-minilm-l6-v2');   // ~220 MB on 64-bit PHP; reuse it
 *   $vector = $model->embed('The weather is lovely today.');      // list of 384 floats, length 1
 */
final class MiniLM
{
    /**
     * @param Tokenizer   $tokenizer Text → token ids.
     * @param Encoder     $encoder   Token ids → token vectors.
     * @param MeanPooling $pooling   Token vectors → sentence vector.
     * @param Normalize|null $normalize Unit-length scaling, or null if the model has no Normalize module.
     */
    public function __construct(
        private readonly Tokenizer $tokenizer,
        private readonly Encoder $encoder,
        private readonly MeanPooling $pooling = new MeanPooling(),
        private readonly ?Normalize $normalize = new Normalize(),
    ) {
    }

    /**
     * Load a converted model directory (see tools/convert-weights.php).
     *
     * Reads the weights, the tokenizer files, the pooling configuration and
     * modules.json (to decide whether embeddings are normalised).
     *
     * @param string $directory Converted model directory, e.g. "models/all-minilm-l6-v2".
     *
     * @return self The ready-to-use model.
     *
     * @throws InvalidArgumentException If files are missing or the pooling mode is not mean pooling.
     * @throws \RuntimeException        If the weights are corrupt or from another format version.
     */
    public static function load(string $directory): self
    {
        $directory = rtrim($directory, '/');
        $pooling = self::readJson("{$directory}/pooling_config.json");
        MeanPooling::assertSupported($pooling);

        // Normalise unless modules.json exists and lists no Normalize module.
        $modules = self::readJson("{$directory}/modules.json");
        $types = array_column($modules, 'type');
        $normalize = $types === [] || in_array('sentence_transformers.models.Normalize', $types, true);

        return new self(
            Tokenizer::fromDirectory($directory),
            Encoder::fromLoader(ModelLoader::load($directory)),
            new MeanPooling(),
            $normalize ? new Normalize() : null,
        );
    }

    /**
     * Embed one text.
     *
     * Texts longer than maxLength() tokens are truncated, as in sentence-transformers.
     *
     * @param string $text Any UTF-8 text; empty text is allowed.
     *
     * @return list<float> Sentence embedding of dimensions() floats; unit length if normalised.
     */
    public function embed(string $text): array
    {
        $encoding = $this->tokenizer->encode($text);
        $vector = $this->pooling->pool($this->encoder->encode($encoding));

        return $this->normalize?->apply($vector) ?? $vector;
    }

    /**
     * Embed several texts.
     *
     * Each text runs at its own length (no padding work), so the results are
     * identical to calling embed() one by one.
     *
     * @param list<string> $texts Texts to embed.
     *
     * @return list<list<float>> One embedding per text, in the same order.
     */
    public function embedMany(array $texts): array
    {
        return array_map($this->embed(...), array_values($texts));
    }

    /**
     * Length of the embedding vectors (384).
     *
     * @return int Number of dimensions.
     */
    public function dimensions(): int
    {
        return $this->encoder->config->hiddenSize;
    }

    /**
     * Maximum tokens per text, [CLS] and [SEP] included (256); longer input is truncated.
     *
     * @return int Maximum sequence length.
     */
    public function maxLength(): int
    {
        return $this->tokenizer->maxLength();
    }

    /**
     * Whether embeddings are scaled to unit length.
     *
     * @return bool True for all-MiniLM-L6-v2.
     */
    public function normalizes(): bool
    {
        return $this->normalize !== null;
    }

    /**
     * The tokenizer, e.g. to count tokens or check truncation.
     *
     * @return Tokenizer The tokenizer.
     */
    public function tokenizer(): Tokenizer
    {
        return $this->tokenizer;
    }

    /**
     * The encoder, e.g. for token-level vectors or hidden states.
     *
     * @return Encoder The encoder.
     */
    public function encoder(): Encoder
    {
        return $this->encoder;
    }

    /**
     * Decode a JSON file; a missing file yields [].
     *
     * @param string $path Path to the JSON file.
     *
     * @return array<mixed> Decoded value.
     *
     * @throws \JsonException On invalid JSON.
     */
    private static function readJson(string $path): array
    {
        if (!is_file($path)) {
            return [];
        }
        $data = json_decode((string) file_get_contents($path), true, 512, JSON_THROW_ON_ERROR);

        return is_array($data) ? $data : [];
    }
}
