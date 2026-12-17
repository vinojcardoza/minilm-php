<?php

declare(strict_types=1);

namespace MinilmPhp\Layers;

use InvalidArgumentException;
use MinilmPhp\Model\ModelLoader;
use MinilmPhp\Tensor\Matrix;
use MinilmPhp\Tensor\Operations;

/**
 * BERT input embeddings: turns token ids into the first hidden states.
 *
 *   h₀[i] = LayerNorm( word[id_i] + position[i] + token_type[type_i] )
 *
 * - word:       30,522 × 384 table, one row per vocabulary entry
 * - position:   512 × 384 table, one row per position 0…511 (absolute positions)
 * - token type: 2 × 384 table, segment A/B (always 0 for single sentences)
 *
 * The word table (~330 MB as PHP arrays) is never loaded whole: each call
 * reads only the rows of the tokens present from weights.bin. The position
 * table grows to the longest sequence seen. Token types are loaded once.
 */
final class Embedding
{
    private const WORD = 'embeddings.word_embeddings.weight';
    private const POSITION = 'embeddings.position_embeddings.weight';

    private int $maxPositions;

    /** @internal */
    public function reopenAfterFork(): void
    {
        $this->model->reopenAfterFork();
    }

    /**
     * @param ModelLoader $model           Converted weights, used for word-row lookups.
     * @param Matrix      $positions       Position table, shape [max_positions, hidden].
     * @param Matrix      $tokenTypes      Token-type table, shape [type_vocab_size, hidden].
     * @param LayerNorm   $layerNorm       Final normalisation.
     */
    public function __construct(
        private readonly ModelLoader $model,
        private Matrix $positions,
        private readonly Matrix $tokenTypes,
        private readonly LayerNorm $layerNorm,
    ) {
        $this->maxPositions = $positions->rows;
    }

    /**
     * Build from the converted model.
     *
     * @param ModelLoader $model Converted weights.
     *
     * @return self The embedding layer.
     */
    public static function fromLoader(ModelLoader $model): self
    {
        $embedding = new self(
            $model,
            $model->rowsMatrix(self::POSITION, []),
            $model->matrix('embeddings.token_type_embeddings.weight'),
            LayerNorm::fromLoader($model, 'embeddings.LayerNorm'),
        );
        $embedding->maxPositions = $model->shape(self::POSITION)[0];

        return $embedding;
    }

    /**
     * Embed a token sequence.
     *
     * @param list<int> $ids     Token ids, e.g. Encoding::$ids.
     * @param list<int> $typeIds Segment ids, same length (all 0 for one sentence).
     *
     * @return Matrix Hidden states h₀, shape [count($ids), hidden].
     *
     * @throws InvalidArgumentException If the lengths differ, the sequence is longer than
     *                                  the position table, or an id is out of range.
     */
    public function forward(array $ids, array $typeIds): Matrix
    {
        $n = count($ids);
        if (count($typeIds) !== $n) {
            throw new InvalidArgumentException('Embedding: ids and typeIds must have the same length');
        }
        if ($n > $this->maxPositions) {
            throw new InvalidArgumentException("Embedding: {$n} tokens exceed the {$this->maxPositions} position embeddings");
        }

        $words = $this->model->rowsMatrix(self::WORD, $ids);
        // Positions always start at zero. Decode each missing weight row once,
        // without limiting direct encoder calls to the tokenizer's max length.
        if ($n > $this->positions->rows) {
            $extra = $this->model->rows(self::POSITION, range($this->positions->rows, $n - 1));
            $this->positions = new Matrix(array_merge($this->positions->data, $extra), $n, $this->positions->cols);
        }
        $positions = new Matrix(array_slice($this->positions->data, 0, $n), $n, $this->positions->cols);
        $types = new Matrix(array_map($this->tokenTypeRow(...), $typeIds), $n, $this->tokenTypes->cols);

        return $this->layerNorm->forward(Operations::add(Operations::add($words, $positions), $types));
    }

    /**
     * One row of the token-type table.
     *
     * @param int $type Segment id, 0 or 1.
     *
     * @return list<float> The embedding row.
     *
     * @throws InvalidArgumentException If $type is out of range.
     */
    private function tokenTypeRow(int $type): array
    {
        return $this->tokenTypes->data[$type]
            ?? throw new InvalidArgumentException("Embedding: token type {$type} out of range");
    }
}
