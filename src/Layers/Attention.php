<?php

declare(strict_types=1);

namespace MinilmPhp\Layers;

use InvalidArgumentException;
use MinilmPhp\Model\ModelLoader;
use MinilmPhp\Tensor\DenseKernel;
use MinilmPhp\Tensor\Matrix;
use MinilmPhp\Tensor\Operations;

/**
 * Multi-head self-attention block of a BERT layer, with its residual
 * connection and LayerNorm (Hugging Face's BertAttention).
 *
 *   Q, K, V   = x·Wqᵀ + bq,  x·Wkᵀ + bk,  x·Wvᵀ + bv          [N, 384] each
 *   per head h (12 heads of 32 features, columns 32h … 32h+31):
 *     scores  = Q_h · K_hᵀ / √32                              [N, N]
 *     P       = softmax(scores) over keys, padding masked     [N, N]
 *     ctx_h   = P · V_h                                       [N, 32]
 *   context   = concat(ctx_0 … ctx_11)                        [N, 384]
 *   output    = LayerNorm(context·Woᵀ + bo + x)               [N, 384]
 *
 * Every token attends to every other (bidirectional); padded positions
 * are hidden from all queries by the attention mask.
 */
final readonly class Attention
{
    use LinearProjections;

    /**
     * @param Matrix      $query       Query weight [hidden, hidden].
     * @param list<float> $queryBias   Query bias [hidden].
     * @param Matrix      $key         Key weight [hidden, hidden].
     * @param list<float> $keyBias     Key bias [hidden].
     * @param Matrix      $value       Value weight [hidden, hidden].
     * @param list<float> $valueBias   Value bias [hidden].
     * @param Matrix      $output      Output projection weight [hidden, hidden].
     * @param list<float> $outputBias  Output projection bias [hidden].
     * @param LayerNorm   $layerNorm   Normalisation applied to output + residual.
     * @param int         $numHeads    Number of attention heads (12).
     *
     * @throws InvalidArgumentException If the hidden size is not divisible by $numHeads.
     */
    public function __construct(
        private Matrix $query,
        private array $queryBias,
        private Matrix $key,
        private array $keyBias,
        private Matrix $value,
        private array $valueBias,
        private Matrix $output,
        private array $outputBias,
        private LayerNorm $layerNorm,
        private int $numHeads,
    ) {
        if ($numHeads < 1 || $query->rows % $numHeads !== 0) {
            throw new InvalidArgumentException("Attention: hidden size {$query->rows} is not divisible by {$numHeads} heads");
        }
    }

    /**
     * Load the attention block of one encoder layer.
     *
     * @param ModelLoader $model Converted weights.
     * @param int         $layer Layer index, 0 to num_layers − 1.
     *
     * @return self The attention block.
     */
    public static function fromLoader(ModelLoader $model, int $layer): self
    {
        $p = "encoder.layer.{$layer}.attention.";

        $heads = $model->config()->numHeads;
        [$weights, $projections] = self::loadWeights(
            $model, $heads, query: "{$p}self.query", key: "{$p}self.key",
            value: "{$p}self.value", output: "{$p}output.dense",
        );
        $block = new self(
            $weights['query'],
            $model->vector("{$p}self.query.bias"),
            $weights['key'],
            $model->vector("{$p}self.key.bias"),
            $weights['value'],
            $model->vector("{$p}self.value.bias"),
            $weights['output'],
            $model->vector("{$p}output.dense.bias"),
            LayerNorm::fromLoader($model, "{$p}output.LayerNorm"),
            $heads,
        );
        $block->projections = $projections;

        return $block;
    }

    /**
     * Run self-attention, the output projection, the residual connection and LayerNorm.
     *
     * @param Matrix         $x    Hidden states, shape [tokens, hidden].
     * @param list<int>|null $mask Attention mask, one entry per token: 1 = real, 0 = padding
     *                             (never attended to). Null means every token is real.
     *
     * @return Matrix New hidden states, shape [tokens, hidden].
     *
     * @throws InvalidArgumentException If shapes or the mask length do not match.
     */
    public function forward(Matrix $x, ?array $mask = null): Matrix
    {
        $q = $this->linear($x, $this->projections['query'] ?? $this->query, $this->queryBias);
        $k = $this->linear($x, $this->projections['key'] ?? $this->key, $this->keyBias);
        $v = $this->linear($x, $this->projections['value'] ?? $this->value, $this->valueBias);

        $headSize = intdiv($q->cols, $this->numHeads);
        $scale = 1.0 / sqrt($headSize);

        // For long sequences, reusing keys and values across queries pays
        // for extracting each head. Short sequences do better with direct reads.
        $head32 = $headSize === 32 && $k->cols === $q->cols && $v->cols === $q->cols;
        $project = $head32 && $q->rows >= 64 && PHP_VERSION_ID >= 80400 && DenseKernel::jitEnabled();
        $heads = [];
        for ($h = 0; $h < $this->numHeads; $h++) {
            $start = $h * $headSize;
            if ($head32) {
                $columns = [];
                for ($j = $start; $j < $start + 32; ++$j) {
                    $columns[] = array_column($v->data, $j);
                }
                $values = new Matrix($columns, 32, $v->rows);
                $heads[] = $project
                    ? self::projectHead32($q, $k, $values, $start, $scale, $mask)
                    : Operations::matmulTransposed(Operations::softmaxRows(self::scores32($q, $k, $start, $scale), $mask), $values);
                unset($values);
                continue;
            }

            $qh = Operations::sliceColumns($q, $start, $headSize);
            $kh = Operations::sliceColumns($k, $start, $headSize);
            $vh = Operations::sliceColumns($v, $start, $headSize);

            // Scaled dot-product attention; the mask removes padding keys from every row.
            $probs = Operations::softmaxRows(Operations::scale(Operations::matmulTransposed($qh, $kh), $scale), $mask);
            // P · V_h, computed as P · (V_hᵀ)ᵀ to use the A·Bᵀ kernel.
            $heads[] = Operations::matmulTransposed($probs, Operations::transpose($vh));
        }

        $projected = $this->linear(
            Operations::concatColumns($heads), $this->projections['output'] ?? $this->output, $this->outputBias,
        );

        return $this->layerNorm->forward(Operations::add($projected, $x));
    }

    /**
     * Dense projections require a multiple of 16 outputs. Join any remaining
     * keys before softmax so the mask and denominator span the whole sentence.
     */
    private static function projectHead32(Matrix $q, Matrix $k, Matrix $values, int $start, float $scale, ?array $mask): Matrix
    {
        $bulk = $k->rows - $k->rows % 16;
        $queries = Operations::sliceColumns($q, $start, 32);
        $keys = Operations::sliceColumns($k, $start, 32);
        $prefix = $bulk === $k->rows ? $keys : new Matrix(array_slice($keys->data, 0, $bulk), $bulk, 32);
        $scores = DenseKernel::multiply($queries, $prefix, array_fill(0, $bulk, 0.0));
        if ($bulk !== $k->rows) {
            $tail = new Matrix(array_slice($keys->data, $bulk), $k->rows - $bulk, 32);
            $scores = Operations::concatColumns([$scores, self::scores32($queries, $tail, 0, 1.0)]);
        }
        if ($mask !== null) {
            $probs = Operations::softmaxRows(Operations::scale($scores, $scale), $mask);

            return DenseKernel::multiply($probs, $values, array_fill(0, 32, 0.0));
        }

        return DenseKernel::context($scores, $values, $scale);
    }

    /**
     * Read a 32-feature head directly, without copying Q and K or allocating
     * unscaled scores. Accumulate four keys at a time in the original order.
     */
    private static function scores32(Matrix $q, Matrix $k, int $start, float $scale): Matrix
    {
        $out = [];
        $keys = $k->data;
        $limit = $k->rows - $k->rows % 4;
        $end = $start + 32;
        foreach ($q->data as $query) {
            $row = [];
            for ($j = 0; $j < $limit; $j += 4) {
                $w0 = $keys[$j];
                $w1 = $keys[$j + 1];
                $w2 = $keys[$j + 2];
                $w3 = $keys[$j + 3];
                $s0 = $s1 = $s2 = $s3 = 0.0;
                for ($i = $start; $i < $end; $i += 4) {
                    $i1 = $i + 1;
                    $i2 = $i + 2;
                    $i3 = $i + 3;
                    $v0 = $query[$i];
                    $v1 = $query[$i1];
                    $v2 = $query[$i2];
                    $v3 = $query[$i3];
                    $s0 = $s0 + $v0 * $w0[$i] + $v1 * $w0[$i1] + $v2 * $w0[$i2] + $v3 * $w0[$i3];
                    $s1 = $s1 + $v0 * $w1[$i] + $v1 * $w1[$i1] + $v2 * $w1[$i2] + $v3 * $w1[$i3];
                    $s2 = $s2 + $v0 * $w2[$i] + $v1 * $w2[$i1] + $v2 * $w2[$i2] + $v3 * $w2[$i3];
                    $s3 = $s3 + $v0 * $w3[$i] + $v1 * $w3[$i1] + $v2 * $w3[$i2] + $v3 * $w3[$i3];
                }
                $row[] = $s0 * $scale;
                $row[] = $s1 * $scale;
                $row[] = $s2 * $scale;
                $row[] = $s3 * $scale;
            }
            for (; $j < $k->rows; ++$j) {
                $s = 0.0;
                $key = $keys[$j];
                for ($i = $start; $i < $end; ++$i) {
                    $s += $query[$i] * $key[$i];
                }
                $row[] = $s * $scale;
            }
            $out[] = $row;
        }

        return new Matrix($out, $q->rows, $k->rows);
    }
}
