<?php

declare(strict_types=1);

namespace MinilmPhp\Tensor;

use InvalidArgumentException;

/**
 * Matrix operations needed by the BERT encoder.
 *
 * All functions are pure: inputs are never modified and a new Matrix is
 * returned. Shapes are checked up front and mismatches raise
 * InvalidArgumentException, so shape bugs fail loudly instead of producing
 * wrong numbers.
 *
 * Arithmetic is done in PHP floats (IEEE-754 doubles), more precise than the
 * float32 the model was trained in.
 *
 * Performance notes:
 *   - DenseKernel tiles both operands for large projections. The fallback computes 8
 *     output columns per pass over each input row ("register blocking"), so
 *     each input value is loaded once for 8 multiply-adds. This measured
 *     1.5× faster without JIT and 2.4× faster with JIT than a plain dot product.
 *   - Enable OPcache JIT for a further ~6× (see docs/Stage03.md).
 */
final class Operations
{
    /** Output columns computed per pass in matmulTransposed(). */
    private const BLOCK = 8;

    /**
     * Matrix product with the second operand transposed: C = A · Bᵀ (+ bias).
     *
     * C[i][j] = bias[j] + Σₖ A[i][k] · B[j][k]
     *
     * This single kernel covers every multiply in the encoder:
     *   - Linear layer:      x · Wᵀ + b, with W in PyTorch layout [out, in]
     *   - attention scores:  Q · Kᵀ
     *   - attention output:  P · V  =  P · (Vᵀ)ᵀ  (pass transpose(V))
     *
     * Both operands are read row by row, which is PHP's fastest access pattern.
     *
     * @param Matrix           $a    Left operand, shape [n, k].
     * @param Matrix           $b    Right operand, shape [m, k] (used transposed).
     * @param list<float>|null $bias Optional vector of length m added to every output row.
     *
     * @return Matrix Result, shape [n, m].
     *
     * @throws InvalidArgumentException If the inner dimensions or the bias length do not match.
     */
    public static function matmulTransposed(Matrix $a, Matrix $b, ?array $bias = null): Matrix
    {
        if ($a->cols !== $b->cols) {
            throw new InvalidArgumentException(sprintf(
                'matmulTransposed: [%d, %d] · [%d, %d]ᵀ has mismatched inner dimensions',
                $a->rows,
                $a->cols,
                $b->rows,
                $b->cols,
            ));
        }
        $n = $a->rows;
        $m = $b->rows;
        if ($bias !== null && count($bias) !== $m) {
            throw new InvalidArgumentException('matmulTransposed: bias length ' . count($bias) . " does not match {$m} outputs");
        }
        if ($n === 0) {
            return new Matrix([], 0, $m);
        }

        $init = $bias ?? array_fill(0, $m, 0.0);
        // Small attention products don't amortize the large tile setup.
        if ($m >= 16 && $m % 16 === 0 && $a->cols >= 128 && $n >= 2) {
            return DenseKernel::multiply($a, $b, $init);
        }
        // Pre-sized output rows, so the kernel only overwrites existing slots.
        $out = array_fill(0, $n, $init);
        $rowsA = $a->data;
        $rowsB = $b->data;

        // Main kernel: 8 rows of B (= 8 output columns) per pass over each row of A.
        $blocked = $m - $m % self::BLOCK;
        for ($j = 0; $j < $blocked; $j += self::BLOCK) {
            $w0 = $rowsB[$j];
            $w1 = $rowsB[$j + 1];
            $w2 = $rowsB[$j + 2];
            $w3 = $rowsB[$j + 3];
            $w4 = $rowsB[$j + 4];
            $w5 = $rowsB[$j + 5];
            $w6 = $rowsB[$j + 6];
            $w7 = $rowsB[$j + 7];
            $c0 = $init[$j];
            $c1 = $init[$j + 1];
            $c2 = $init[$j + 2];
            $c3 = $init[$j + 3];
            $c4 = $init[$j + 4];
            $c5 = $init[$j + 5];
            $c6 = $init[$j + 6];
            $c7 = $init[$j + 7];

            // The 8 rows of B stay hot in the CPU cache while every row of A streams past.
            foreach ($rowsA as $i => $x) {
                $s0 = $c0;
                $s1 = $c1;
                $s2 = $c2;
                $s3 = $c3;
                $s4 = $c4;
                $s5 = $c5;
                $s6 = $c6;
                $s7 = $c7;
                foreach ($x as $k => $v) {
                    $s0 += $v * $w0[$k];
                    $s1 += $v * $w1[$k];
                    $s2 += $v * $w2[$k];
                    $s3 += $v * $w3[$k];
                    $s4 += $v * $w4[$k];
                    $s5 += $v * $w5[$k];
                    $s6 += $v * $w6[$k];
                    $s7 += $v * $w7[$k];
                }
                $row = &$out[$i];
                $row[$j] = $s0;
                $row[$j + 1] = $s1;
                $row[$j + 2] = $s2;
                $row[$j + 3] = $s3;
                $row[$j + 4] = $s4;
                $row[$j + 5] = $s5;
                $row[$j + 6] = $s6;
                $row[$j + 7] = $s7;
                unset($row);
            }
        }

        // Remainder: the last m mod 8 columns, one at a time.
        for ($j = $blocked; $j < $m; $j++) {
            $w = $rowsB[$j];
            $c = $init[$j];
            foreach ($rowsA as $i => $x) {
                $s = $c;
                foreach ($x as $k => $v) {
                    $s += $v * $w[$k];
                }
                $out[$i][$j] = $s;
            }
        }

        return new Matrix($out, $n, $m);
    }

    /**
     * Ordinary matrix product: C = A · B.
     *
     * Implemented as A · (Bᵀ)ᵀ so it reuses the fast kernel; the transpose
     * costs O(k·m), small next to the O(n·k·m) product.
     *
     * @param Matrix $a Left operand, shape [n, k].
     * @param Matrix $b Right operand, shape [k, m].
     *
     * @return Matrix Result, shape [n, m].
     *
     * @throws InvalidArgumentException If the inner dimensions do not match.
     */
    public static function matmul(Matrix $a, Matrix $b): Matrix
    {
        if ($a->cols !== $b->rows) {
            throw new InvalidArgumentException(sprintf(
                'matmul: [%d, %d] · [%d, %d] has mismatched inner dimensions',
                $a->rows,
                $a->cols,
                $b->rows,
                $b->cols,
            ));
        }

        return self::matmulTransposed($a, self::transpose($b));
    }

    /**
     * Fully connected layer, PyTorch convention: y = x · Wᵀ + b.
     *
     * @param Matrix           $x      Input, shape [tokens, in_features].
     * @param Matrix           $weight Weight, shape [out_features, in_features].
     * @param list<float>|null $bias   Bias, length out_features, or null for none.
     *
     * @return Matrix Output, shape [tokens, out_features].
     *
     * @throws InvalidArgumentException If the shapes do not match.
     */
    public static function linear(Matrix $x, Matrix $weight, ?array $bias = null): Matrix
    {
        return self::matmulTransposed($x, $weight, $bias);
    }

    /**
     * Transpose: Aᵀ[j][i] = A[i][j].
     *
     * @param Matrix $a Input, shape [n, m].
     *
     * @return Matrix Output, shape [m, n].
     */
    public static function transpose(Matrix $a): Matrix
    {
        if ($a->rows === 0 || $a->cols === 0) {
            return Matrix::zeros($a->cols, $a->rows);
        }
        $out = [];
        for ($j = 0; $j < $a->cols; $j++) {
            $out[] = array_column($a->data, $j);
        }

        return new Matrix($out, $a->cols, $a->rows);
    }

    /**
     * Element-wise sum: C = A + B. Used for embeddings and residual connections.
     *
     * @param Matrix $a First operand.
     * @param Matrix $b Second operand, same shape as $a.
     *
     * @return Matrix Sum, same shape.
     *
     * @throws InvalidArgumentException If the shapes differ.
     */
    public static function add(Matrix $a, Matrix $b): Matrix
    {
        self::assertSameShape('add', $a, $b);
        $out = [];
        foreach ($a->data as $i => $ra) {
            $rb = $b->data[$i];
            $row = [];
            foreach ($ra as $k => $v) {
                $row[] = $v + $rb[$k];
            }
            $out[] = $row;
        }

        return new Matrix($out, $a->rows, $a->cols);
    }

    /**
     * Multiply every element by a scalar, e.g. attention scores by 1/√head_size.
     *
     * @param Matrix $a      Input.
     * @param float  $factor Multiplier.
     *
     * @return Matrix Scaled copy, same shape.
     */
    public static function scale(Matrix $a, float $factor): Matrix
    {
        $out = [];
        foreach ($a->data as $ra) {
            $row = [];
            foreach ($ra as $v) {
                $row[] = $v * $factor;
            }
            $out[] = $row;
        }

        return new Matrix($out, $a->rows, $a->cols);
    }

    /**
     * Softmax over each row, optionally ignoring masked columns.
     *
     * Numerically stable: the row maximum is subtracted before exp(), so large
     * scores cannot overflow. Masked columns get probability exactly 0 and do
     * not affect the others, the same result as adding −∞ to their scores.
     *
     * @param Matrix         $a    Scores, shape [n, m].
     * @param list<int>|null $mask Optional length-m column mask: 1 = keep, 0 = ignore (padding).
     *
     * @return Matrix Probabilities, same shape; each row sums to 1.
     *
     * @throws InvalidArgumentException If the mask length is wrong or the mask hides every column.
     */
    public static function softmaxRows(Matrix $a, ?array $mask = null): Matrix
    {
        if ($mask !== null) {
            if (count($mask) !== $a->cols) {
                throw new InvalidArgumentException('softmaxRows: mask length ' . count($mask) . " does not match {$a->cols} columns");
            }
            if ($a->cols > 0 && !in_array(1, $mask, false)) {
                throw new InvalidArgumentException('softmaxRows: mask hides every column');
            }
        }

        $out = [];
        foreach ($a->data as $ra) {
            // 1. Maximum over the kept columns.
            $max = -INF;
            foreach ($ra as $k => $v) {
                if (($mask === null || $mask[$k]) && $v > $max) {
                    $max = $v;
                }
            }
            // 2. Shifted exponentials and their sum.
            $row = [];
            $sum = 0.0;
            foreach ($ra as $k => $v) {
                $e = ($mask === null || $mask[$k]) ? exp($v - $max) : 0.0;
                $row[] = $e;
                $sum += $e;
            }
            // 3. Normalise.
            $inv = 1.0 / $sum;
            foreach ($row as $k => $e) {
                $row[$k] = $e * $inv;
            }
            $out[] = $row;
        }

        return new Matrix($out, $a->rows, $a->cols);
    }

    /**
     * Layer normalisation over each row (the feature dimension).
     *
     * y = (x − mean) / √(variance + eps) · gamma + beta
     *
     * The variance is the biased (population) variance, dividing by the
     * number of features, as in PyTorch's nn.LayerNorm.
     *
     * @param Matrix      $x     Input, shape [tokens, features].
     * @param list<float> $gamma Scale ("weight"), length features.
     * @param list<float> $beta  Shift ("bias"), length features.
     * @param float       $eps   Added to the variance for stability (1e-12 in MiniLM).
     *
     * @return Matrix Normalised output, same shape.
     *
     * @throws InvalidArgumentException If gamma or beta has the wrong length.
     */
    public static function layerNorm(Matrix $x, array $gamma, array $beta, float $eps = 1e-12): Matrix
    {
        if (count($gamma) !== $x->cols || count($beta) !== $x->cols) {
            throw new InvalidArgumentException("layerNorm: gamma and beta must have {$x->cols} elements");
        }
        $n = $x->cols;
        $out = [];
        foreach ($x->data as $rx) {
            $mean = array_sum($rx) / $n;
            $var = 0.0;
            foreach ($rx as $v) {
                $d = $v - $mean;
                $var += $d * $d;
            }
            $inv = 1.0 / sqrt($var / $n + $eps);

            $row = [];
            foreach ($rx as $k => $v) {
                $row[] = ($v - $mean) * $inv * $gamma[$k] + $beta[$k];
            }
            $out[] = $row;
        }

        return new Matrix($out, $x->rows, $x->cols);
    }

    /**
     * A contiguous block of columns, e.g. one attention head out of the 384 features.
     *
     * @param Matrix $a      Input, shape [n, m].
     * @param int    $start  First column.
     * @param int    $length Number of columns.
     *
     * @return Matrix Slice, shape [n, length].
     *
     * @throws InvalidArgumentException If the range lies outside the matrix.
     */
    public static function sliceColumns(Matrix $a, int $start, int $length): Matrix
    {
        if ($start < 0 || $length < 0 || $start + $length > $a->cols) {
            throw new InvalidArgumentException("sliceColumns: [{$start}, " . ($start + $length) . ") outside {$a->cols} columns");
        }
        $out = [];
        foreach ($a->data as $ra) {
            $out[] = array_slice($ra, $start, $length);
        }

        return new Matrix($out, $a->rows, $length);
    }

    /**
     * Join matrices side by side, e.g. the 12 attention heads back into 384 features.
     *
     * @param list<Matrix> $parts Matrices with the same number of rows; at least one.
     *
     * @return Matrix Concatenation, shape [n, Σ cols].
     *
     * @throws InvalidArgumentException If $parts is empty or the row counts differ.
     */
    public static function concatColumns(array $parts): Matrix
    {
        if ($parts === []) {
            throw new InvalidArgumentException('concatColumns: nothing to concatenate');
        }
        $rows = $parts[0]->rows;
        $cols = 0;
        foreach ($parts as $p) {
            if ($p->rows !== $rows) {
                throw new InvalidArgumentException("concatColumns: row counts differ ({$rows} vs {$p->rows})");
            }
            $cols += $p->cols;
        }
        $out = [];
        for ($i = 0; $i < $rows; $i++) {
            $out[] = array_merge(...array_map(static fn (Matrix $p): array => $p->data[$i], $parts));
        }

        return new Matrix($out, $rows, $cols);
    }

    /**
     * Throw unless two matrices have the same shape.
     *
     * @param string $op Operation name, for the error message.
     * @param Matrix $a  First operand.
     * @param Matrix $b  Second operand.
     *
     * @throws InvalidArgumentException If the shapes differ.
     */
    private static function assertSameShape(string $op, Matrix $a, Matrix $b): void
    {
        if ($a->rows !== $b->rows || $a->cols !== $b->cols) {
            throw new InvalidArgumentException(
                "{$op}: shapes [{$a->rows}, {$a->cols}] and [{$b->rows}, {$b->cols}] differ"
            );
        }
    }
}
