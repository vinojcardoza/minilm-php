<?php

declare(strict_types=1);

namespace MinilmPhp\Tests\Tensor;

use InvalidArgumentException;
use MinilmPhp\Tensor\DenseKernel;
use MinilmPhp\Tensor\Matrix;
use MinilmPhp\Tensor\Operations;
use MinilmPhp\Tests\TestCase;

/**
 * Matrix and Operations: hand-computed cases, properties, and the optimised
 * kernel against a naive triple loop on random data.
 */
final class OperationsTest extends TestCase
{
    public function setUp(): void
    {
        mt_srand(1234); // reproducible random matrices
    }

    public function testMatrixConstruction(): void
    {
        $m = Matrix::fromRows([[1, 2, 3], [4, 5, 6]]);
        $this->assertSame([2, 3], $m->shape());
        $this->assertSame([4.0, 5.0, 6.0], $m->row(1));
        $this->assertSame(3.0, $m->get(0, 2));
        $this->assertSame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], $m->toArray());

        $this->assertSame($m->toArray(), Matrix::fromFlat([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)->toArray());
        $this->assertSame([[0.0, 0.0], [0.0, 0.0]], Matrix::zeros(2, 2)->toArray());
        $this->assertSame([0, 0], Matrix::fromRows([])->shape());
        $this->assertSame([3, 0], Matrix::fromFlat([], 3, 0)->shape());

        $this->assertThrows(InvalidArgumentException::class, fn () => Matrix::fromRows([[1, 2], [3]]), 'Row 1');
        $this->assertThrows(InvalidArgumentException::class, fn () => Matrix::fromFlat([1.0, 2.0, 3.0], 2, 2), 'Cannot shape');
        $this->assertThrows(InvalidArgumentException::class, fn () => $m->row(2), 'out of range');
        $this->assertThrows(InvalidArgumentException::class, fn () => $m->get(0, 3), 'out of range');
    }

    public function testMatmulHandComputed(): void
    {
        $a = Matrix::fromRows([[1, 2], [3, 4]]);
        $b = Matrix::fromRows([[5, 6], [7, 8]]);

        $this->assertSame([[19.0, 22.0], [43.0, 50.0]], Operations::matmul($a, $b)->toArray());
        $this->assertSame([[17.0, 23.0], [39.0, 53.0]], Operations::matmulTransposed($a, $b)->toArray());
        $this->assertSame([[17.5, 21.0], [39.5, 51.0]], Operations::linear($a, $b, [0.5, -2.0])->toArray());
    }

    public function testMatmulTransposedMatchesNaiveOnRandomShapes(): void
    {
        // Output widths around the 8-column block size exercise the blocked
        // kernel, the remainder loop, and both together.
        foreach ([[1, 1, 1], [3, 5, 7], [4, 16, 8], [5, 9, 17], [2, 384, 15], [16, 32, 16], [7, 3, 24]] as [$n, $k, $m]) {
            $a = $this->random($n, $k);
            $b = $this->random($m, $k);
            $bias = $this->random(1, $m)->row(0);

            $expected = self::naiveMatmulTransposed($a, $b, $bias);
            $actual = Operations::matmulTransposed($a, $b, $bias);
            $this->assertSame([$n, $m], $actual->shape(), "shape for [{$n},{$k}]·[{$m},{$k}]ᵀ");
            foreach ($expected as $i => $row) {
                $this->assertFloatsEqual($row, $actual->row($i), 1e-12, "row {$i} of [{$n},{$k}]·[{$m},{$k}]ᵀ");
            }
        }
    }

    public function testDenseTilesAndTokenTails(): void
    {
        $b = $this->random(32, 129);
        $bias = $this->random(1, 32)->row(0);
        foreach ([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] as $n) {
            $a = $this->random($n, 129);
            foreach ([null, $bias] as $init) {
                $expected = self::naiveMatmulTransposed($a, $b, $init);
                $this->assertSame($expected, Operations::matmulTransposed($a, $b, $init)->data);
            }
        }
    }

    public function testDenseWidthsAndMixedHeightTiles(): void
    {
        // 32 outputs occur in long attention products. A 12-column tile
        // there would overrun the last eight columns. 48 and 96 allow both.
        foreach ([32, 48, 96] as $width) {
            $b = $this->random($width, 128);
            $bias = $this->random(1, $width)->row(0);
            foreach ([2, 5, 7, 8, 9, 10, 11, 13, 15, 16, 18, 23, 33] as $n) {
                $a = $this->random($n, 128);
                foreach ([null, $bias] as $init) {
                    $expected = self::naiveMatmulTransposed($a, $b, $init);
                    $this->assertSame($expected, Operations::matmulTransposed($a, $b, $init)->data, "{$n} x {$width}");
                }
            }
        }
    }

    public function testDenseAddsToBiasBeforeCombiningProducts(): void
    {
        // At 2^53, adding 1 first rounds back to the bias. Summing the
        // three products before adding the bias would give 4 instead of 3.
        $large = 9007199254740992.0;
        $row = array_fill(0, 129, 0.0);
        [$row[0], $row[1], $row[2]] = [1.0, -$large, 3.0];
        $a = Matrix::fromRows(array_fill(0, 9, $row));
        $b = Matrix::fromRows(array_fill(0, 48, array_fill(0, 129, 1.0)));

        $actual = Operations::linear($a, $b, array_fill(0, 48, $large));
        $this->assertSame(array_fill(0, 9, array_fill(0, 48, 3.0)), $actual->data);
    }

    public function testDenseInnerTailsAndAttentionValues(): void
    {
        // Zero, one and two leftover terms, including mixed token tiles.
        foreach ([129, 130, 131] as $k) {
            $b = $this->random(48, $k);
            $bias = $this->random(1, 48)->row(0);
            foreach ([5, 7, 10, 17, 27] as $n) {
                $a = $this->random($n, $k);
                $expected = self::naiveMatmulTransposed($a, $b, $bias);
                $this->assertSame($expected, Operations::linear($a, $b, $bias)->data, "n=$n k=$k");
            }
        }

        // A long attention head has 32 outputs, not a multiple of 12.
        foreach ([128, 256] as $n) {
            $p = Operations::softmaxRows($this->random($n, $n));
            $vt = Operations::transpose($this->random($n, 32));
            $expected = self::naiveMatmulTransposed($p, $vt, null);
            $this->assertSame($expected, Operations::matmulTransposed($p, $vt)->data, "P · V at $n tokens");
        }
    }

    public function testDensePanelOrderAcrossTilesAndInnerTails(): void
    {
        // Distinct rows expose swapped triples and stale data between tiles.
        // Exercise both projection depths and all three inner remainders.
        foreach ([[33, 384], [16, 1536], [17, 129], [10, 130], [5, 131], [7, 131]] as [$n, $k]) {
            $a = $this->random($n, $k);
            $b = $this->random(48, $k);
            $bias = $this->random(1, 48)->row(0);
            $expected = self::naiveMatmulTransposed($a, $b, $bias);
            $this->assertSame($expected, Operations::linear($a, $b, $bias)->data, "n=$n k=$k");
        }

        // The sum entering the last complete triple is 2^53. Adding 1
        // must round away before cancellation. Two tail terms follow it.
        $large = 9007199254740992.0;
        $row = array_merge(array_fill(0, 125, 0.0), [$large, 1.0, -$large, 3.0, -2.0, 0.5]);
        $b = Matrix::fromRows(array_fill(0, 48, array_fill(0, 131, 1.0)));
        foreach ([4, 6, 8, 9, 17] as $n) {
            $a = Matrix::fromRows(array_fill(0, $n, $row));
            $this->assertSame(array_fill(0, $n, array_fill(0, 48, 1.5)), Operations::linear($a, $b)->data);
        }
    }

    public function testDenseHeadProductsPreserveCancellationAndTails(): void
    {
        // In a 32-feature score the last triple ends at index 29. Adding
        // 1 to 2^53 must round away before cancellation, even with zero bias.
        $large = 9007199254740992.0;
        foreach ([[64, 32, 64], [97, 32, 96], [64, 64, 32], [65, 65, 32], [66, 66, 32]] as [$n, $k, $m]) {
            $start = $k - $k % 3 - 3;
            $row = array_fill(0, $k, 0.0);
            $row[$start - 1] = $large;
            $row[$start] = 1.0;
            $row[$start + 1] = -$large;
            $row[$start + 2] = 3.0;
            $row[$k - 1] += 0.5;
            $a = Matrix::fromRows(array_fill(0, $n, $row));
            $b = Matrix::fromRows(array_fill(0, $m, array_fill(0, $k, 1.0)));
            $expected = self::naiveMatmulTransposed($a, $b, null);
            $actual = DenseKernel::multiply($a, $b, array_fill(0, $m, 0.0));
            $this->assertSame($expected, $actual->data, "n=$n k=$k m=$m");
        }
    }

    public function testDenseStreamsMatchLogicalRowsBitForBit(): void
    {
        // Two stream boundaries, all triple remainders and a single query.
        foreach ([129, 130, 131] as $k) {
            $rows = $this->random(144, $k)->data;
            $bias = $this->random(1, 144)->row(0);
            $large = 9007199254740992.0;
            $rows[48] = array_fill(0, $k, 0.0);
            [$rows[48][0], $rows[48][1], $rows[48][2]] = [1.0, -$large, 3.0];
            $bias[48] = $large;
            $rows[143] = array_fill(0, $k, -0.0);
            $bias[143] = -0.0;
            $streams = [];
            for ($s = 0; $s < 48; ++$s) {
                $streams[] = array_merge($rows[$s], $rows[$s + 48], $rows[$s + 96]);
            }
            $weight = new Matrix($streams, 48, 3 * $k);
            foreach ([1, 2, 3, 4, 6, 8, 9, 17] as $n) {
                $x = $this->random($n, $k)->data;
                $x[0] = array_fill(0, $k, 1.0);
                $a = new Matrix($x, $n, $k);
                $expected = self::naiveMatmulTransposed($a, new Matrix($rows, 144, $k), $bias);
                $actual = DenseKernel::multiply($a, $weight, $bias);
                $this->assertSame([$n, 144], $actual->shape());
                $this->assertSame(pack('e*', 3.0, -0.0), pack('e*', $actual->get(0, 48), $actual->get(0, 143)));
                foreach ($expected as $i => $row) {
                    $this->assertSame(pack('e*', ...$row), pack('e*', ...$actual->row($i)), "n=$n k=$k i=$i");
                }
            }
        }
    }

    public function testDenseSoftmaxConsumerUsesOneOrderedDenominator(): void
    {
        foreach ([64, 65, 66, 67, 79, 128, 256] as $n) {
            $data = $this->random($n, $n)->data;
            $data[0] = array_fill(0, $n, -0.0);
            $data[1][$n - 1] = 10000.0;
            $data[2][0] = 10000.0;
            $data[2][$n - 1] = 9999.5;
            $scores = new Matrix($data, $n, $n);
            $values = $this->random(32, $n);
            $scale = 1.0 / sqrt(32);
            $p = Operations::softmaxRows(Operations::scale($scores, $scale));
            $expected = Operations::matmulTransposed($p, $values);
            $actual = DenseKernel::context($scores, $values, $scale);
            foreach ($expected->data as $i => $row) {
                $this->assertSame(pack('e*', ...$row), pack('e*', ...$actual->row($i)), "n=$n i=$i");
            }
            $this->assertSame($data, $scores->data);
        }
    }

    public function testMatmulMatchesNaive(): void
    {
        $a = $this->random(6, 10);
        $b = $this->random(10, 13);
        $expected = self::naiveMatmulTransposed($a, Operations::transpose($b), null);
        foreach ($expected as $i => $row) {
            $this->assertFloatsEqual($row, Operations::matmul($a, $b)->row($i), 1e-12);
        }
    }

    public function testMatmulEdgeShapesAndErrors(): void
    {
        $this->assertSame([0, 4], Operations::matmulTransposed(Matrix::zeros(0, 3), $this->random(4, 3))->shape());
        $this->assertSame([[0.0, 0.0]], Operations::matmulTransposed(Matrix::zeros(1, 0), Matrix::zeros(2, 0))->toArray());

        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::matmulTransposed($this->random(2, 3), $this->random(2, 4)), 'inner dimensions');
        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::matmul($this->random(2, 3), $this->random(2, 3)), 'inner dimensions');
        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::linear($this->random(2, 3), $this->random(4, 3), [1.0]), 'bias length');
    }

    public function testTranspose(): void
    {
        $a = Matrix::fromRows([[1, 2, 3], [4, 5, 6]]);
        $this->assertSame([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], Operations::transpose($a)->toArray());
        $this->assertSame($a->toArray(), Operations::transpose(Operations::transpose($a))->toArray());
        $this->assertSame([3, 0], Operations::transpose(Matrix::zeros(0, 3))->shape());
    }

    public function testElementwise(): void
    {
        $a = Matrix::fromRows([[1, 2], [3, 4]]);
        $b = Matrix::fromRows([[0.5, -2], [10, 0]]);
        $this->assertSame([[1.5, 0.0], [13.0, 4.0]], Operations::add($a, $b)->toArray());
        $this->assertSame([[0.5, 1.0], [1.5, 2.0]], Operations::scale($a, 0.5)->toArray());
        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::add($a, $this->random(2, 3)), 'differ');
    }

    public function testSoftmax(): void
    {
        $p = Operations::softmaxRows(Matrix::fromRows([[1, 2, 3], [0, 0, 0]]));
        $e = [exp(1), exp(2), exp(3)];
        $sum = array_sum($e);
        $this->assertFloatsEqual([$e[0] / $sum, $e[1] / $sum, $e[2] / $sum], $p->row(0), 1e-15);
        $this->assertFloatsEqual([1 / 3, 1 / 3, 1 / 3], $p->row(1), 1e-15);

        // Stable for huge scores (naive exp(1000) would overflow to INF).
        $big = Operations::softmaxRows(Matrix::fromRows([[1000, 1001, 1002]]));
        $this->assertFloatsEqual($p->row(0), $big->row(0), 1e-15);

        // Rows of random data sum to 1.
        foreach (Operations::softmaxRows(Operations::scale($this->random(5, 9), 20.0))->toArray() as $row) {
            $this->assertEqualsWithDelta(1.0, array_sum($row), 1e-14);
        }
    }

    public function testMaskedSoftmaxIgnoresPadding(): void
    {
        $scores = Matrix::fromRows([[1, 2, 3, 99], [0, 5, 0, -7]]);
        $masked = Operations::softmaxRows($scores, [1, 1, 1, 0]);
        $unpadded = Operations::softmaxRows(Matrix::fromRows([[1, 2, 3], [0, 5, 0]]));

        foreach ([0, 1] as $i) {
            $this->assertSame(0.0, $masked->get($i, 3), 'masked column is exactly 0');
            $this->assertFloatsEqual($unpadded->row($i), array_slice($masked->row($i), 0, 3), 1e-15);
        }
        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::softmaxRows($scores, [1, 1]), 'mask length');
        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::softmaxRows($scores, [0, 0, 0, 0]), 'every column');
    }

    public function testLayerNorm(): void
    {
        // Hand-computed: mean 2.5, population variance 1.25.
        $y = Operations::layerNorm(Matrix::fromRows([[1, 2, 3, 4]]), [1, 1, 1, 1], [0, 0, 0, 0], 0.0);
        $s = sqrt(1.25);
        $this->assertFloatsEqual([-1.5 / $s, -0.5 / $s, 0.5 / $s, 1.5 / $s], $y->row(0), 1e-15);

        // With unit gamma and zero beta, every row has mean 0 and variance 1.
        $n = 384;
        $out = Operations::layerNorm(Operations::scale($this->random(4, $n), 50.0), array_fill(0, $n, 1.0), array_fill(0, $n, 0.0));
        foreach ($out->toArray() as $row) {
            $mean = array_sum($row) / $n;
            $var = array_sum(array_map(static fn ($v) => ($v - $mean) ** 2, $row)) / $n;
            $this->assertEqualsWithDelta(0.0, $mean, 1e-14);
            $this->assertEqualsWithDelta(1.0, $var, 1e-12);
        }

        // Gamma scales and beta shifts each feature.
        $g = Operations::layerNorm(Matrix::fromRows([[1, 3]]), [2, 3], [10, 20]);
        $this->assertFloatsEqual([8.0, 23.0], $g->row(0), 1e-9);

        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::layerNorm($this->random(1, 3), [1.0], [0.0, 0.0, 0.0]));
    }

    public function testSliceAndConcatColumnsRoundTrip(): void
    {
        $a = $this->random(3, 12);
        $heads = [];
        for ($h = 0; $h < 4; $h++) {
            $heads[] = Operations::sliceColumns($a, $h * 3, 3);
        }
        $this->assertSame([3, 3], $heads[2]->shape());
        $this->assertSame(array_slice($a->row(1), 6, 3), $heads[2]->row(1));
        $this->assertSame($a->toArray(), Operations::concatColumns($heads)->toArray());

        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::sliceColumns($a, 10, 3), 'outside');
        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::concatColumns([]), 'nothing');
        $this->assertThrows(InvalidArgumentException::class, fn () => Operations::concatColumns([$a, $this->random(2, 2)]), 'row counts');
    }

    public function testInputsAreNotModified(): void
    {
        $a = $this->random(3, 8);
        $before = $a->toArray();
        Operations::matmulTransposed($a, $a, array_fill(0, 3, 1.0));
        Operations::softmaxRows($a);
        Operations::layerNorm($a, array_fill(0, 8, 1.0), array_fill(0, 8, 0.0));
        $this->assertSame($before, $a->toArray());
    }

    /**
     * Random matrix with entries uniform in [−1, 1].
     *
     * @param int $rows Number of rows.
     * @param int $cols Number of columns.
     *
     * @return Matrix Random matrix.
     */
    private function random(int $rows, int $cols): Matrix
    {
        $data = [];
        for ($i = 0; $i < $rows; $i++) {
            $row = [];
            for ($j = 0; $j < $cols; $j++) {
                $row[] = mt_rand() / mt_getrandmax() * 2 - 1;
            }
            $data[] = $row;
        }

        return new Matrix($data, $rows, $cols);
    }

    /**
     * Textbook triple loop, used as the reference for the optimised kernel.
     *
     * @param Matrix           $a    Shape [n, k].
     * @param Matrix           $b    Shape [m, k].
     * @param list<float>|null $bias Length m, or null.
     *
     * @return list<list<float>> A · Bᵀ + bias, shape [n, m].
     */
    private static function naiveMatmulTransposed(Matrix $a, Matrix $b, ?array $bias): array
    {
        $out = [];
        for ($i = 0; $i < $a->rows; $i++) {
            for ($j = 0; $j < $b->rows; $j++) {
                $s = $bias[$j] ?? 0.0;
                for ($k = 0; $k < $a->cols; $k++) {
                    $s += $a->data[$i][$k] * $b->data[$j][$k];
                }
                $out[$i][$j] = $s;
            }
        }

        return $out;
    }
}
