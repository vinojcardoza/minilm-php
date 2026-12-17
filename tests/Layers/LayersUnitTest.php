<?php

declare(strict_types=1);

namespace MinilmPhp\Tests\Layers;

use InvalidArgumentException;
use MinilmPhp\Layers\Attention;
use MinilmPhp\Layers\EncoderLayer;
use MinilmPhp\Layers\FeedForward;
use MinilmPhp\Layers\LayerNorm;
use MinilmPhp\Tensor\Activation;
use MinilmPhp\Tensor\Matrix;
use MinilmPhp\Tensor\Operations;
use MinilmPhp\Tests\TestCase;

/**
 * Layer classes on small random weights, checked against straightforward
 * loop-by-loop implementations of the BERT formulas. The naive references
 * don't use Operations. The 32-feature test also checks the old sliced path.
 */
final class LayersUnitTest extends TestCase
{
    private const HIDDEN = 8;
    private const HEADS = 2;
    private const INTERMEDIATE = 12;

    public function setUp(): void
    {
        mt_srand(2024);
    }

    public function testLayerNorm(): void
    {
        $gamma = $this->vector(self::HIDDEN);
        $beta = $this->vector(self::HIDDEN);
        $x = $this->matrix(3, self::HIDDEN);
        $out = (new LayerNorm($gamma, $beta, 1e-12))->forward($x);
        foreach ($x->data as $i => $row) {
            $this->assertFloatsEqual(self::naiveLayerNorm($row, $gamma, $beta), $out->row($i), 1e-12);
        }
        $this->assertThrows(InvalidArgumentException::class, fn () => new LayerNorm([1.0], [0.0, 0.0]), 'same length');
    }

    public function testAttentionMatchesNaiveFormula(): void
    {
        [$attention, $w] = $this->attention();
        $x = $this->matrix(5, self::HIDDEN);

        $out = $attention->forward($x);
        $expected = self::naiveAttention($x->data, $w, null);
        foreach ($expected as $i => $row) {
            $this->assertFloatsEqual($row, $out->row($i), 1e-12, "token {$i}");
        }
    }

    public function testAttention32MatchesSlicedHeadsExactly(): void
    {
        // Compare the direct head reads to the original slice, multiply,
        // scale and transpose path, including a nonzero head offset.
        $width = 64;
        $weights = [];
        foreach (['q', 'k', 'v', 'out'] as $name) {
            $weights[$name] = [$this->matrix($width, $width), $this->vector($width)];
        }
        $norm = new LayerNorm($this->vector($width), $this->vector($width));
        $attention = new Attention(
            ...$weights['q'], ...$weights['k'], ...$weights['v'], ...$weights['out'],
            layerNorm: $norm, numHeads: 2,
        );
        // Cross the dense dispatch threshold, both projection widths and
        // all inner remainders. The last key can lie outside the dense prefix.
        foreach ([1, 4, 5, 6, 7, 8, 17, 63, 64, 65, 66, 79, 96, 129] as $n) {
            $x = $this->matrix($n, $width);
            $q = Operations::linear($x, ...$weights['q']);
            $k = Operations::linear($x, ...$weights['k']);
            $v = Operations::linear($x, ...$weights['v']);
            $mask = array_fill(0, $n, 1);
            if ($n > 1) {
                $mask[1] = 0;
            }
            $masks = [null, $mask];
            if ($n >= 64) {
                $mask[$n - 2] = 0;
                $masks[] = $mask;
                $lastOnly = array_fill(0, $n, 0);
                $lastOnly[$n - 1] = 1;
                $masks[] = $lastOnly;
                $firstOnly = array_fill(0, $n, 0);
                $firstOnly[0] = 1;
                $masks[] = $firstOnly;
                $masks[] = array_map(static fn (int $i): int => (int) ($i % 3 !== 1), range(0, $n - 1));
            }
            if ($n === 17 || $n === 64 || $n === 65 || $n === 79) {
                $this->assertThrows(InvalidArgumentException::class, fn () => $attention->forward($x, [1]), 'mask length');
                $this->assertThrows(InvalidArgumentException::class, fn () => $attention->forward($x, array_fill(0, $n, 0)), 'every column');
            }
            foreach ($masks as $padding) {
                $heads = [];
                foreach ([0, 32] as $start) {
                    $qh = Operations::sliceColumns($q, $start, 32);
                    $kh = Operations::sliceColumns($k, $start, 32);
                    $vh = Operations::sliceColumns($v, $start, 32);
                    $scores = Operations::scale(Operations::matmulTransposed($qh, $kh), 1.0 / sqrt(32));
                    $heads[] = Operations::matmul(Operations::softmaxRows($scores, $padding), $vh);
                }
                $projection = Operations::linear(Operations::concatColumns($heads), ...$weights['out']);
                $expected = $norm->forward(Operations::add($projection, $x));
                $this->assertSame($expected->data, $attention->forward($x, $padding)->data, "tokens=$n");
            }
        }
    }

    public function testAttentionMaskHidesPaddingFromRealTokens(): void
    {
        [$attention, $w] = $this->attention();
        $x = $this->matrix(6, self::HIDDEN);
        $mask = [1, 1, 1, 1, 0, 0];

        $out = $attention->forward($x, $mask);
        $expected = self::naiveAttention($x->data, $w, $mask);
        foreach ($expected as $i => $row) {
            $this->assertFloatsEqual($row, $out->row($i), 1e-12, "token {$i}");
        }

        // Changing the padded tokens' values must not change any real token's output.
        $changed = $x->data;
        $changed[4] = array_fill(0, self::HIDDEN, 99.0);
        $changed[5] = array_fill(0, self::HIDDEN, -42.0);
        $out2 = $attention->forward(new Matrix($changed, 6, self::HIDDEN), $mask);
        for ($i = 0; $i < 4; $i++) {
            $this->assertFloatsEqual($out->row($i), $out2->row($i), 1e-12, "real token {$i}");
        }

        // Without the mask, the padded tokens do leak into the real ones.
        $unmasked = $attention->forward(new Matrix($changed, 6, self::HIDDEN));
        $this->assertTrue(abs($unmasked->get(0, 0) - $out2->get(0, 0)) > 1e-6, 'mask must matter');
    }

    public function testAttentionRejectsBadHeadCount(): void
    {
        $sq = $this->matrix(self::HIDDEN, self::HIDDEN);
        $b = $this->vector(self::HIDDEN);
        $ln = new LayerNorm($b, $b);
        $this->assertThrows(InvalidArgumentException::class, fn () => new Attention($sq, $b, $sq, $b, $sq, $b, $sq, $b, $ln, 3), 'not divisible');
    }

    public function testFeedForwardMatchesNaiveFormula(): void
    {
        [$ff, $w] = $this->feedForward();
        $x = $this->matrix(4, self::HIDDEN);
        $out = $ff->forward($x);
        foreach ($x->data as $i => $row) {
            $this->assertFloatsEqual(self::naiveFeedForward($row, $w), $out->row($i), 1e-12, "token {$i}");
        }
    }

    public function testEncoderLayerIsAttentionThenFeedForward(): void
    {
        [$attention] = $this->attention();
        [$ff] = $this->feedForward();
        $x = $this->matrix(3, self::HIDDEN);

        $layer = new EncoderLayer($attention, $ff);
        $this->assertSame($ff->forward($attention->forward($x))->toArray(), $layer->forward($x)->toArray());
        $mask = [1, 1, 0];
        $this->assertSame($ff->forward($attention->forward($x, $mask))->toArray(), $layer->forward($x, $mask)->toArray());
    }

    /**
     * A random attention block and its raw weights.
     *
     * @return array{Attention, array<string, mixed>} The layer, and its weights for the naive reference.
     */
    private function attention(): array
    {
        $h = self::HIDDEN;
        $w = [];
        foreach (['q', 'k', 'v', 'o'] as $p) {
            $w[$p] = $this->matrix($h, $h);
            $w["{$p}b"] = $this->vector($h);
        }
        $w['gamma'] = $this->vector($h);
        $w['beta'] = $this->vector($h);
        $layer = new Attention(
            $w['q'], $w['qb'], $w['k'], $w['kb'], $w['v'], $w['vb'], $w['o'], $w['ob'],
            new LayerNorm($w['gamma'], $w['beta'], 1e-12),
            self::HEADS,
        );

        return [$layer, $w];
    }

    /**
     * A random feed-forward block and its raw weights.
     *
     * @return array{FeedForward, array<string, mixed>} The layer, and its weights for the naive reference.
     */
    private function feedForward(): array
    {
        $w = [
            'w1' => $this->matrix(self::INTERMEDIATE, self::HIDDEN),
            'b1' => $this->vector(self::INTERMEDIATE),
            'w2' => $this->matrix(self::HIDDEN, self::INTERMEDIATE),
            'b2' => $this->vector(self::HIDDEN),
            'gamma' => $this->vector(self::HIDDEN),
            'beta' => $this->vector(self::HIDDEN),
        ];
        $layer = new FeedForward($w['w1'], $w['b1'], $w['w2'], $w['b2'], new LayerNorm($w['gamma'], $w['beta'], 1e-12));

        return [$layer, $w];
    }

    /**
     * Naive multi-head self-attention + output projection + residual + LayerNorm.
     *
     * @param list<list<float>>    $x    Input rows.
     * @param array<string, mixed> $w    Weights from attention().
     * @param list<int>|null       $mask 1 = real, 0 = padding; null = all real.
     *
     * @return list<list<float>> Output rows.
     */
    private static function naiveAttention(array $x, array $w, ?array $mask): array
    {
        $n = count($x);
        $d = self::HIDDEN;
        $hs = intdiv($d, self::HEADS);
        $proj = static function (array $row, Matrix $m, array $b): array {
            $out = [];
            foreach ($m->data as $c => $wr) {
                $s = $b[$c];
                foreach ($row as $k => $v) {
                    $s += $v * $wr[$k];
                }
                $out[] = $s;
            }
            return $out;
        };
        $q = array_map(static fn ($r) => $proj($r, $w['q'], $w['qb']), $x);
        $k = array_map(static fn ($r) => $proj($r, $w['k'], $w['kb']), $x);
        $v = array_map(static fn ($r) => $proj($r, $w['v'], $w['vb']), $x);

        $out = [];
        for ($i = 0; $i < $n; $i++) {
            $ctx = array_fill(0, $d, 0.0);
            for ($h = 0; $h < self::HEADS; $h++) {
                $scores = [];
                for ($j = 0; $j < $n; $j++) {
                    if ($mask !== null && $mask[$j] === 0) {
                        continue;
                    }
                    $s = 0.0;
                    for ($c = $h * $hs; $c < ($h + 1) * $hs; $c++) {
                        $s += $q[$i][$c] * $k[$j][$c];
                    }
                    $scores[$j] = $s / sqrt($hs);
                }
                $max = max($scores);
                $exp = array_map(static fn ($s) => exp($s - $max), $scores);
                $sum = array_sum($exp);
                foreach ($exp as $j => $e) {
                    for ($c = $h * $hs; $c < ($h + 1) * $hs; $c++) {
                        $ctx[$c] += $e / $sum * $v[$j][$c];
                    }
                }
            }
            $o = $proj($ctx, $w['o'], $w['ob']);
            $out[] = self::naiveLayerNorm(array_map(static fn ($a, $b) => $a + $b, $o, $x[$i]), $w['gamma'], $w['beta']);
        }

        return $out;
    }

    /**
     * Naive feed-forward block for one token.
     *
     * @param list<float>          $x Input row.
     * @param array<string, mixed> $w Weights from feedForward().
     *
     * @return list<float> Output row.
     */
    private static function naiveFeedForward(array $x, array $w): array
    {
        $h = [];
        foreach ($w['w1']->data as $c => $row) {
            $s = $w['b1'][$c];
            foreach ($row as $k => $v) {
                $s += $v * $x[$k];
            }
            $h[] = Activation::geluValue($s);
        }
        $o = [];
        foreach ($w['w2']->data as $c => $row) {
            $s = $w['b2'][$c];
            foreach ($row as $k => $v) {
                $s += $v * $h[$k];
            }
            $o[] = $s + $x[$c];
        }

        return self::naiveLayerNorm($o, $w['gamma'], $w['beta']);
    }

    /**
     * Naive LayerNorm of one row.
     *
     * @param list<float> $x     Input row.
     * @param list<float> $gamma Scale.
     * @param list<float> $beta  Shift.
     *
     * @return list<float> Normalised row.
     */
    private static function naiveLayerNorm(array $x, array $gamma, array $beta): array
    {
        $n = count($x);
        $mean = array_sum($x) / $n;
        $var = 0.0;
        foreach ($x as $v) {
            $var += ($v - $mean) ** 2;
        }
        $sd = sqrt($var / $n + 1e-12);

        return array_map(static fn ($v, $g, $b) => ($v - $mean) / $sd * $g + $b, $x, $gamma, $beta);
    }

    /**
     * Random matrix with entries uniform in [−1, 1].
     *
     * @param int $rows Number of rows.
     * @param int $cols Number of columns.
     *
     * @return Matrix Random matrix.
     */
    private function matrix(int $rows, int $cols): Matrix
    {
        $data = [];
        for ($i = 0; $i < $rows; $i++) {
            $data[] = $this->vector($cols);
        }

        return new Matrix($data, $rows, $cols);
    }

    /**
     * Random vector with entries uniform in [−1, 1].
     *
     * @param int $n Length.
     *
     * @return list<float> Random values.
     */
    private function vector(int $n): array
    {
        $out = [];
        for ($i = 0; $i < $n; $i++) {
            $out[] = mt_rand() / mt_getrandmax() * 2 - 1;
        }

        return $out;
    }
}
