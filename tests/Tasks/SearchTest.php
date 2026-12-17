<?php

declare(strict_types=1);

namespace MinilmPhp\Tests\Tasks;

use InvalidArgumentException;
use MinilmPhp\Tasks\Similarity;
use MinilmPhp\Tensor\Vector;
use MinilmPhp\Tests\TestCase;
use Random\Engine\Mt19937;
use Random\Randomizer;

final class SearchTest extends TestCase
{
    // Frozen pre-Phase 4 scan. Vector::cosine is independent of the new search loop.
    private function compare(array $query, array $corpus): void
    {
        $expected = [];
        foreach (array_values($corpus) as $i => $v) {
            $expected[] = ['index' => $i, 'score' => Vector::cosine($query, $v)];
        }
        usort($expected, static fn (array $a, array $b): int => $b['score'] <=> $a['score']);
        $full = Similarity::search($query, $corpus);
        $this->assertSame(serialize($expected), serialize($full));
        $n = count($corpus);
        foreach ([0, 1, 2, 3, 5, 10, 20, 50, 100, 1000, intdiv($n, 4), max(0, $n - 1), $n, $n + 1, PHP_INT_MAX] as $k) {
            $hits = Similarity::search($query, $corpus, $k);
            $this->assertSame(serialize(array_slice($full, 0, $k)), serialize($hits));
            foreach ($hits as $j => $hit) {
                if (pack('E', $expected[$j]['score']) !== pack('E', $hit['score'])) {
                    $this->assertTrue(false, "Different score bits at $j for K=$k");
                }
            }
        }
    }

    public function testTiesAndPositions(): void
    {
        $rng = new Randomizer(new Mt19937(94));
        $q = [1.0, 0.0];
        $ordered = [];
        foreach (range(-20, 20) as $x) {
            for ($i = 0; $i < 3; ++$i) {
                $ordered["row-$x-$i"] = [(float) $x, 1.0];
            }
        }
        $this->compare($q, $ordered);
        $this->compare($q, array_reverse($ordered));
        $this->compare($q, $rng->shuffleArray($ordered));
        foreach ([[-1.0, 0.0], [0.0, 0.0], $q] as $v) {
            $this->compare($q, array_fill(8, 100, $v));
        }
        $this->compare($q, [...array_fill(0, 50, [-1.0, 0.0]), $q, $q, [0.0, 0.0]]);
        $this->compare(['x' => 2.0], ['a' => ['x' => 1.0], 10 => ['x' => -3.0]]);
    }

    public function testNumericalEdges(): void
    {
        $this->compare([], []);
        $this->compare([], [[], [1.0], [], []]);
        $this->compare([0.0], [[1.0, 2.0], [], [0.0]]);
        $this->compare([1.0], [[], [0.0, 0.0], [1e-300, 0.0]]);
        $values = [0.0, -0.0, 1.0, 1.0000000000000002, -2.0, 1e-150, 1e-300, 1e150, 1e300, INF, -INF, NAN];
        $docs = array_map(static fn ($x) => [$x], $values);
        foreach ($docs as $q) {
            $this->compare($q, [...$docs, ...$docs]);
        }
        $this->assertSame(0.0, Similarity::cosine([], [1.0]));
        $this->assertSame(-1.0, Similarity::cosine([3.0], [-2.0]));
    }

    public function testValidationAfterCutoff(): void
    {
        $docs = [...array_fill(0, 80, [1.0]), [1.0, 2.0]];
        foreach ([-1, 0, 1, 10, 81, null] as $k) {
            try {
                Similarity::search([1.0], $docs, $k);
                $this->assertTrue(false, 'Missing exception');
            } catch (InvalidArgumentException $e) {
                $this->assertSame($k === -1 ? 'topK must be ≥ 0' : 'Vector::dot: lengths 1 and 2 differ', $e->getMessage());
            }
        }
        $this->assertThrows(InvalidArgumentException::class, fn () => Similarity::search([], [], -1), 'topK');
    }

    public function testSeededDifferential(): void
    {
        $rng = new Randomizer(new Mt19937(9404));
        for ($trial = 0; $trial < 160; ++$trial) {
            $n = $rng->getInt(1, 130);
            $d = $trial % 13;
            $vectors = [];
            for ($i = 0; $i <= $n; ++$i) {
                $v = [];
                for ($j = 0; $j < $d; ++$j) {
                    $v[] = $rng->getInt(-2, 2) / 3;
                }
                $vectors[] = $trial % 2 ? $v : Vector::normalize($v);
            }
            $query = array_pop($vectors);
            $this->compare($query, $vectors);
        }
    }

    public function testRepeatedSearchSpace(): void
    {
        $docs = array_fill(7, 10000, [1.0]);
        $expected = Similarity::search([1.0], $docs, 5);
        memory_reset_peak_usage();
        $before = memory_get_usage();
        for ($i = 0; $i < 30; ++$i) {
            $this->assertSame($expected, Similarity::search([1.0], $docs, 5));
        }
        $this->assertTrue(memory_get_peak_usage() - $before < 131072, 'Unexpected corpus-sized allocation');
        $this->assertTrue(memory_get_usage() - $before < 65536, 'Retained search state');
    }
}
