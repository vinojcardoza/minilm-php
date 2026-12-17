<?php

declare(strict_types=1);

namespace MinilmPhp\Tests\Tensor;

use InvalidArgumentException;
use MinilmPhp\Layers\FeedForward;
use MinilmPhp\Layers\LayerNorm;
use MinilmPhp\Layers\LinearProjections;
use MinilmPhp\Model\ModelLoader;
use MinilmPhp\Model\WeightConverter;
use MinilmPhp\Tensor\Activation;
use MinilmPhp\Tensor\Matrix;
use MinilmPhp\Tensor\Operations;
use MinilmPhp\Tensor\ProjectionBlocks;
use MinilmPhp\Tests\TestCase;
use RuntimeException;

final class ProjectionBlocksTest extends TestCase
{
    public function testDensePairDecodingMatchesLittleEndianUnpack(): void
    {
        // Every normal exponent, both signs and both halves of the word.
        $normal = '';
        for ($e = 1; $e < 255; ++$e) {
            foreach ([0, 0x7fffff] as $fraction) {
                $bits = ($e << 23) | $fraction;
                $negative = $bits | (1 << 31);
                $normal .= pack('V4', $bits, $negative, $negative, $bits);
            }
        }
        $rows = array_fill(0, 48, $normal);
        // Exercise the exceptional path early and late, with an ordinary
        // value in the other half. Compare doubles to include signed zeros.
        foreach (['00000000', '00000080', '01000000', 'ffff7f80', '0000807f', '000080ff', '1234c07f'] as $i => $hex) {
            $rows[$i] = substr_replace($normal, hex2bin($hex), 0, 4);
            $rows[47 - $i] = substr_replace($normal, hex2bin($hex), -4, 4);
        }
        $loader = $this->fixture(implode('', $rows), [48, intdiv(strlen($normal), 4)]);
        $part = $loader->projectionBlocks('w')->blocks[0];
        foreach ($rows as $s => $row) {
            $this->assertTrue(array_is_list($part->row($s)));
            $this->assertSame(pack('e*', ...unpack('g*', $row)), pack('e*', ...$part->row($s)));
        }
    }

    public function testDenseBlockBoundariesAndTailsOnReuse(): void
    {
        $layer = new class {
            use LinearProjections { linear as public; }
        };
        // Three groups, with a block break before output 96. The last
        // stream can contain an odd number of floats. Cover all k % 3.
        foreach ([1366, 1367, 1368] as $k) {
            $bytes = '';
            $bias = array_fill(0, 144, 0.25);
            $bias[48] = 2.0 ** 53;
            $bias[143] = -0.0;
            for ($j = 0; $j < 144; ++$j) {
                $row = array_fill(0, $k, 0.0);
                $row[0] = $j + 1.0;
                $row[$k - 1] = ($j - 72) / 32.0;
                if ($j === 48) {
                    [$row[0], $row[1], $row[2], $row[$k - 1]] = [1.0, -$bias[48], 3.0, 0.0];
                } elseif ($j === 143) {
                    $row = array_fill(0, $k, -0.0);
                }
                $bytes .= pack('g*', ...$row);
            }
            $model = $this->fixture($bytes, [144, $k]);
            $ordinary = $model->matrix('w');
            $weight = $model->projectionBlocks('w');
            $this->assertSame([0, $k, 0], $weight->offsets);
            $this->assertSame($weight->blocks[0], $weight->blocks[1]);
            $this->assertTrue($weight->blocks[1] !== $weight->blocks[2]);
            foreach ([0, 1, 9, 8, 7, 5, 6, 1] as $n) {
                $x = new Matrix(array_fill(0, $n, array_fill(0, $k, 1.0)), $n, $k);
                $expected = Operations::linear($x, $ordinary, $bias);
                $actual = $layer->linear($x, $weight, $bias);
                $this->assertSame($expected->shape(), $actual->shape());
                foreach ($expected->data as $i => $row) {
                    $this->assertSame(pack('e*', ...$row), pack('e*', ...$actual->row($i)));
                    $this->assertSame(pack('e*', 3.0, -0.0), pack('e*', $row[48], $row[143]));
                }
            }
            $this->assertThrows(InvalidArgumentException::class, fn () => $layer->linear(Matrix::zeros(0, $k - 1), $weight, $bias));
            $this->assertThrows(InvalidArgumentException::class, fn () => $layer->linear(Matrix::zeros(1, $k), $weight, []));
        }
    }

    public function testDenseDirectConstructorKeepsOrdinary48RowWeight(): void
    {
        $w = Matrix::fromRows(array_fill(0, 48, array_fill(0, 144, 1.0 / 256)));
        $b = array_map('floatval', range(0, 47));
        $out = Matrix::fromRows(array_map(
            static fn (int $i): array => array_fill(0, 48, ($i % 7) / 128), range(0, 143),
        ));
        $bias = array_fill(0, 144, 0.0);
        $norm = new LayerNorm(array_fill(0, 144, 1.0), $bias);
        $layer = new FeedForward($w, $b, $out, $bias, $norm);
        $x = Matrix::fromRows([range(0, 143), range(143, 0)]);
        $h = Activation::gelu(Operations::linear($x, $w, $b));
        $expected = $norm->forward(Operations::add(Operations::linear($h, $out, $bias), $x));
        $this->assertSame($expected->data, $layer->forward($x)->data);
    }

    public function testDenseRejectsInvalidBlockAndShortRead(): void
    {
        $this->assertThrows(InvalidArgumentException::class, fn () => new ProjectionBlocks([Matrix::zeros(48, 7)], 3));
        $model = $this->fixture(str_repeat("\0", 384), [48, 3]);
        $this->assertThrows(InvalidArgumentException::class, fn () => $model->projectionBlocks('w'), 'shape or size');
        $model = $this->fixture(str_repeat("\0", 384), [48, 2]);
        file_put_contents($model->directory() . '/weights.bin', str_repeat("\0", 383));
        $this->assertThrows(RuntimeException::class, fn () => $model->projectionBlocks('w'), 'Unexpected end');
    }

    private function fixture(string $bytes, array $shape): ModelLoader
    {
        $dir = $this->tempDir();
        $manifest = [
            'format' => WeightConverter::FORMAT_VERSION,
            'total_bytes' => strlen($bytes),
            'tensors' => ['w' => ['shape' => $shape, 'offset' => 0, 'length' => strlen($bytes)]],
        ];
        file_put_contents("{$dir}/config.json", '{}');
        file_put_contents("{$dir}/weights.bin", $bytes);
        file_put_contents("{$dir}/weights.php", '<?php return ' . var_export($manifest, true) . ';');

        return ModelLoader::load($dir);
    }
}
