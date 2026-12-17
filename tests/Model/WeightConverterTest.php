<?php

declare(strict_types=1);

namespace MinilmPhp\Tests\Model;

use InvalidArgumentException;
use MinilmPhp\Layers\Encoder;
use MinilmPhp\Model\ModelConfig;
use MinilmPhp\Model\ModelLoader;
use MinilmPhp\Model\WeightConverter;
use MinilmPhp\Tests\TestCase;
use RuntimeException;

/**
 * Converts a tiny synthetic BERT checkpoint and reads it back.
 */
final class WeightConverterTest extends TestCase
{
    private const CONFIG = [
        'vocab_size' => 10,
        'hidden_size' => 4,
        'num_hidden_layers' => 2,
        'num_attention_heads' => 2,
        'intermediate_size' => 8,
        'max_position_embeddings' => 6,
        'type_vocab_size' => 2,
        'layer_norm_eps' => 1e-12,
        'hidden_act' => 'gelu',
    ];

    private string $source;
    private string $target;

    /** @var array<string, list<float>> canonical name => values written */
    private array $values = [];

    public function setUp(): void
    {
        $this->source = $this->tempDir();
        $this->target = $this->tempDir() . '/converted';

        file_put_contents("{$this->source}/config.json", json_encode(self::CONFIG));
        file_put_contents("{$this->source}/vocab.txt", "[PAD]\n[UNK]\n");
        file_put_contents("{$this->source}/sentence_bert_config.json", '{"max_seq_length": 5, "do_lower_case": false}');
        mkdir("{$this->source}/1_Pooling");
        file_put_contents("{$this->source}/1_Pooling/config.json", '{"pooling_mode_mean_tokens": true}');

        $this->writeCheckpoint(ModelConfig::fromArray(self::CONFIG)->expectedTensors());
    }

    public function testConvertsAndLoadsBack(): void
    {
        $manifest = (new WeightConverter())->convert($this->source, $this->target);

        $expected = ModelConfig::fromArray(self::CONFIG)->expectedTensors();
        $this->assertSame(array_keys($expected), array_keys($manifest['tensors']));
        $this->assertSame(WeightConverter::FORMAT_VERSION, $manifest['format']);

        $loader = ModelLoader::load($this->target, verifyChecksum: true);
        $this->assertSame(array_keys($expected), $loader->names());
        $this->assertTrue(!$loader->has('pooler.dense.weight'), 'pooler is dropped');
        $this->assertTrue(!$loader->has('embeddings.position_ids'), 'position_ids is dropped');

        foreach ($expected as $name => $shape) {
            $this->assertSame($shape, $loader->shape($name), $name);
            // Values were chosen to be exactly representable in F16 / BF16, so conversion is lossless.
            $this->assertFloatsEqual($this->values[$name], $loader->floats($name), 0.0, $name);
        }

        $config = $loader->config();
        $this->assertSame(4, $config->hiddenSize);
        $this->assertSame(2, $config->headSize());
        $this->assertSame(5, $config->maxSeqLength);

        $this->assertTrue(is_file("{$this->target}/vocab.txt"));
        $this->assertTrue(is_file("{$this->target}/pooling_config.json"));
        $this->assertTrue(!is_file("{$this->target}/weights.bin.tmp"));
    }

    public function testDenseIrregularModelKeepsOrdinaryRows(): void
    {
        (new WeightConverter())->convert($this->source, $this->target);
        $loader = ModelLoader::load($this->target);
        $name = 'encoder.layer.0.intermediate.dense.weight';
        $this->assertThrows(InvalidArgumentException::class, fn () => $loader->projection($name));
        $this->assertSame([8, 4], $loader->matrix($name)->shape());
        $encoder = Encoder::fromLoader($loader);
        $first = $encoder->forward([1, 2, 3]);
        $this->assertSame([3, 4], $first->shape());
        $encoder->forward([4]);
        $this->assertSame($first->data, $encoder->forward([1, 2, 3])->data);
    }

    public function testEmbeddingRowLookup(): void
    {
        (new WeightConverter())->convert($this->source, $this->target);
        $loader = ModelLoader::load($this->target);
        $name = 'embeddings.word_embeddings.weight';
        $all = $this->values[$name];

        $rows = $loader->rows($name, [7, 0, 7]);
        $this->assertFloatsEqual(array_slice($all, 28, 4), $rows[0]);
        $this->assertFloatsEqual(array_slice($all, 0, 4), $rows[1]);
        $this->assertFloatsEqual($rows[0], $rows[2]);
        $this->assertFloatsEqual(array_slice($all, 36, 4), $loader->row($name, 9));

        $this->assertThrows(InvalidArgumentException::class, fn () => $loader->row($name, 10), 'out of range');
        $this->assertThrows(InvalidArgumentException::class, fn () => $loader->rows('embeddings.LayerNorm.bias', [0]), 'not a 2-D');
    }

    public function testRejectsMismatchedCheckpoint(): void
    {
        $tensors = ModelConfig::fromArray(self::CONFIG)->expectedTensors();
        unset($tensors['encoder.layer.1.output.dense.bias']);
        $tensors['encoder.layer.0.intermediate.dense.weight'] = [4, 8]; // transposed
        $this->writeCheckpoint($tensors);

        $this->assertThrows(
            RuntimeException::class,
            fn () => (new WeightConverter())->convert($this->source, $this->target),
            'missing tensor encoder.layer.1.output.dense.bias',
        );
        $this->assertThrows(
            RuntimeException::class,
            fn () => (new WeightConverter())->convert($this->source, $this->target),
            'expected shape [8, 4], found [4, 8]',
        );
    }

    public function testRejectsMissingSourceFiles(): void
    {
        unlink("{$this->source}/vocab.txt");
        $this->assertThrows(
            InvalidArgumentException::class,
            fn () => (new WeightConverter())->convert($this->source, $this->target),
            'vocab.txt',
        );
    }

    public function testLoaderDetectsTruncatedWeights(): void
    {
        (new WeightConverter())->convert($this->source, $this->target);
        $bin = "{$this->target}/weights.bin";
        file_put_contents($bin, substr((string) file_get_contents($bin), 0, -4));

        $this->assertThrows(RuntimeException::class, fn () => ModelLoader::load($this->target), 'size does not match');
        $this->assertThrows(InvalidArgumentException::class, fn () => ModelLoader::load($this->tempDir()), 'No converted model');
    }

    /**
     * Writes a checkpoint mimicking a real one: "bert." prefix, a mix of F32/F16/BF16,
     * plus tensors the converter must drop.
     *
     * @param array<string, list<int>> $tensors Canonical tensor name => shape to write.
     */
    private function writeCheckpoint(array $tensors): void
    {
        $dtypes = ['F32', 'F16', 'BF16'];
        $file = [];
        $n = 0;
        foreach ($tensors as $name => $shape) {
            $count = (int) array_product($shape);
            // Multiples of 1/8 in [-4, 4): exact in F32, F16 and BF16.
            $values = [];
            for ($i = 0; $i < $count; $i++) {
                $values[] = ((($n * 31 + $i * 7) % 64) - 32) / 8;
            }
            $this->values[$name] = $values;
            $dtype = $dtypes[$n++ % 3];
            $data = match ($dtype) {
                'F32' => SafetensorsFixture::f32($values),
                'F16' => SafetensorsFixture::f16($values),
                'BF16' => SafetensorsFixture::bf16($values),
            };
            $file["bert.{$name}"] = ['dtype' => $dtype, 'shape' => $shape, 'data' => $data];
        }
        $file['bert.embeddings.position_ids'] = ['dtype' => 'I64', 'shape' => [1, 6], 'data' => SafetensorsFixture::i64(range(0, 5))];
        $file['bert.pooler.dense.weight'] = ['dtype' => 'F32', 'shape' => [4, 4], 'data' => SafetensorsFixture::f32(array_fill(0, 16, 1.0))];

        SafetensorsFixture::write("{$this->source}/model.safetensors", $file, ['format' => 'pt']);
    }
}
