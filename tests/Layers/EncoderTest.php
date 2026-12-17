<?php

declare(strict_types=1);

namespace MinilmPhp\Tests\Layers;

use InvalidArgumentException;
use MinilmPhp\Layers\Attention;
use MinilmPhp\Layers\Embedding;
use MinilmPhp\Layers\Encoder;
use MinilmPhp\Layers\EncoderLayer;
use MinilmPhp\Layers\FeedForward;
use MinilmPhp\Layers\LayerNorm;
use MinilmPhp\Model\ModelLoader;
use MinilmPhp\Tensor\Matrix;
use MinilmPhp\Tensor\Operations;
use MinilmPhp\Tests\SharedModel;
use MinilmPhp\Tests\TestCase;
use MinilmPhp\Tokenizer\Tokenizer;

/**
 * The full six-layer encoder on the real all-MiniLM-L6-v2 weights.
 *
 * The headline check reproduces the cosine similarities published in the
 * sentence-transformers documentation for this model.
 */
final class EncoderTest extends TestCase
{
    /** Share the loaded encoder with other test classes through SharedModel. */
    private static ?Encoder $encoder = null;
    private static ?Tokenizer $tokenizer = null;
    private static ?ModelLoader $model = null;

    public function setUp(): void
    {
        if (!SharedModel::available()) {
            $this->skip('model not converted (composer download-model && composer convert-weights)');
        }
        self::$model ??= SharedModel::loader();
        self::$encoder ??= SharedModel::model()->encoder();
        self::$tokenizer ??= SharedModel::model()->tokenizer();
    }

    public function testReproducesPublishedSimilarities(): void
    {
        // From the sentence-transformers documentation for all-MiniLM-L6-v2:
        //   model.similarity(embeddings, embeddings) → [[1.0000, 0.6660, 0.1046],
        //                                               [0.6660, 1.0000, 0.1411],
        //                                               [0.1046, 0.1411, 1.0000]]
        $e = array_map($this->embed(...), [
            'The weather is lovely today.',
            "It's so sunny outside!",
            'He drove to the stadium.',
        ]);
        $this->assertEqualsWithDelta(0.6660, self::dot($e[0], $e[1]), 5e-5, 'sim(0, 1)');
        $this->assertEqualsWithDelta(0.1046, self::dot($e[0], $e[2]), 5e-5, 'sim(0, 2)');
        $this->assertEqualsWithDelta(0.1411, self::dot($e[1], $e[2]), 5e-5, 'sim(1, 2)');
    }

    public function testParaphrasesScoreHigherThanUnrelatedSentences(): void
    {
        $a = $this->embed('A man is eating food.');
        $b = $this->embed('A man is eating a piece of bread.');
        $c = $this->embed('The new movie is awesome.');
        $this->assertTrue(self::dot($a, $b) > 0.6, 'paraphrase similarity ' . self::dot($a, $b));
        $this->assertTrue(self::dot($a, $c) < 0.2, 'unrelated similarity ' . self::dot($a, $c));
    }

    public function testHiddenStatesShapesAndLayerNormProperty(): void
    {
        $enc = self::$tokenizer->encode('Hello, world!');
        $states = self::$encoder->hiddenStates($enc->ids);

        $this->assertSame(7, count($states)); // embeddings + 6 layers
        foreach ($states as $s) {
            $this->assertSame([6, 384], $s->shape());
        }
        $this->assertSame($states[6]->toArray(), self::$encoder->forward($enc->ids)->toArray());

        // Layer 0's input equals LayerNorm(word + position + type), computed by hand.
        $x = Operations::add(
            Operations::add(
                self::$model->rowsMatrix('embeddings.word_embeddings.weight', $enc->ids),
                self::$model->rowsMatrix('embeddings.position_embeddings.weight', range(0, 5)),
            ),
            self::$model->rowsMatrix('embeddings.token_type_embeddings.weight', array_fill(0, 6, 0)),
        );
        $h0 = Operations::layerNorm($x, self::$model->vector('embeddings.LayerNorm.weight'), self::$model->vector('embeddings.LayerNorm.bias'), 1e-12);
        $this->assertSame($h0->toArray(), $states[0]->toArray());
    }

    public function testPaddingDoesNotChangeRealTokens(): void
    {
        [$short, $long] = self::$tokenizer->encodeBatch(['Short text.', 'A noticeably longer sentence that forces padding.']);
        $this->assertTrue($short->length() > $short->realLength(), 'the short encoding is padded');

        // Full padded sequence with mask, the way Hugging Face runs a batch.
        $padded = self::$encoder->forward($short->ids, $short->typeIds, $short->attentionMask);
        // Padding stripped before the forward pass.
        $trimmed = self::$encoder->encode($short);

        $this->assertSame([$short->realLength(), 384], $trimmed->shape());
        for ($i = 0; $i < $short->realLength(); $i++) {
            $this->assertFloatsEqual($padded->row($i), $trimmed->row($i), 1e-12, "token {$i}");
        }

        // Ignoring the mask lets [PAD] tokens leak into the result.
        $leaky = self::$encoder->forward($short->ids);
        $this->assertTrue(abs($leaky->get(0, 0) - $trimmed->get(0, 0)) > 1e-6, 'mask must matter');

        $this->assertSame([$long->realLength(), 384], self::$encoder->encode($long)->shape());
    }

    public function testTokenTypeChangesOutput(): void
    {
        $ids = self::$tokenizer->encode('Segment test')->ids;
        $a = self::$encoder->forward($ids, array_fill(0, count($ids), 0));
        $b = self::$encoder->forward($ids, array_fill(0, count($ids), 1));
        $this->assertSame($a->toArray(), self::$encoder->forward($ids)->toArray()); // null = all 0
        $this->assertTrue(abs($a->get(1, 0) - $b->get(1, 0)) > 1e-6);
    }

    public function testDenseLoadedLayerMatchesOrdinaryWeightsOnReuse(): void
    {
        $model = self::$model;
        $p = 'encoder.layer.0.';
        $linear = static fn (string $name): array => [
            $model->matrix("{$p}{$name}.weight"), $model->vector("{$p}{$name}.bias"),
        ];
        $ordinary = new EncoderLayer(
            new Attention(
                ...$linear('attention.self.query'), ...$linear('attention.self.key'), ...$linear('attention.self.value'),
                ...$linear('attention.output.dense'), layerNorm: LayerNorm::fromLoader($model, "{$p}attention.output.LayerNorm"),
                numHeads: $model->config()->numHeads,
            ),
            new FeedForward(
                ...$linear('intermediate.dense'), ...$linear('output.dense'),
                layerNorm: LayerNorm::fromLoader($model, "{$p}output.LayerNorm"),
            ),
        );
        $loaded = self::$encoder->layers[0];
        foreach ([1, 9, 65, 4, 1] as $n) {
            $x = $model->rowsMatrix('embeddings.word_embeddings.weight', range(100, 99 + $n));
            $mask = $n === 65 ? array_map(static fn (int $i): int => (int) ($i % 3 !== 0), range(0, 64)) : null;
            $this->assertSame($ordinary->forward($x, $mask)->data, $loaded->forward($x, $mask)->data);
        }
        $this->assertThrows(InvalidArgumentException::class, fn () => $loaded->forward(Matrix::zeros(4, 383)), 'inner dimensions');
    }

    public function testPositionPrefixMatchesEagerTableAcrossRequests(): void
    {
        $model = self::$model;
        $eager = new Embedding(
            $model,
            $model->matrix('embeddings.position_embeddings.weight'),
            $model->matrix('embeddings.token_type_embeddings.weight'),
            LayerNorm::fromLoader($model, 'embeddings.LayerNorm'),
        );
        $lazy = Embedding::fromLoader($model);
        foreach ([4, 65, 2, 256, 512, 1, 512] as $n) {
            $ids = range(100, 99 + $n);
            $types = array_map(static fn (int $id): int => $id % 2, $ids);
            $this->assertSame($eager->forward($ids, $types)->data, $lazy->forward($ids, $types)->data);
        }
        $this->assertThrows(InvalidArgumentException::class, fn () => $lazy->forward(array_fill(0, 513, 1), array_fill(0, 513, 0)), 'exceed');
    }

    public function testRejectsInvalidInput(): void
    {
        $this->assertThrows(InvalidArgumentException::class, fn () => self::$encoder->forward([]), 'empty');
        $this->assertThrows(InvalidArgumentException::class, fn () => self::$encoder->forward(array_fill(0, 513, 1000)), 'exceed');
        $this->assertThrows(InvalidArgumentException::class, fn () => self::$encoder->forward([101, 102], [0]), 'same length');
        $this->assertThrows(InvalidArgumentException::class, fn () => self::$encoder->forward([101, 102], null, [1]), 'mask length');
        $this->assertThrows(InvalidArgumentException::class, fn () => self::$encoder->forward([101, 30522]), 'out of range');
        $this->assertThrows(InvalidArgumentException::class, fn () => self::$encoder->forward([101, 102], [0, 2]), 'token type');
    }

    /**
     * Sentence embedding: mean of the token states, L2-normalised (what Stage 05 will package).
     *
     * @param string $text Input sentence.
     *
     * @return list<float> Unit-length 384-dimensional vector.
     */
    private function embed(string $text): array
    {
        $h = self::$encoder->encode(self::$tokenizer->encode($text));

        return self::normalise(self::meanRows($h));
    }

    /**
     * Column means of a matrix.
     *
     * @param Matrix $m Input, shape [n, d].
     *
     * @return list<float> Length-d mean vector.
     */
    private static function meanRows(Matrix $m): array
    {
        $sum = array_fill(0, $m->cols, 0.0);
        foreach ($m->data as $row) {
            foreach ($row as $k => $v) {
                $sum[$k] += $v;
            }
        }

        return array_map(static fn ($s) => $s / $m->rows, $sum);
    }

    /**
     * Scale a vector to unit length.
     *
     * @param list<float> $v Input vector.
     *
     * @return list<float> Unit-length vector.
     */
    private static function normalise(array $v): array
    {
        $norm = sqrt(self::dot($v, $v));

        return array_map(static fn ($x) => $x / $norm, $v);
    }

    /**
     * Dot product; equals cosine similarity for unit vectors.
     *
     * @param list<float> $a First vector.
     * @param list<float> $b Second vector.
     *
     * @return float Σ a·b.
     */
    private static function dot(array $a, array $b): float
    {
        $s = 0.0;
        foreach ($a as $k => $v) {
            $s += $v * $b[$k];
        }

        return $s;
    }
}
