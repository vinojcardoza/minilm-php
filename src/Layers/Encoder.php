<?php

declare(strict_types=1);

namespace MinilmPhp\Layers;

use InvalidArgumentException;
use MinilmPhp\Model\ModelConfig;
use MinilmPhp\Model\ModelLoader;
use MinilmPhp\Tensor\Matrix;
use MinilmPhp\Tokenizer\Encoding;

/**
 * The complete BERT encoder: embeddings followed by the stack of encoder layers.
 *
 *   token ids ──▶ Embedding ──▶ layer 0 ──▶ … ──▶ layer 5 ──▶ hidden states [N, 384]
 *
 * The output is one contextual 384-dimensional vector per token (Hugging
 * Face's last_hidden_state). Stage 05 pools these into a sentence embedding.
 *
 * Loading keeps MiniLM's encoder weights in memory (about 215 MB on 64-bit PHP);
 * create one Encoder and reuse it.
 */
final readonly class Encoder
{
    /**
     * @param ModelConfig        $config    Architecture settings.
     * @param Embedding          $embedding Input embedding layer.
     * @param list<EncoderLayer> $layers    Encoder layers, in order.
     */
    public function __construct(
        public ModelConfig $config,
        public Embedding $embedding,
        public array $layers,
    ) {
    }

    /**
     * Load the embedding layer and every encoder layer.
     *
     * @param ModelLoader $model Converted weights.
     *
     * @return self The encoder.
     */
    public static function fromLoader(ModelLoader $model): self
    {
        $layers = [];
        for ($l = 0; $l < $model->config()->numLayers; $l++) {
            $layers[] = EncoderLayer::fromLoader($model, $l);
        }

        return new self($model->config(), Embedding::fromLoader($model), $layers);
    }

    /**
     * Final hidden states for a token sequence, exactly as BertModel computes them.
     *
     * Padded positions (mask 0) are computed too but never influence real
     * tokens; their rows are meaningless and should be ignored by pooling.
     *
     * @param list<int>      $ids           Token ids, including [CLS] and [SEP].
     * @param list<int>|null $typeIds       Segment ids; null means all 0.
     * @param list<int>|null $attentionMask 1 = real token, 0 = padding; null means all real.
     *
     * @return Matrix Hidden states, shape [count($ids), hidden].
     *
     * @throws InvalidArgumentException If the sequence is empty, too long, or the lists differ in length.
     */
    public function forward(array $ids, ?array $typeIds = null, ?array $attentionMask = null): Matrix
    {
        return $this->run($ids, $typeIds, $attentionMask, false)[0];
    }

    /**
     * Final hidden states for a tokenized text, without wasting work on padding.
     *
     * Padding added by Tokenizer::encodeBatch() is trailing and masked out, so it
     * cannot affect the real tokens; it is dropped before the forward pass. The
     * result equals the real-token rows of forward() with the full mask, which the
     * tests verify.
     *
     * @param Encoding $encoding Output of Tokenizer::encode() or encodeBatch().
     *
     * @return Matrix Hidden states of the real tokens only, shape [realLength, hidden].
     *
     * @throws InvalidArgumentException If the encoding is empty or too long.
     */
    public function encode(Encoding $encoding): Matrix
    {
        $n = $encoding->realLength();

        return $this->forward(
            array_slice($encoding->ids, 0, $n),
            array_slice($encoding->typeIds, 0, $n),
        );
    }

    /**
     * The hidden states after the embeddings and after every layer.
     *
     * Useful for debugging and for comparing intermediate values with a
     * reference implementation (Hugging Face's output_hidden_states=True).
     *
     * @param list<int>      $ids           Token ids, including [CLS] and [SEP].
     * @param list<int>|null $typeIds       Segment ids; null means all 0.
     * @param list<int>|null $attentionMask 1 = real token, 0 = padding; null means all real.
     *
     * @return list<Matrix> num_layers + 1 matrices: index 0 is the embedding output,
     *                      index L the output of layer L − 1; each [count($ids), hidden].
     *
     * @throws InvalidArgumentException If the sequence is empty, too long, or the lists differ in length.
     */
    public function hiddenStates(array $ids, ?array $typeIds = null, ?array $attentionMask = null): array
    {
        return $this->run($ids, $typeIds, $attentionMask, true);
    }

    /** @return list<Matrix> All states for inspection, or just the final state for inference. */
    private function run(array $ids, ?array $typeIds, ?array $attentionMask, bool $keepStates): array
    {
        $n = count($ids);
        if ($n === 0) {
            throw new InvalidArgumentException('Encoder: the token sequence is empty');
        }
        $typeIds ??= array_fill(0, $n, 0);
        if ($attentionMask !== null) {
            if (count($attentionMask) !== $n) {
                throw new InvalidArgumentException('Encoder: attention mask length does not match the token count');
            }
            if (!in_array(0, $attentionMask, false)) {
                $attentionMask = null; // nothing masked: skip the per-element mask checks
            }
        }

        $x = $this->embedding->forward(array_values($ids), array_values($typeIds));
        $states = [];
        foreach ($this->layers as $layer) {
            if ($keepStates) {
                $states[] = $x;
            }
            $x = $layer->forward($x, $attentionMask);
        }
        $states[] = $x;

        return $states;
    }
}
