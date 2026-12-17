<?php

declare(strict_types=1);

namespace MinilmPhp\Tasks;

use InvalidArgumentException;
use MinilmPhp\Tensor\Vector;

/**
 * Comparing texts by meaning: similarity scores and semantic search.
 *
 * Scores are cosine similarities in [−1, 1]: around 0.6–1.0 for paraphrases,
 * around 0–0.2 for unrelated texts with this model.
 *
 * Static methods work on vectors you already have (e.g. loaded from a
 * database with Embeddings::fromBinary()); instance methods take texts and
 * embed them through an Embeddings service.
 *
 * Example:
 *
 *   $similarity = new Similarity($embeddings);
 *   $similarity->compare('The weather is lovely today.', "It's so sunny outside!");   // 0.666
 *   $similarity->rank('A man is eating pasta.', $documents, topK: 3);
 */
final class Similarity
{
    /**
     * @param Embeddings $embeddings Service used to embed texts.
     */
    public function __construct(private readonly Embeddings $embeddings)
    {
    }

    /**
     * Cosine similarity of two texts.
     *
     * @param string $a First text.
     * @param string $b Second text.
     *
     * @return float Similarity in [−1, 1].
     */
    public function compare(string $a, string $b): float
    {
        return self::cosine($this->embeddings->embed($a), $this->embeddings->embed($b));
    }

    /**
     * Rank documents by similarity to a query (semantic search).
     *
     * @param string       $query     Search text.
     * @param list<string> $documents Candidate texts.
     * @param int|null     $topK      Return only the best $topK; null returns all.
     *
     * @return list<array{index: int, text: string, score: float}> Best first; index is the position in $documents.
     */
    public function rank(string $query, array $documents, ?int $topK = null): array
    {
        $documents = array_values($documents);
        $hits = self::search($this->embeddings->embed($query), $this->embeddings->embedMany($documents), $topK);

        return array_map(
            static fn (array $hit): array => ['index' => $hit['index'], 'text' => $documents[$hit['index']], 'score' => $hit['score']],
            $hits,
        );
    }

    /**
     * Cosine similarity of two vectors (normalised or not).
     *
     * @param list<float> $a First embedding.
     * @param list<float> $b Second embedding, same length.
     *
     * @return float Similarity in [−1, 1].
     *
     * @throws InvalidArgumentException If the lengths differ.
     */
    public static function cosine(array $a, array $b): float
    {
        return Vector::cosine($a, $b);
    }

    /**
     * All pairwise similarities, like sentence-transformers' model.similarity(e, e).
     *
     * @param list<list<float>> $vectors Embeddings.
     *
     * @return list<list<float>> Symmetric matrix: [i][j] = cosine(vectors[i], vectors[j]), 1 on the diagonal.
     *
     * @throws InvalidArgumentException If the vectors differ in length.
     */
    public static function matrix(array $vectors): array
    {
        $vectors = array_map(Vector::normalize(...), array_values($vectors));
        $n = count($vectors);
        $out = array_fill(0, $n, array_fill(0, $n, 0.0));
        for ($i = 0; $i < $n; $i++) {
            $out[$i][$i] = Vector::norm($vectors[$i]) > 0 ? 1.0 : 0.0;
            for ($j = $i + 1; $j < $n; $j++) {
                $out[$i][$j] = $out[$j][$i] = Vector::dot($vectors[$i], $vectors[$j]);
            }
        }

        return $out;
    }

    /**
     * Find the corpus vectors most similar to a query vector.
     *
     * A linear scan: fine for thousands of vectors; use a vector database for millions.
     *
     * @param list<float>       $query  Query embedding.
     * @param list<list<float>> $corpus Candidate embeddings.
     * @param int|null          $topK   Return only the best $topK; null returns all.
     *
     * @return list<array{index: int, score: float}> Best first; ties keep corpus order.
     *
     * @throws InvalidArgumentException If $topK is negative or vector lengths differ.
     */
    public static function search(array $query, array $corpus, ?int $topK = null): array
    {
        if ($topK !== null && $topK < 0) {
            throw new InvalidArgumentException('topK must be ≥ 0');
        }
        if (!$corpus) {
            return [];
        }

        // For large K, sorting once beats maintaining and draining a heap.
        $heap = $topK > 0 && $topK <= intdiv(count($corpus), 4) ? new \SplMinHeap() : null;
        $hits = [];
        $queryNorm = Vector::norm($query);
        $i = -1;
        foreach ($corpus as $vector) {
            ++$i;
            // Match Vector::cosine: only dot validates lengths, even for K = 0.
            $den = $queryNorm * Vector::norm($vector);
            $score = $den > 0.0 ? Vector::dot($query, $vector) / $den : 0.0;
            if ($topK === 0) {
                continue;
            }
            if ($heap === null) {
                $hits[] = ['index' => $i, 'score' => $score];
                continue;
            }
            if (is_nan($score)) {
                // NaN has no consistent heap order. Reproduce the original usort.
                return array_slice(self::search($query, $corpus), 0, $topK);
            }
            // Lexicographic minimum: lowest score, latest position on ties.
            if ($i >= $topK) {
                if ($score <= $heap->top()[0]) {
                    continue;
                }
                $heap->extract();
            }
            $heap->insert([$score, -$i]);
        }
        if ($heap !== null) {
            foreach ($heap as [$score, $negativeIndex]) {
                $hits[] = ['index' => -$negativeIndex, 'score' => $score];
            }

            return array_reverse($hits);
        }
        // Stable sort by descending score (usort is stable since PHP 8.0).
        usort($hits, static fn (array $a, array $b): int => $b['score'] <=> $a['score']);

        return $topK === null ? $hits : array_slice($hits, 0, $topK);
    }
}
