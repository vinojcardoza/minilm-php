<?php

declare(strict_types=1);

use MinilmPhp\Tasks\Embeddings;
use MinilmPhp\Tasks\Similarity;

require dirname(__DIR__, 2) . '/vendor/autoload.php';

final class CountingModel
{
    public int $calls = 0;
    public int $queries = 0;

    public function embed(string $text): array
    {
        ++$this->calls;
        if ($text === 'query') ++$this->queries;
        if ($text === 'fail') throw new RuntimeException('inference failed');

        return self::vector($text);
    }

    public static function vector(string $text): array
    {
        return [(float) crc32($text), 1.0];
    }
}

class_alias(CountingModel::class, MinilmPhp\Model\MiniLM::class);
function check(bool $ok, string $message): void
{
    if (!$ok) throw new LogicException($message);
}

$model = new CountingModel();
$keys = new ReflectionProperty(Embeddings::class, 'cache');
foreach ([0, 1, 2, 3, 10, 100, 999, 1000, 1001, 2000, 2001] as $size) {
    foreach ([$size - 1, $size, $size + 1, 2 * $size] as $n) {
        if ($n < 0) continue;
        $cache = new Embeddings($model, $size);
        $docs = $n ? array_map('strval', range(1, $n)) : [];
        foreach ([$docs, $docs, array_reverse($docs)] as $i => $batch) {
            $model->calls = 0;
            check($cache->embedMany($batch) === array_map(CountingModel::vector(...), $batch), 'vector order');
            check($model->calls === ($i ? max(0, $n - $size) : $n), "calls $size/$n/$i");
            check($cache->cacheCount() === min($n, $size), 'capacity');
        }
    }
}
$cache = new Embeddings($model, 2);
$cache->embedMany(['a', 'b', 'a']);
check(array_keys($keys->getValue($cache)) === ['b', 'a'], 'fitting duplicates update recency');
$cache->embed('b');
$cache->embed('c');
check(array_keys($keys->getValue($cache)) === ['b', 'c'], 'single LRU');
try {
    $cache->embedMany(['c', 'x', 'fail', 'z']);
    throw new LogicException('exception swallowed');
} catch (RuntimeException $e) {
    check($e->getMessage() === 'inference failed', 'exception changed');
}
check(array_keys($keys->getValue($cache)) === ['b', 'c'], 'partial admission');
$docs = ['', '0', '00', '-1', '+1', '1', '雪', "a\0b", 'a', 'a', '', '0'];
foreach ([0, 1, 2, 20] as $size) {
    $cache = new Embeddings($model, $size);
    $model->calls = 0;
    $vectors = $cache->embedMany($docs);
    check($vectors === array_map(CountingModel::vector(...), $docs), 'keys');
    check($model->calls === ($size ? 9 : 12), 'duplicate reuse');
    $vectors[0][0] = -1.0;
    check($vectors[10] === CountingModel::vector(''), 'copy on write');
    check($cache->cacheCount() <= $size, 'disabled or bounded');
}
$a = array_map('strval', range(1, 2000));
$b = array_map('strval', range(2001, 4000));
$cache = new Embeddings($model);
$rank = new Similarity($cache);
for ($i = 0; $i < 5; ++$i) {
    $model->calls = $model->queries = 0;
    $result = $rank->rank('query', $a);
    if (!$i) $expected = $result;
    check($expected === $result, 'full rank');
    check($model->calls - $model->queries === ($i ? 1001 : 2000), '999 document hits');
    check($cache->cacheCount() === 1000, 'query shares capacity');
}
check($rank->rank('query', $a, 10) === array_slice($expected, 0, 10), 'top K');
$ties = $rank->rank('query', ['query', 'query', 'query']);
check(array_column($ties, 'index') === [0, 1, 2], 'stable ties');
$cache = new Embeddings($model);
foreach ([$a, $b, $a, $b, $a, $b] as $i => $batch) {
    $model->calls = 0;
    $cache->embedMany($batch);
    check($model->calls === ($i < 2 ? 2000 : 1500), 'alternating scans');
}
$hot = array_slice($b, 0, 10);
$cache->embedMany($hot);
$cache->embedMany($a);
$model->calls = 0;
$cache->embedMany($hot);
check(!$model->calls, 'hot set lost');
$cache->embedMany($a);
$cache->embedMany($a);
$model->calls = 0;
$cache->embedMany($hot);
check($model->calls === 10, 'stale set pinned');
$shuffled = (new Random\Randomizer(new Random\Engine\Mt19937(93)))->shuffleArray($a);
check($cache->embedMany($shuffled) === array_map(CountingModel::vector(...), $shuffled), 'shuffle');
$cache = new Embeddings($model, 10);
for ($i = 0; $i < 2000; ++$i) {
    $cache->embedMany(array_map('strval', range(50 * $i, 50 * $i + 49)));
    check($cache->cacheCount() === 10, 'turnover');
    if ($i === 99) $live = memory_get_usage();
}
check(memory_get_usage() - $live < 65536, 'retained scan metadata');
echo "OK\n";
