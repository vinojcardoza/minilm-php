<?php

declare(strict_types=1);

namespace MinilmPhp\Cli;

use MinilmPhp\Tasks\Embeddings;
use RuntimeException;
use Throwable;

/** @internal */
final class EmbeddingStream
{
    public static function record(string $line, callable $embed, bool $jsonl, bool $binary): string
    {
        $text = $jsonl ? json_decode($line, false, 512, JSON_THROW_ON_ERROR)
            : preg_replace('/\r?\n\z/', '', $line);
        if (!is_string($text) || !mb_check_encoding($text, 'UTF-8')) {
            throw new RuntimeException('Expected a UTF-8 string');
        }
        $vector = $embed($text);
        return $binary ? Embeddings::toBinary($vector)
            : json_encode($vector, JSON_THROW_ON_ERROR | JSON_PRESERVE_ZERO_FRACTION) . "\n";
    }

    /** @param callable(string): list<float> $embed */
    public static function run($input, $output, callable $embed, bool $jsonl, bool $binary): void
    {
        for ($number = 1; ; ++$number) {
            try {
                $line = fgets($input);
                if ($line === false) {
                    if (feof($input)) {
                        return;
                    }
                    throw new RuntimeException('Cannot read input');
                }
                $bytes = self::record($line, $embed, $jsonl, $binary);
                for ($offset = 0; $offset < strlen($bytes); $offset += $written) {
                    $written = @fwrite($output, substr($bytes, $offset));
                    if (!$written) {
                        throw new RuntimeException('Cannot write output');
                    }
                }
            } catch (Throwable $e) {
                throw new RuntimeException("line $number: " . $e->getMessage(), 0, $e);
            }
        }
    }
}
