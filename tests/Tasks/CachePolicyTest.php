<?php

declare(strict_types=1);

namespace MinilmPhp\Tests\Tasks;

use MinilmPhp\Tests\TestCase;

final class CachePolicyTest extends TestCase
{
    public function testCountedCachePolicy(): void
    {
        // Isolate the counting stand-in for the final MiniLM class from the real model.
        $cmd = [PHP_BINARY];
        foreach (['memory_limit', 'opcache.enable_cli', 'opcache.jit', 'opcache.jit_buffer_size', 'opcache.restrict_api', 'disable_functions'] as $key) {
            array_push($cmd, '-d', $key . '=' . ini_get($key));
        }
        $cmd[] = __DIR__ . '/cache-policy.php';
        $process = proc_open($cmd, [1 => ['pipe', 'w'], 2 => ['redirect', 1]], $pipes);
        $output = stream_get_contents($pipes[1]);
        fclose($pipes[1]);
        $this->assertSame(0, proc_close($process), $output);
        $this->assertSame("OK\n", $output);
    }
}
