<?php

declare(strict_types=1);

namespace MinilmPhp\Tests\Cli;

use MinilmPhp\Cli\EmbeddingStream;
use MinilmPhp\Tasks\Embeddings;
use MinilmPhp\Tests\SharedModel;
use MinilmPhp\Tests\TestCase;

final class EmbeddingStreamTest extends TestCase
{
    private function command(string $input, array $args = [], array $settings = []): array
    {
        $cmd = [PHP_BINARY, '-d', 'memory_limit=1G', '-d', 'serialize_precision=3'];
        foreach (['opcache.enable_cli', 'opcache.jit', 'opcache.jit_buffer_size', 'opcache.restrict_api', 'disable_functions'] as $key) {
            array_push($cmd, '-d', $key . '=' . ini_get($key));
        }
        $dir = $this->tempDir();
        file_put_contents("$dir/in", $input);
        $proc = proc_open([...$cmd, ...$settings, 'bin/minilm-embed', ...$args], [
            ['file', "$dir/in", 'r'], ['file', "$dir/out", 'w'], ['file', "$dir/err", 'w'],
        ], $pipes, dirname(__DIR__, 2));
        return [proc_close($proc), file_get_contents("$dir/out"), file_get_contents("$dir/err")];
    }

    public function testOrderAndExactFormats(): void
    {
        [$status, $out] = $this->command("Café\r\n\nlast");
        $this->assertSame(0, $status);
        $expected = SharedModel::model()->embedMany(['Café', '', 'last']);
        $this->assertSame($expected, array_map('json_decode', explode("\n", rtrim($out))));
        [$status, $out] = $this->command("\"a\\nb\"\n\"\"\n", ['--jsonl', '--binary']);
        $this->assertSame(0, $status);
        $this->assertSame(Embeddings::toBinary(SharedModel::model()->embed("a\nb")) . Embeddings::toBinary($expected[1]), $out);
    }

    public function testInvalidRecordStopsOutput(): void
    {
        foreach ([["ok\n\xff\nlater", []], ["\"ok\"\nnull\n", ['--jsonl']], ["\"ok\"\n{", ['--jsonl']]] as [$input, $args]) {
            [$status, $out, $err] = $this->command($input, $args);
            $this->assertTrue($status !== 0);
            $this->assertSame(1, substr_count($out, "\n"));
            $this->assertTrue(str_contains($err, 'line 2'));
        }
    }

    public function testStartupAndEmptyInput(): void
    {
        [$status, $out, $err] = $this->command('', [], ['-d', 'memory_limit=128M']);
        $this->assertTrue($status !== 0 && $out === '' && str_contains($err, '-d memory_limit=1G'));
        [$status, $out, $err] = $this->command('', [], ['-d', 'memory_limit=-1', '-d', 'opcache.enable_cli=0']);
        $this->assertSame([0, ''], [$status, $out]);
        $this->assertSame(1, substr_count($err, "\n"));
        $this->assertTrue(str_contains($err, '-d opcache.jit=tracing'));
    }

    public function testWorkerArgumentsAndFallback(): void
    {
        foreach (['', '0', '-1', '+2', '1.5', '65', '2x', '9999999999999999999'] as $bad) {
            [$status, $out, $err] = $this->command('', ['--workers', $bad]);
            $this->assertTrue($status === 2 && $out === '' && str_contains($err, '--workers'));
        }
        foreach ([['--workers'], ['--workers', '2', '--workers', '3']] as $args) {
            $this->assertSame(2, $this->command('', $args)[0]);
        }
        $default = $this->command("test\n");
        $this->assertSame($default, $this->command("test\n", ['--workers', '1']));
        foreach (['pcntl_fork', 'posix_kill', 'stream_socket_pair'] as $disabled) {
            [$status, $out, $err] = $this->command("test\n", ['--workers', '2'], ['-d', 'disable_functions=' . trim(ini_get('disable_functions') . ',' . $disabled, ',')]);
            $this->assertSame([0, $default[1]], [$status, $out]);
            $this->assertTrue(str_contains($err, 'using one worker'));
        }
    }

    public function testParallelFormatsAndOrder(): void
    {
        if (!\MinilmPhp\Cli\WorkerPool::available()) {
            $this->skip('Optional process control unavailable');
        }
        $texts = [str_repeat('the ', 260), '', "Café\nlast", 'short'];
        $expected = SharedModel::model()->embedMany($texts);
        $input = implode("\n", array_map('json_encode', $texts));
        [$status, $out] = $this->command($input, ['--jsonl', '--workers', '10']);
        $this->assertSame(0, $status);
        $this->assertSame($expected, array_map('json_decode', explode("\n", rtrim($out))));
        [$status, $out] = $this->command($input, ['--workers', '2', '--binary', '--jsonl']);
        $this->assertSame(0, $status);
        $this->assertSame(implode('', array_map(Embeddings::toBinary(...), $expected)), $out);
        $this->assertSame([0, ''], array_slice($this->command('', ['--workers', '2']), 0, 2));
        $plain = "\r\n" . str_repeat(' ', 131072) . "hello\nlast";
        $this->assertSame($this->command($plain), $this->command($plain, ['--workers', '2']));
        foreach ([["ok\n\xff\nmore", []], ["\"ok\"\nnull\n", ['--jsonl']]] as [$input, $args]) {
            [$status, $out, $err] = $this->command($input, ['--workers', '2', ...$args]);
            $this->assertTrue($status !== 0 && str_contains($err, 'line 2'));
            $this->assertSame(1, substr_count($out, "\n"));
        }
    }

    public function testBoundedStream(): void
    {
        $in = tmpfile();
        $out = tmpfile();
        for ($i = 0; $i < 100000; ++$i) {
            fwrite($in, "$i\n");
        }
        rewind($in);
        $calls = 0;
        $start = memory_get_usage();
        $stub = static function (string $s) use (&$calls, $start, $out): array {
            if ((string) $calls !== $s || ftell($out) !== 4 * $calls || memory_get_usage() > $start + 262144) {
                throw new \RuntimeException('Unexpected buffering or record order');
            }
            ++$calls;
            return [1.0];
        };
        EmbeddingStream::run($in, $out, $stub, false, true);
        $this->assertSame(100000, $calls);
        $this->assertSame(400000, ftell($out));
    }
}
