<?php

declare(strict_types=1);

namespace MinilmPhp\Cli;

use MinilmPhp\Model\MiniLM;
use RuntimeException;
use Throwable;

/** @internal CLI only. One request per socket, at most 16N outstanding lines. */
final class WorkerPool
{
    private array $children = [];
    private array $sockets = [];
    private int $signal = 0;

    public static function available(): bool
    {
        foreach (['pcntl_fork', 'pcntl_waitpid', 'pcntl_signal', 'pcntl_async_signals',
            'pcntl_get_last_error', 'pcntl_wifexited', 'pcntl_wexitstatus', 'posix_kill', 'stream_socket_pair',
            'stream_select', 'stream_set_blocking'] as $function) {
            if (!function_exists($function)) {
                return false;
            }
        }
        return defined('STREAM_PF_UNIX');
    }

    public function run(MiniLM $model, int $count, bool $jsonl, bool $binary): void
    {
        $model->embed('Hello!');
        $model->embed(str_repeat('the ', 62));
        pcntl_async_signals(true);
        foreach ([SIGINT, SIGTERM] as $sig) {
            pcntl_signal($sig, function (int $signal) { $this->signal = $signal; }, false);
        }
        pcntl_signal(SIGPIPE, SIG_IGN);
        $done = false;
        $inputBlocking = stream_get_meta_data(STDIN)['blocked'] ?? true;
        $outputBlocking = stream_get_meta_data(STDOUT)['blocked'] ?? true;
        try {
            for ($i = 0; $i < $count; ++$i) {
                $this->checkSignal();
                $pair = stream_socket_pair(STREAM_PF_UNIX, STREAM_SOCK_STREAM, 0);
                if (!$pair) {
                    throw new RuntimeException('Cannot create worker socket');
                }
                [$parent, $child] = $pair;
                $pid = pcntl_fork();
                if ($pid === 0) {
                    // Never run parent cleanup in a child.
                    try {
                        pcntl_signal(SIGTERM, SIG_DFL);
                        pcntl_signal(SIGINT, SIG_DFL);
                        fclose($parent);
                        foreach ($this->sockets as $socket) {
                            fclose($socket);
                        }
                        $model->encoder()->embedding->reopenAfterFork();
                        self::serve($child, $model, $jsonl, $binary);
                        exit(0);
                    } catch (Throwable $e) {
                        fwrite(STDERR, 'worker: ' . $e->getMessage() . "\n");
                        exit(1);
                    }
                }
                fclose($child);
                if ($pid < 0) {
                    throw new RuntimeException('Cannot fork worker');
                }
                $this->children[] = $pid;
                $this->sockets[] = $parent;
            }
            foreach ([STDIN, STDOUT, ...$this->sockets] as $stream) {
                if (!stream_set_blocking($stream, false)) {
                    throw new RuntimeException('Cannot set nonblocking mode');
                }
            }
            $this->dispatch($count);
            $done = true;
        } finally {
            stream_set_blocking(STDIN, $inputBlocking);
            stream_set_blocking(STDOUT, $outputBlocking);
            foreach ($this->sockets as $socket) {
                fclose($socket);
            }
            if (!$done) {
                foreach ($this->children as $pid) {
                    posix_kill($pid, SIGKILL);
                }
            }
            $failed = false;
            foreach ($this->children as $pid) {
                do {
                    $result = pcntl_waitpid($pid, $status);
                } while ($result < 0 && pcntl_get_last_error() === PCNTL_EINTR);
                if ($result !== $pid || !pcntl_wifexited($status) || pcntl_wexitstatus($status) !== 0) {
                    $failed = true;
                }
            }
            if ($done && $failed) {
                throw new RuntimeException('Worker failed during shutdown');
            }
        }
        $this->checkSignal();
    }

    private function checkSignal(): void
    {
        if ($this->signal) {
            throw new RuntimeException("Interrupted by signal {$this->signal}");
        }
    }

    private static function serve($socket, MiniLM $model, bool $jsonl, bool $binary): void
    {
        while (($line = fgets($socket)) !== false) {
            try {
                $bytes = EmbeddingStream::record($line, $model->embed(...), $jsonl, $binary);
            } catch (Throwable $e) {
                // A zero-length frame reports a failed record in input order.
                fwrite(STDERR, 'worker: ' . $e->getMessage() . "\n");
                $bytes = '';
            }
            $frame = pack('N', strlen($bytes)) . $bytes;
            for ($offset = 0; $offset < strlen($frame); $offset += $written) {
                $written = @fwrite($socket, substr($frame, $offset));
                if (!$written) {
                    throw new RuntimeException('Cannot send worker result');
                }
            }
        }
    }

    private function dispatch(int $count): void
    {
        $next = $issued = 1;
        $jobs = $pending = $replies = $ready = [];
        $input = '';
        $eof = false;
        while (!$eof || $input !== '' || $issued !== $next) {
            $this->checkSignal();
            $read = $this->sockets;
            $write = [];
            while ($issued - $next < 16 * $count && count($jobs) < $count) {
                $end = strpos($input, "\n");
                if ($end === false && !$eof) {
                    $read['stdin'] = STDIN;
                    break;
                }
                if ($input === '') {
                    break;
                }
                $id = array_key_first(array_diff_key($this->sockets, $jobs));
                $jobs[$id] = $issued++;
                // Preserve an unterminated final CR by adding a full CRLF delimiter.
                $pending[$id] = $end === false ? $input . "\r\n" : substr($input, 0, $end + 1);
                $input = $end === false ? '' : substr($input, $end + 1);
                $replies[$id] = '';
            }
            foreach ($pending as $id => $_) {
                $write[$id] = $this->sockets[$id];
            }
            if (isset($ready[$next])) {
                if ($ready[$next] === '') {
                    throw new RuntimeException("line $next: worker failed");
                }
                $write['stdout'] = STDOUT;
            }
            $except = null;
            if (@stream_select($read, $write, $except, 1) === false) {
                $this->checkSignal();
                throw new RuntimeException('Worker select failed');
            }
            foreach ($read as $id => $socket) {
                $chunk = @fread($socket, 16384);
                if ($id === 'stdin') {
                    if ($chunk === false) {
                        throw new RuntimeException("line $issued: input failed");
                    }
                    $input .= $chunk;
                    $eof = feof(STDIN);
                    continue;
                }
                $line = $jobs[$id] ?? $issued;
                if ($chunk === false || feof($socket) || !isset($jobs[$id])) {
                    throw new RuntimeException("line $line: worker failed");
                }
                $replies[$id] .= $chunk;
                if (strlen($replies[$id]) >= 4 && strlen($replies[$id]) === 4 + unpack('N', $replies[$id])[1]) {
                    $ready[$line] = substr($replies[$id], 4);
                    if ($ready[$line] === '') {
                        $eof = true;
                        $input = '';
                    }
                    unset($jobs[$id], $replies[$id]);
                }
            }
            foreach ($write as $id => $socket) {
                $stdout = $id === 'stdout';
                $line = $stdout ? $next : $jobs[$id];
                $bytes = $stdout ? $ready[$line] : $pending[$id];
                $written = @fwrite($socket, substr($bytes, 0, 16384));
                if ($written === false || ($written === 0 && feof($socket))) {
                    throw new RuntimeException("line $line: write failed");
                }
                if ($stdout) {
                    if ($written === strlen($bytes)) {
                        unset($ready[$next++]);
                    } else {
                        $ready[$line] = substr($bytes, $written);
                    }
                } elseif ($written === strlen($bytes)) {
                    unset($pending[$id]);
                } else {
                    $pending[$id] = substr($bytes, $written);
                }
            }
        }
    }
}
