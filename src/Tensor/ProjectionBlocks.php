<?php

declare(strict_types=1);

namespace MinilmPhp\Tensor;

use InvalidArgumentException;

/**
 * @internal A projection split only between groups of 48 outputs.
 *
 * Each block is a rectangular Matrix of 48 streams. The directory repeats
 * references to the block, not the floats. Both tile widths divide 48, so
 * a tile needs one directory lookup and one common offset.
 */
final readonly class ProjectionBlocks
{
    /** @var list<Matrix> Block for each group of 48 outputs. */
    public array $blocks;

    /** @var list<int> First input column within that block's streams. */
    public array $offsets;

    public int $rows;

    /** @param non-empty-list<Matrix> $parts */
    public function __construct(array $parts, public int $cols)
    {
        $blocks = $offsets = [];
        foreach ($parts as $part) {
            if ($part->rows !== 48 || $cols <= 0 || $part->cols <= 0 || $part->cols % $cols !== 0) {
                throw new InvalidArgumentException('Invalid projection block shape');
            }
            for ($k = 0; $k < $part->cols; $k += $cols) {
                $blocks[] = $part;
                $offsets[] = $k;
            }
        }
        if (!$blocks) {
            throw new InvalidArgumentException('Empty projection');
        }
        $this->blocks = $blocks;
        $this->offsets = $offsets;
        $this->rows = count($blocks) * 48;
    }
}
