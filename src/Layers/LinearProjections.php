<?php

declare(strict_types=1);

namespace MinilmPhp\Layers;

use InvalidArgumentException;
use MinilmPhp\Model\ModelLoader;
use MinilmPhp\Tensor\DenseKernel;
use MinilmPhp\Tensor\Matrix;
use MinilmPhp\Tensor\Operations;
use MinilmPhp\Tensor\ProjectionBlocks;

/** @internal Shared by the two blocks that own encoder projections. */
trait LinearProjections
{
    /** @var array<string, ProjectionBlocks> Only the loader opts in, never a direct constructor. */
    private readonly array $projections;

    /**
     * The constructors still take Matrices. Give them the first physical
     * block of each projection and retain its directory for forward().
     * Ordinary layers, including 48-row weights, have no directory.
     *
     * @return array{array<string, Matrix>, array<string, ProjectionBlocks>}
     */
    private static function loadWeights(ModelLoader $model, int $heads, string ...$names): array
    {
        $stream = $heads > 0 && 48 % $heads === 0 && self::canStream($model, ...$names);
        $weights = $projections = [];
        foreach ($names as $key => $name) {
            if ($stream) {
                $projections[$key] = $model->projectionBlocks("{$name}.weight");
                $weights[$key] = $projections[$key]->blocks[0];
            } else {
                $weights[$key] = $model->matrix("{$name}.weight");
            }
        }

        return [$weights, $projections];
    }

    private static function canStream(ModelLoader $model, string ...$names): bool
    {
        foreach ($names as $name) {
            $shape = $model->shape("{$name}.weight");
            if (count($shape) !== 2 || $shape[0] < 48 || $shape[0] % 48 || $shape[1] < 128
                || $model->shape("{$name}.bias") !== [$shape[0]]) {
                return false;
            }
        }

        return true;
    }

    /** @param list<float> $bias */
    private function linear(Matrix $x, Matrix|ProjectionBlocks $weight, array $bias): Matrix
    {
        if ($weight instanceof Matrix) {
            return Operations::linear($x, $weight, $bias);
        }
        if ($weight->rows !== count($bias)) {
            throw new InvalidArgumentException('linear: mismatched bias length');
        }
        if ($weight->cols !== $x->cols) {
            throw new InvalidArgumentException('linear: mismatched inner dimensions');
        }
        if ($x->rows === 0) {
            return new Matrix([], 0, count($bias));
        }

        return DenseKernel::project($x, $weight, $bias);
    }
}
