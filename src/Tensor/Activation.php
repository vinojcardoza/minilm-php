<?php

declare(strict_types=1);

namespace MinilmPhp\Tensor;

/**
 * Activation functions, and the error function they need.
 *
 * BERT's feed-forward block uses the exact GELU,
 *
 *   gelu(x) = x · Φ(x) = ½ · x · (1 + erf(x / √2)),
 *
 * not the tanh approximation. config.json says "hidden_act": "gelu", which
 * Hugging Face maps to the erf form. PHP has no built-in erf(), so it is
 * implemented here to full double precision (~1e-15 error).
 *
 * Two implementations, giving the same results to ~1e-15:
 *
 *   erfReference()  Taylor series / continued fraction. Simple and clearly
 *                   correct, but ~25 loop iterations per call.
 *   erf()           Looks up the nearest point of a 1/32-spaced grid and evaluates
 *                   a 10-term Taylor polynomial around it. About 2–4× faster;
 *                   used by gelu(), which runs ~150,000 times per forward pass.
 *                   The table is built once, from erfReference().
 */
final class Activation
{
    /** 1/√2, the input scaling inside GELU. */
    private const INV_SQRT2 = 0.70710678118654752440;

    /** 2/√π, the derivative of erf at 0. */
    private const TWO_OVER_SQRT_PI = 1.12837916709551257390;

    /** Below this |x|, erfReference uses its Taylor series; above, a continued fraction for erfc. */
    private const SERIES_LIMIT = 2.5;

    /** For |x| at or above this, erfc(x) < 2⁻⁵⁶, so erf(x) rounds to exactly ±1. */
    private const SATURATION = 6.0;

    /** Grid points per unit for the erf() table (spacing 1/32, so |x − x₀| ≤ 1/64). */
    private const GRID = 32;

    /** Taylor terms per grid point; the truncation error is below 1e-17. */
    private const TERMS = 10;

    /**
     * Taylor coefficients of erf around each grid point x₀ = i / GRID:
     * erf(x₀ + d) = Σₙ table[i * TERMS + n] · dⁿ. Keep the coefficients
     * contiguous so the inner loop needn't fetch a PHP array per value.
     *
     * @var list<float>|null
     */
    private static ?array $table = null;

    /**
     * Apply the exact GELU to every element.
     *
     * @param Matrix $a Input, e.g. the intermediate (1,536-wide) feed-forward activations.
     *
     * @return Matrix gelu(a), same shape.
     */
    public static function gelu(Matrix $a): Matrix
    {
        // Read the coefficient table once per matrix, not once per feature.
        $c = self::$table ??= self::buildTable();
        $out = [];
        foreach ($a->data as $ra) {
            $row = [];
            $n = count($ra);
            for ($j = 0; $j < $n; ++$j) {
                $v = $ra[$j];
                $x = $v * self::INV_SQRT2;
                $ax = $x < 0.0 ? -$x : $x;
                if (!($ax < self::SATURATION)) {
                    $row[] = self::geluValue($v); // includes NaN and infinities
                    continue;
                }
                // Inline erf's Horner loop here. The scalar call is expensive
                // over 1,536 features per token. Keep the same evaluation order.
                $i = (int) ($ax * self::GRID + 0.5);
                // GRID is a power of two. Scaling by its reciprocal is exact
                // and avoids the integer result of PHP's division at whole points.
                $d = $ax - $i * (1.0 / self::GRID);
                $p = $i * self::TERMS;
                $r = $c[$p + 8] + $d * $c[$p + 9];
                $r = $c[$p + 7] + $d * $r;
                $r = $c[$p + 6] + $d * $r;
                $r = $c[$p + 5] + $d * $r;
                $r = $c[$p + 4] + $d * $r;
                $r = $c[$p + 3] + $d * $r;
                $r = $c[$p + 2] + $d * $r;
                $r = $c[$p + 1] + $d * $r;
                $r = $c[$p] + $d * $r;
                $row[] = 0.5 * $v * (1.0 + ($x < 0 ? -$r : $r));
            }
            $out[] = $row;
        }

        return new Matrix($out, $a->rows, $a->cols);
    }

    /**
     * Exact GELU of one value.
     *
     * @param float $x Input value.
     *
     * @return float ½ · x · (1 + erf(x / √2)).
     */
    public static function geluValue(float $x): float
    {
        return 0.5 * $x * (1.0 + self::erf($x * self::INV_SQRT2));
    }

    /**
     * The Gauss error function, fast table-driven version.
     *
     * Finds the nearest grid point x₀ (spacing 1/32) and evaluates the 10-term
     * Taylor polynomial of erf around it with Horner's rule. Uses erf(−x) = −erf(x)
     * for negative input.
     *
     * @param float $x Any real number; NaN gives NaN.
     *
     * @return float erf(x), in [−1, 1].
     */
    public static function erf(float $x): float
    {
        $ax = $x < 0 ? -$x : $x;
        if (!($ax < self::SATURATION)) { // also catches NaN
            return is_nan($x) ? NAN : ($x > 0 ? 1.0 : -1.0);
        }

        $c = self::$table ??= self::buildTable();
        $i = (int) ($ax * self::GRID + 0.5);          // nearest grid point
        $d = $ax - $i * (1.0 / self::GRID);           // |d| ≤ 1/64
        $p = $i * self::TERMS;

        // Horner's rule over the 10 coefficients, unrolled.
        $r = $c[$p + 8] + $d * $c[$p + 9];
        $r = $c[$p + 7] + $d * $r;
        $r = $c[$p + 6] + $d * $r;
        $r = $c[$p + 5] + $d * $r;
        $r = $c[$p + 4] + $d * $r;
        $r = $c[$p + 3] + $d * $r;
        $r = $c[$p + 2] + $d * $r;
        $r = $c[$p + 1] + $d * $r;
        $r = $c[$p] + $d * $r;

        return $x < 0 ? -$r : $r;
    }

    /**
     * The Gauss error function, erf(x) = (2/√π) ∫₀ˣ e^(−t²) dt; reference version.
     *
     * - |x| < 2.5:  Maclaurin series
     *               erf(x) = (2/√π) Σₙ (−1)ⁿ x^(2n+1) / (n! (2n+1)),
     *               summed until terms stop changing the result (≤ 40 terms).
     * - |x| ≥ 2.5:  erf(x) = 1 − erfc(x), with erfc from its continued fraction
     *               (see erfcContinuedFraction()); the series would lose
     *               digits to cancellation here.
     * - |x| ≥ 6:    ±1 exactly in double precision.
     *
     * @param float $x Any real number; NaN gives NaN.
     *
     * @return float erf(x), in [−1, 1].
     */
    public static function erfReference(float $x): float
    {
        if (is_nan($x)) {
            return NAN;
        }
        $ax = abs($x);

        if ($ax < self::SERIES_LIMIT) {
            // term_n = (−1)ⁿ x^(2n+1) / n!, built incrementally from term_{n−1}.
            $x2 = $x * $x;
            $term = $x;
            $sum = $x;
            for ($n = 1; $n < 60; $n++) {
                $term *= -$x2 / $n;
                $add = $term / (2 * $n + 1);
                $sum += $add;
                if (abs($add) <= 1e-17 * abs($sum)) {
                    break;
                }
            }

            return self::TWO_OVER_SQRT_PI * $sum;
        }

        if ($ax >= self::SATURATION) {
            return $x > 0 ? 1.0 : -1.0;
        }

        $erfc = self::erfcContinuedFraction($ax);

        return $x > 0 ? 1.0 - $erfc : $erfc - 1.0;
    }

    /**
     * Complementary error function for x ≥ 2.5, by continued fraction:
     *
     *   erfc(x) = e^(−x²) / (√π · D),   D = x + (1/2) / (x + (2/2) / (x + (3/2) / (x + …)))
     *
     * evaluated with the modified Lentz algorithm, which converges in well
     * under 100 steps for x ≥ 2.5.
     *
     * @param float $x Argument, at least 2.5.
     *
     * @return float erfc(x).
     */
    private static function erfcContinuedFraction(float $x): float
    {
        $tiny = 1e-300;
        $f = $x;          // b₀
        $c = $f;
        $d = 0.0;
        for ($n = 1; $n < 300; $n++) {
            $an = $n / 2;  // aₙ = n/2, bₙ = x
            $d = $x + $an * $d;
            $d = 1.0 / ($d == 0.0 ? $tiny : $d);
            $c = $x + $an / $c;
            if ($c == 0.0) {
                $c = $tiny;
            }
            $delta = $c * $d;
            $f *= $delta;
            if (abs($delta - 1.0) < 1e-16) {
                break;
            }
        }

        return exp(-$x * $x) / (sqrt(M_PI) * $f);
    }

    /**
     * Build the Taylor table for erf() on the grid x₀ = 0, 1/32, …, 6.
     *
     * The derivatives of erf are known in closed form. With g(x) = (2/√π)·e^(−x²)
     * and Hₘ the (physicists') Hermite polynomials,
     *
     *   erf⁽ᵐ⁺¹⁾(x) = (−1)ᵐ · Hₘ(x) · g(x),   H₀ = 1, H₁ = 2x, Hₘ₊₁ = 2x·Hₘ − 2m·Hₘ₋₁
     *
     * so the n-th Taylor coefficient is erf⁽ⁿ⁾(x₀) / n!. The constant term
     * comes from erfReference().
     *
     * @return list<float> TERMS consecutive coefficients per grid point.
     */
    private static function buildTable(): array
    {
        $table = [];
        $points = (int) (self::SATURATION * self::GRID); // 192, plus one point at 6.0 itself
        for ($i = 0; $i <= $points; $i++) {
            $x0 = $i / self::GRID;
            $g = self::TWO_OVER_SQRT_PI * exp(-$x0 * $x0);

            $table[] = self::erfReference($x0);
            $hPrev = 0.0;          // H₋₁ (unused, multiplied by 0)
            $h = 1.0;              // H₀
            $factorial = 1.0;      // n!
            for ($m = 0; $m < self::TERMS - 1; $m++) {
                $factorial *= $m + 1;                                   // (m+1)!
                $table[] = (($m % 2) ? -1.0 : 1.0) * $h * $g / $factorial;
                [$hPrev, $h] = [$h, 2 * $x0 * $h - 2 * $m * $hPrev];    // Hₘ₊₁
            }
        }

        return $table;
    }
}
