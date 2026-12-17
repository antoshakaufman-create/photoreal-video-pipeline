NEUTRAL FINISH FIX — 2026-09-17
================================

WHAT WAS WRONG
--------------
The deployed finish stage (image_finish.txt, and the same block inside
grain_4k_portrait.txt / grain_4k.txt / grain_1080p.txt) contained a
luma-staging step:

    [c3]format=gray10le[hY]

On a FULL-RANGE input (PNG/RGB stills, and any input tagged pc), the
yuv444p10le -> gray10le conversion performs a LIMITED->FULL range
expansion. Measured empirically on the base render:

    gray10le = 1.16533 * Y - 72.94

That inflated luma is then grain-processed and written straight back into
the Y plane by

    mergeplanes=mapping=0x001020

so the output carries a brightness lift that grows with signal level.

The +64/-64 "sandwich" makes it worse. Its top guard is

    lut=y=min(1023\,max(0\,val+64))

which clips every value above 959, so highlights are additionally
distorted. In the native full-range Y plane the true maximum is 1023.

MEASURED IMPACT (still path, 800x533, vs base-only render)
----------------------------------------------------------
  region                 source    base     OLD      NEW
  deep black (<16)         7.01    5.32    5.20     5.03
  midtone (90-180)       136.30  131.82  153.96   131.22
  white (>240)           246.92  240.89  254.71   242.88
  contrast (luma std)     95.55   93.63  104.60    94.23
  pixels clipped to 255    0.40%   0.22%   8.58%    0.52%

MEASURED IMPACT (video path, 2160x3840, limited-range H.264 input)
------------------------------------------------------------------
  region            base     OLD      NEW
  deep black       6.38     6.13     5.35
  midtone        134.65   157.37   132.83
  highlight      217.01   241.84   215.20
  white          246.43   254.99   245.04
  contrast std    92.76   103.31    92.67   -> ratio 1.1137 (OLD) vs 0.9990 (NEW)

The video path reproduces the defect whenever the input is decoded as
full range, so every clip processed with grain_4k_portrait.txt is washed
out and has its highlights pushed into clipping.

GRAIN AMPLITUDE
---------------
Grain was measured by isolating it against a "cas only" render, so the
sharpening residue and any tonal shift are excluded:

  OLD graph   sigma8 midtone 7.364   mean|grain| 15.528   bias +14.703
  NEW graph   sigma8 midtone 3.970   mean|grain|  2.837   bias  -0.510

The OLD numbers are dominated by the brightness shift, not by grain: the
"+14.7 bias" is the lift itself. The NEW graph sits inside the 3.5-5.0
midtone gate at the intended strength.

Because the staging step was also scaling the noise, the noise strength
had to be re-tuned for the native plane: 24 (stretched domain) -> 14
(native domain) reproduces the intended grain level.

THE FIX
-------
Drop the luma staging and the clamp-prone sandwich entirely; apply the
noise directly on the yuv444p10le Y plane and keep only the highlight
falloff blend:

    ...[base_format_and_cas],split=2[cA][cB];
    [cA]noise=c0s=14:c0f=u:all_seed=1111[g2];
    [cB][g2]lut2=c0=x+(y-x)*(0.92-0.80*min(1\,max(0\,(x-700)/280)))[out]

This removes 6 filters (split/3 extractplanes/mergeplanes/gray10le) and,
because nothing clamps or rescales, the only perturbation left is the
noise itself.

lut2 semantics confirmed empirically on a linear ramp:
  c0=x  -> plane 0 of the FIRST input
  c0=y  -> plane 0 of the SECOND input

FILES
-----
  image_finish_neutral.txt         still finish stage (use with image_base.txt)
  grain_4k_portrait_neutral.txt    complete portrait 4K video graph

Both pass a syntax check with -filter_complex_script and were validated
end to end. The original files are left untouched.

NOTE ON ASSEMBLY
----------------
Filter scripts must be joined with a literal ";" between the base and the
finish stage. A newline is NOT a chain separator inside
-filter_complex_script, so `cat image_base.txt image_finish.txt` fails to
parse. Use: "$(cat image_base.txt);$(cat image_finish.txt)"

RE-RENDER REQUIRED
------------------
Clips produced before this fix should be re-rendered: they carry the
midtone/highlight lift and clipped whites.
