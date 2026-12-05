# rjNB

Robust, jointly calibrated negative binomial score tests for pseudobulk single-cell eQTL mapping.

Count models find more single-cell eQTLs than rank-based linear models, but they trust a variance
that a few unusual donors can break. rjNB bounds each donor's influence on the score and on its
variance, rescales that variance from the data, and tests cell types jointly using a correlation
read off the donor-level score contributions.

This repository holds the method and a runnable demonstration on synthetic data. **It contains no
real data and reads no external files.** Every number the demo prints is generated from a seed.

## Install

Python 3.9 or newer, and two packages:

```
pip install numpy scipy
```

Nothing else is needed.

## Run it

```
python demo.py        # a worked example of every function, about 10 seconds
python test_rjnb.py   # eleven checks that the method behaves as described, about 5 seconds
```

`demo.py` ends with a miniature of the simulation study in the paper. On a clean run you should
see something close to this:

```
type I error at the 5% level
scenario         Linear-INT       NB      rNB
clean                 4.98%    5.21%    5.15%
outliers              4.90%   41.48%    5.25%
heavy                 5.15%   12.62%    5.52%
```

That is the result the method exists for. With 3% of donors corrupted, the standard negative
binomial score test rejects 41% of true nulls; the robust version stays at 5%.

### Read the power table carefully

The demo also prints power, and the only column worth reading is the last one. Raw power at a
nominal threshold cannot be compared across tests whose actual type I error differs, so the last
column moves each test's threshold until its own type I error is exactly 5%:

```
scenario   method        type I err    power  fair power
clean      NB                  6.5%    60.0%       57.5%
           rNB                 6.0%    56.0%       51.0%
outliers   NB                 99.0%   100.0%        6.5%
           rNB                 4.0%    48.0%       49.0%
heavy      NB                 34.0%    66.0%        7.0%
           rNB                 4.8%    43.0%       44.5%
```

Under contamination the standard test appears to have 100% power. It does not. It calls 99% of
null genes too, so it is not distinguishing anything; on equal terms its power is 6.5% against
rNB's 49%. In clean data the picture reverses and the gap is real: the standard test has a few
points more power, which is the efficiency cost of the Huber weighting when there is nothing to
protect against. The paper states the same cost, three to six points.

### Do not rank methods from one run of the demo

The demo keeps its replicate counts small so that it finishes in half a minute, and it prints a
Monte Carlo standard error next to every fair-power number for that reason. Repeated with other
seeds, each of those numbers moves by six to twelve percentage points, which is more than the gap
between Linear-INT and rNB. `mc_check.py` shows that spread directly and then runs the comparison
at 4000 null and 2000 alternative genes, where the ordering settles (effect size 0.20, each number
plus or minus 1.1 points):

```
scenario   Linear-INT       NB      rNB
clean           56.2%    64.1%    59.7%
outliers        43.0%     4.8%    50.6%
heavy           39.5%    19.2%    42.4%
```

The two gaps that matter are both real, not noise. Under outlier donors the robust test beats the linear one by 7.6 points, which is 4.8 standard errors. In the heavy-tail scenario the gap is smaller, 2.9 points; `heavy_settle.py` runs that one comparison at 8000 null and 8000 alternative genes and puts it at 4.0 standard errors. In clean data the standard test is ahead by 4.4 points, 2.8 standard errors, which is the cost of the weighting.

### A note on exact reproducibility

Every script here is seeded, so the same machine gives the same numbers every time. Across
machines almost every number is identical too, but one column can move by half a point: the
standard test's fair power under contamination. The reason is that its null distribution is so
inflated that its own 5% threshold sits near 1e-14, and at that magnitude a difference of 1e-4 in
a Z statistic, which is all it takes for Apple's Accelerate and OpenBLAS to disagree, moves a
single gene across the line. Running `mc_check.py` on macOS and on Linux gave 6.5% and 6.0% for
that one cell and identical values everywhere else. Nothing in the conclusions turns on it: the
test has collapsed at either number.

Read down the columns: the robust test is the most powerful calibrated test under either kind of
contamination, and in clean data it gives up about four points to the standard test. That is the
whole trade the method makes.

## Files

| File | What it is |
| --- | --- |
| `rjnb.py` | The method. No data, no file reading, no dependencies beyond numpy and scipy. |
| `simulate.py` | Synthetic pseudobulk data: one cell type or several, clean or contaminated. Every other script imports this. |
| `demo.py` | Every public function used once, with the output explained. |
| `LICENSE` | MIT. |
| `test_rjnb.py` | Eleven checks that print PASS or FAIL and the number each was judged on. |
| `mc_check.py` | How much of the demo's power table is noise, then the comparison at a size that settles it. |
| `heavy_settle.py` | One comparison on its own, at 8000 genes per arm: is the robust test really ahead in the heavy-tail scenario? |

## The functions

**One cell type**

- `fit_null(y, X, offset, robust=True, c=2.0)` fits the negative binomial null model. With
  `robust=True` the mean and dispersion equations are Huber-weighted, so one aberrant donor
  cannot drive either. Returns the per-donor score contributions `a` and working weights `D`
  that every variant test is built from.
- `score_test(fit, X, G, sandwich="scale")` tests every column of `G` from one null fit. The cost
  per variant is two matrix products, so a whole cis window costs little more than the null fit.
  `sandwich="scale"` applies the empirical scale correction; `False` gives the model-based
  variance of the standard test; `True` gives a per-variant sandwich.
- `nb_score`, `rnb_score`, `linear_score` are the three methods compared in the paper, each a
  one-line wrapper: the standard count test, the robust count test, and a rank-based linear test.
- `acat(p)` combines the variant-level P values of a gene into one gene-level P value.

**Several cell types**

- `joint_scores(fits, Xs, G)` returns the per-cell-type effects and their joint covariance. The
  correlation between cell types is estimated from the donor-level score contributions, so no
  multivariate model is fitted. Donors absent from a cell type carry `a = D = 0` and drop out by
  themselves.
- `joint_test(beta, Sigma)` asks whether a variant acts in at least one cell type, combining a
  shared-effect test, a heterogeneous test and the single-cell-type tests.
- `eb_fit` and `eb_posterior` shrink the per-cell-type effects under a mixture prior over sharing
  patterns and return a local false sign rate per cell type.

**Fit the prior on random variants, not on the gene you are calling.** Training it on a gene that
carries a strong shared effect teaches the prior that every effect is shared, and the posterior
then copies that effect into cell types where there is none. `demo.py` shows this.

## A caveat worth reading

The joint empirical-Bayes step gains power at the gene level. Its per-cell-type calls are a
weaker claim: in the paper, of the calls only that rule made, 21% were confirmed in a held-out
half of the donors, against 72% for calls both rules agreed on. Treat it as a way of finding
genes, not as a validated per-cell-type calling rule.

## Where the paper's equations live in the code

`rjnb.py` carries this map in its module docstring, and each equation is tagged at the line that
implements it.

| Equation | In the code |
| --- | --- |
| (1) mean model | `fit_null`, the `exp(X @ b + offset)` lines |
| (2) variance `mu + alpha mu^2` | `fit_null`, the `V = ...` lines |
| (3) Huber-weighted mean equation | `fit_null`, the IRLS loop when `robust=True` |
| (4) Huber weights | `huber_w` |
| (5) weighted-likelihood dispersion | `fit_null`, the `optimize` call |
| (6) score contribution and working weight | `fit_null`, the returned `a` and `D` |
| (7) genotype residualization | `score_test`, `Ghat` |
| (8) score and information | `score_test`, `U` and `J` |
| (9) scale factor | `score_test`, `sandwich="scale"` |
| (10) statistic, effect, standard error | `score_test`, the returned `Z`, `beta`, `se` |
| (11) between-cell-type correlation | `joint_scores`, `R` |
| (12) joint covariance | `joint_scores`, `Sigma` |
| (13) shared-effect statistic | `joint_test`, `T_sh` |
| (14) heterogeneous statistic | `joint_test`, `T_het` |
| (15) mixture prior | `eb_fit`, `eb_posterior` |

One deliberate departure from the published estimator: the weighting in Equation (3) is the
Mallows-type form, with no Fisher-consistency term subtracted. The fully consistent estimator of
Cantoni and Ronchetti subtracts an expectation under the negative binomial probability mass
function, which is not computed here. The scale factor of Equation (9) absorbs the resulting small
bias, and calibration is established empirically in the simulations rather than assumed from the
theory. This is stated in the paper's Methods as well.

## Using it on your own data

`rjnb.py` takes arrays, so there is no pipeline to adopt. For one gene in one cell type you need
the pseudobulk counts per donor, a covariate matrix, a log library-size offset and a genotype
dosage matrix:

```python
import rjnb
fit = rjnb.fit_null(y, X, offset, robust=True, c=2.0)
res = rjnb.score_test(fit, X, G, sandwich="scale")
gene_p = rjnb.acat(res["p"])
```

Build the offset from the library size you would use for any pseudobulk analysis, put the
covariates you would use for any eQTL scan in `X` including an intercept, and keep the same
covariates across methods if you intend to compare them.

## Citing this work

If you use rjNB, please cite the paper describing the method:

> Alamin M. rjNB: robust, jointly calibrated count modeling expands single-cell eQTL discovery
> across common and rare cell types. CITATION_TO_BE_COMPLETED_ON_ACCEPTANCE

## Licence

MIT. See `LICENSE`. You may use, modify and redistribute this code, including in commercial
work, provided the copyright notice is kept.
