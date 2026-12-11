# SPDX-License-Identifier: AGPL-3.0-or-later
# Writes tests/goldens/normal_ref.txt; see the header it prints.
import mpmath as mp
mp.mp.dps = 50
ps = ["0.5", "0.8", "0.95", "0.975", "0.995", "0.9999"]
print("# Reference values for blut_stats::normal (tests/numerics.rs), computed with")
print(f"# mpmath {mp.__version__} at 50 digits by this command, run from crates/blut-stats:")
print("#   python3 tests/goldens/normal_ref.py > tests/goldens/normal_ref.txt")
print("# ppf P X: the quantile X of probability P, sqrt(2) * erfinv(2P - 1).")
print("# cdf X P: the distribution function P at X (each quantile above, and its")
print("# negative), ncdf(X).")
for p in ps:
    x = mp.sqrt(2) * mp.erfinv(2 * mp.mpf(p) - 1)
    print(f"ppf {p} {mp.nstr(x, 25)}")
for p in ps:
    x = mp.nstr(mp.sqrt(2) * mp.erfinv(2 * mp.mpf(p) - 1), 17)
    for xs in ([x] if p == "0.5" else [x, "-" + x]):
        print(f"cdf {xs} {mp.nstr(mp.ncdf(mp.mpf(xs)), 25)}")
