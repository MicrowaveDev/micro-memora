# M2b — query-relative E5 (#7)

Synthetic fixtures frozen at 5e10002. Follow [M2](m2.md) unchanged for splits, metrics, timing and gates. Compare its original lexical, vector and hybrid policies (36, 0.80, 0.80) against vector cosine minus the arithmetic mean over all 19 answered cards for that query. Keep order. Filter each top-three hit independently. A lower cross-language background similarity could penalize Russian under a global absolute cutoff. Centering may compensate and suppress diffuse unrelated matches, but an unsupported detail can still stand out.

Choose only the centered cutoff, the first hundredth from 0 to 1.11 with dev FP no higher than dev lexical. One shared threshold across languages. Require at least 76/84 displayed hits, FP no higher than test lexical and warm search p95 at most 150 ms simultaneously. No test tuning.

Dev lexical returned zero of 14 negatives. Freeze centered at 0.09 before running test.
