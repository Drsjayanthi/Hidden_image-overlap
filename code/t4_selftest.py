"""Checks the analysis on SIMULATED data with a known answer: false-positive rate, interval coverage, power, and end-to-end sign recovery."""
import json, tempfile, numpy as np
from pathlib import Path
import t3_analyze as t
from t1_plan import PLAN
if __name__ == "__main__":
    r = np.random.default_rng(1); n = 95; sim = lambda d, k: r.standard_t(4, (k, n))/np.sqrt(2)+d
    fp = np.mean([t.flip(x, 5000) < .05 for x in sim(0, 1000)]); pw = np.mean([t.flip(x, 5000) < .025 for x in sim(.32, 400)]); cov = np.mean([(lambda c: c.low <= .3 <= c.high)(t.stats.bootstrap((x,), np.mean, n_resamples=2000, method="BCa", random_state=2).confidence_interval) for x in sim(.3, 400)])
    print(f"false-positive rate {fp:.3f} (target .05) | power at dz=.32, alpha .025: {pw:.2f} | 95% interval coverage {cov:.3f}"); assert .03 < fp < .07 and .92 < cov < .98
    assert np.allclose(t.holm([.01, .04, .03]), [.03, .06, .06])
    P = json.loads(PLAN.read_text()); true = 0.8
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); out = d/"o"; out.mkdir()
        for p in P:
            U = p["units"]; N = len(U)+len(p["sham"]); y = r.integers(0, 21, N); base = r.normal(0, 1, (N, 21)); base[np.arange(N), y] += 6
            for a in (0, 1):
                L = base+r.normal(0, .3, base.shape); ex = np.array([u["exposed_arm"] == a for u in U]); L[np.arange(len(U)), y[:len(U)]] += true*ex; k = [i for i, u in enumerate(U) if u["maskable"]]; eff = r.normal(1, 1, len(k))*ex[k]
                E = np.column_stack([[U[i]["cluster"] for i in k], eff*0, -eff, eff*0, -eff, .1*eff, eff*0]); np.savez(out/f"resnet50_{p['id']}_a{a}.npz", idx=np.arange(N), logits=L, y=y, ex=E, excols=np.array("cluster m_mirror_mean m_shared_mean m_mirror_blur m_shared_blur ig_shared ig_mirror".split()))
        R, X, _ = t.analyse(P, out, d/"r", ["resnet50"]); q = R[R.outcome == "d_margin"].set_index("group"); print(q[["n", "mean", "lo", "hi", "p"]].round(3).to_string()); print(X[["test", "n", "mean", "lo", "hi", "p"]].round(3).to_string())
        assert q.lo["overlap"] < true < q.hi["overlap"] and q.p["overlap"] < .001 and q.lo["sham"] < 0 < q.hi["sham"]
        try: t.analyse(P, out, d/"r", ["vit_b16"]); raise SystemExit("seal failed")
        except AssertionError as e: print("seal works:", str(e)[:60])
    print("analysis self-test passed")
