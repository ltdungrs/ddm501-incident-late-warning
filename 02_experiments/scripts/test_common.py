"""Unit tests of the core logic against trusted references. Run: python scripts/test_common.py"""
import importlib
import sys
import unittest

import common as C
import numpy as np
import pandas as pd
import populations as P
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


class T(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.y = (r.random(400) < 0.3).astype(int)
        self.p = np.round(r.random(400) * 0.6 + 0.3 * self.y, 2)      # ties on purpose
        self.codes = r.integers(0, 90, 400)

    def test_weighted_auc_ap_match_sklearn_with_expanded_rows(self):
        codes, u = pd.factorize(self.codes)
        W = C.boot_weights(len(u), seed=3, n_boot=5)
        auc, ap = C.boot_auc_ap(W, codes, self.y, self.p, chunk=2)
        for b in range(5):
            w = W[b][codes]
            self.assertAlmostEqual(auc[b], roc_auc_score(self.y, self.p, sample_weight=w), places=10)
            self.assertAlmostEqual(ap[b], average_precision_score(self.y, self.p, sample_weight=w), places=10)

    def test_point_metrics_and_bootstrap_confusion(self):
        codes, u = pd.factorize(self.codes)
        W = np.ones((1, len(u)), dtype=np.int32)
        out = C.boot_confusion(W, codes, self.y, (self.p > 0.5).astype(int))
        m = C.clf_metrics(self.y, self.p)
        self.assertAlmostEqual(out["mcc"][0], matthews_corrcoef(self.y, self.p > 0.5))
        self.assertAlmostEqual(out["recall1"][0], m["class1"]["recall"])
        self.assertAlmostEqual(out["auc_hard"][0], roc_auc_score(self.y, self.p > 0.5))
        self.assertAlmostEqual(m["auc_hard"], m["balanced_accuracy"])

    def test_mcc_threshold_is_the_best_observed(self):
        t = C.mcc_threshold(self.y, self.p)
        best = max(matthews_corrcoef(self.y, self.p >= v) for v in np.unique(self.p))
        self.assertAlmostEqual(matthews_corrcoef(self.y, self.p >= t), best)

    def test_top50_weights_equal_expanded_list(self):
        r = np.random.default_rng(1)
        y = r.integers(0, 2, 120)
        w = r.multinomial(120, np.full(120, 1 / 120))
        cum = np.cumsum(w)
        take = np.minimum(cum, 50) - np.minimum(cum - w, 50)
        self.assertEqual(int(take @ y), int(np.repeat(y, w)[:50].sum()))
        self.assertEqual(int(take.sum()), 50)

    def test_list_day_rule(self):
        t = pd.Series(pd.to_datetime(["2016-05-02 19:00", "2016-05-02 19:01", "2016-05-06 19:01", "2016-05-07 03:00",
                                      "2016-05-08 23:00"]))
        self.assertEqual(list(P.list_day(t).dt.strftime("%m-%d")),
                         ["05-02", "05-03", "05-09", "05-09", "05-09"])

    def test_group_load_counts_other_open_tickets_at_t(self):
        ts = lambda h: pd.Timestamp("2016-05-01") + pd.Timedelta(hours=h)
        ev = pd.DataFrame({"number": ["a", "b", "c", "b", "d"], "assignment_group": ["g", "g", "g", "g", "?"],
                           "incident_state": ["New", "New", "Active", "Resolved", "New"],
                           "sys_updated_at_dt": [ts(0), ts(1), ts(2), ts(5), ts(3)]})
        q = pd.DataFrame({"t": [ts(4), ts(6), ts(4)], "assignment_group": ["g", "g", "?"]}, index=["a", "c", "d"])
        got = P.group_load(ev, q)
        self.assertEqual((got["a"], got["c"], got["d"]), (2, 1, 0))

    def test_encoder_fit_on_train_only(self):
        f = pd.DataFrame({"c": ["b", "a", "z"], "reopen_count": ["0", "2", "7"]})
        e = C.Encoder(f, ["c", "reopen_count"], np.array([0, 1]))
        self.assertEqual(e.transform(f).tolist(), [[1, 0], [0, 2], [-1, 7]])

    def test_unknown_mapping(self):
        tab = pd.DataFrame({c: ["x"] * 25 + ["y"] * 3 + ["?"] * 30 for c in P.CAT14})
        for c in P.NUM14:
            tab[c] = 1
        e = P.UnknownEncoder(tab, np.arange(len(tab)))
        self.assertEqual(e.keep["category"], ["x"])
        self.assertEqual(set(e.frame(tab, np.arange(25, 58)).category), {"UNKNOWN"})

    def test_index_resampling_balances(self):
        y = np.array([1] * 90 + [0] * 10)
        ix, yy = RandomOverSampler(random_state=42).fit_resample(np.arange(100).reshape(-1, 1), y)
        self.assertEqual((int(yy.sum()), len(yy)), (90, 180))
        self.assertTrue(np.array_equal(y[ix[:, 0]], yy))

    def test_verdict_rules(self):
        col = importlib.import_module("50_collect")
        pub = col.F_PUBLISHED["XGB"]
        f1 = {"XGB": pub["f1"], "DT": 0.1}
        self.assertEqual(col.verdict_F("XGB", dict(pub), f1), col.YES)
        self.assertEqual(col.verdict_F("XGB", dict(pub, precision=pub["precision"] - 0.1, f1=pub["f1"] - 0.05),
                                       {"XGB": 0.9, "DT": 0.1}), col.NEAR)
        self.assertEqual(col.verdict_F("XGB", dict(pub, precision=0.2, f1=0.3), {"XGB": 0.3, "DT": 0.1}), col.NO)
        self.assertEqual(col.verdict_F("XGB", dict(pub), {"XGB": pub["f1"], "DT": 0.99}), col.NO)


if __name__ == "__main__":
    sys.argv = sys.argv[:1]
    unittest.main(verbosity=2)
