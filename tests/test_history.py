"""Specification history (`--history`): the record format shared with StatsPAI.

What is asserted:

* the same specification gets the same `spec_key` from phack and from the
  StatsPAI MCP server. Three ways: pinned label / key vectors, keys read from
  records that StatsPAI itself wrote (tests/fixtures/history), and, when a
  StatsPAI that has the writer is importable, its own code on the same call;
* phack and StatsPAI agree on the numbers of those shared specifications;
* rows whose choice has no exact counterpart are written without `spec`;
* every record validates against the draft record schema;
* appending to a file StatsPAI wrote leaves its lines untouched and keeps
  `seq` equal to the line number;
* without `--history` every output file is byte for byte what it is with it,
  and no history code runs;
* no directory reaches the file.
"""
import sys, os, json, hashlib, re, shutil, subprocess, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import numpy as np, pandas as pd, pytest
from phack import cli, grid, search, polyglot, history

try:
    import jsonschema
except ImportError:                                    # the structural check below still runs
    jsonschema = None

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "eval", "data")
FIX = os.path.join(HERE, "fixtures", "history")
with open(os.path.join(FIX, "record.schema.json"), encoding="utf-8") as _fh:
    SCHEMA = json.load(_fh)
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA) if jsonschema else None

PANEL_CARD = {"name": "x-panel", "design": "did", "outcomes": ["y"], "treatment": "treat",
              "controls_pool": ["x1", "x2"], "control_policy": "nested",
              "fixed_effects": [[], ["unit", "year"]], "vcov": ["hc1", "cluster"],
              "cluster": [None, "unit"], "panel_unit": "unit", "panel_time": "year"}
IV_CARD = {"name": "x-iv", "design": "iv", "outcomes": ["y"], "treatment": "d",
           "controls_pool": ["c1"], "control_policy": "nested",
           "instruments_pool": ["z1", "z2", "z3"], "instrument_policy": "all",
           "iv_estimators": ["2sls"], "vcov": ["hc1"]}


# ------------------------------------------------------------------ helpers

_SHA = re.compile(r"^[0-9a-f]{64}$")


def _structural(rec):
    """The draft's required fields, checked without jsonschema."""
    for f in ("schema_version", "record_type", "seq", "record_id", "timestamp", "actor", "engine",
              "call", "data", "sample", "result", "plan", "parent"):
        assert f in rec, f
    assert rec["record_type"] == "estimate" and re.match(r"^0\.[0-9]+$", rec["schema_version"])
    assert isinstance(rec["seq"], int) and rec["seq"] >= 1
    assert re.match(r"^[A-Za-z0-9_-]{8,64}$", rec["record_id"])
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$", rec["timestamp"])
    assert rec["actor"]["type"] in ("human", "agent", "script")
    assert rec["engine"]["name"] and isinstance(rec["engine"]["version"], str)
    assert isinstance(rec["call"]["code"], str) and rec["call"]["language"]
    d = rec["data"]
    assert (d["hash_status"] == "sha256") == bool(_SHA.match(str(d["sha256"])))
    assert d["hash_status"] in ("sha256", "not_hashed") and "n_rows" in d and "source_type" in d
    assert "n_obs" in rec["sample"] and isinstance(rec["sample"]["restrictions"], list)
    r = rec["result"]
    assert r["status"] in ("ok", "failed", "refused", "unsupported")
    if r["status"] == "ok":
        assert "estimate" in r
    else:
        assert r["estimate"] is None and r["error"]["kind"] and r["error"]["message"]
        assert len(r["error"]["message"]) <= 500
    assert ("spec" in rec) == ("spec_key" in rec)
    if "spec" in rec:
        assert rec["spec_key"] == history.spec_key(rec["spec"])
        assert re.match(r"^sk1:[0-9a-f]{16}$", rec["spec_key"])
    assert set(rec) <= set(history.FIELD_ORDER)        # nothing outside `ext` at the top level


def _read(path):
    """Parsed lines, each checked, with `seq` equal to the line number."""
    with open(path, "rb") as fh:
        raw = fh.read()
    assert raw.endswith(b"\n") and b"\n\n" not in raw
    out = []
    for number, text in enumerate(raw.decode("utf-8").split("\n")[:-1], 1):
        rec = json.loads(text)
        _structural(rec)
        if VALIDATOR is not None:
            assert [e.message for e in VALIDATOR.iter_errors(rec)] == []
        assert rec["seq"] == number
        out.append(rec)
    assert len({r["record_id"] for r in out}) == len(out)
    return out


def _sj(**over):
    """`spec_json` of one phack Spec, built the way the ledger builds it."""
    base = dict(idx=0, outcome="y", treatment="treat", controls=(), fe=(), vcov="hc1", cluster=None,
                y_transform="level", d_transform="level", outlier_rule="none", imputation="listwise",
                subsample="full", weight=None, interactions=(), lag=0)
    base.update(over)
    return json.loads(grid.Spec(**base).to_json())


def _sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _run(card_raw, data_name):
    card = grid.load_card(dict(card_raw))
    path = os.path.join(DATA, data_name)
    df = pd.read_csv(path)
    specs = grid.enumerate_specs(card)
    led = search.flag_pathologies(search.run(df, card, specs=specs), card)
    man = search.manifest(card, df, specs, data_path=path)
    return led, man, card


# ------------------------------------------------- the key, three ways

# (phack spec_json, card, expected label). The first label is the worked example of the draft.
PINNED = [
    (_sj(outcome="lemp", fe=("county", "year"), vcov="cluster", cluster="county"), {"design": "did"},
     "est=ols | y=lemp:level | d=treat:level | x=none | fe=county+year | iv=none | vce=cluster/county"
     " | w=none | s=full | o=none", "sk1:20326068867497cb"),
    (_sj(controls=("x2", "x1"), fe=("year", "unit"), vcov="cluster", cluster="unit"), {"design": "did"},
     "est=ols | y=y:level | d=treat:level | x=x1+x2 | fe=unit+year | iv=none | vce=cluster/unit"
     " | w=none | s=full | o=none", "sk1:8a9aca1cbfaac377"),
    (_sj(controls=("x1",)), {"design": "ols"},
     "est=ols | y=y:level | d=treat:level | x=x1 | fe=none | iv=none | vce=hc1 | w=none | s=full | o=none",
     "sk1:5041229e34f0bb58"),
    (_sj(treatment="d", controls=("c1",), instruments=("z3", "z1", "z2")), {"design": "iv"},
     "est=iv2sls | y=y:level | d=d:level | x=c1 | fe=none | iv=z1+z2+z3 | vce=hc1 | w=none | s=full | o=none",
     "sk1:09e73c16ba7a6dba"),
    (_sj(outcome="share", treatment="__rdd_D__", bandwidth=0.5, bw_selector="ik", poly=2, donut=0.01),
     {"design": "rdd", "running": "vote", "cutoff": 0.0},
     "est=rd_llr | y=share:level | d=none:level | x=none | fe=none | iv=none | vce=hc1 | w=none | s=full"
     " | o=bw_multiplier=0.5;bw_selector=ik;cutoff=0;donut=0.01;kernel=triangular;poly=2;"
     "rdd_inference=conventional;running=vote", None),
    (_sj(vcov="twoway", cluster=("year", "unit"), weight="pop", subsample="late", outlier_rule="sd3",
         imputation="mean", lag=1, interactions=("x2*x1",), y_transform="std"),
     {"design": "ols", "subsamples": {"late": "year >= 2010"}},
     "est=ols | y=y:std | d=treat:level | x=x1#x2 | fe=none | iv=none | vce=twoway/unit+year | w=pop"
     " | s=late | o=imputation=mean;lag=1;outlier_basis=outcome;outlier_rule=sd3", None),
]


@pytest.mark.parametrize("sj,card,label,key", PINNED)
def test_pinned_labels_and_keys(sj, card, label, key):
    spec = history.canonical_spec(sj, card)
    assert history.spec_label(spec) == label
    want = "sk1:" + hashlib.sha256(label.encode("utf-8")).hexdigest()[:16]
    assert history.spec_key(spec) == want
    if key is not None:
        assert want == key


def test_keys_match_records_statspai_wrote():
    """tests/fixtures/history/statspai_records.jsonl was written by the StatsPAI MCP server
    (`feols`, `regress`, `iv` on eval/data). phack restating the same three specifications
    must arrive at the keys in that file, and at the same `spec` object."""
    with open(os.path.join(FIX, "statspai_records.jsonl"), encoding="utf-8") as fh:
        theirs = [json.loads(line) for line in fh]
    assert [r["engine"]["name"] for r in theirs] == ["statspai"] * 4
    ours = [history.canonical_spec(sj, card) for sj, card, _, _ in PINNED[1:4]]
    for mine, rec in zip(ours, theirs[:3]):
        assert history.spec_key(mine) == rec["spec_key"]
        assert mine == rec["spec"]


# (StatsPAI tool, its arguments, phack spec_json, card, columns known positive)
LIVE = [
    ("feols", {"fml": "y ~ treat + x1 + x2 | unit + year", "cluster": "unit"},
     _sj(controls=("x1", "x2"), fe=("unit", "year"), vcov="cluster", cluster="unit"), {"design": "did"}, ()),
    ("regress", {"formula": "y ~ treat + x1", "robust": "hc1"}, _sj(controls=("x1",)), {"design": "ols"}, ()),
    ("regress", {"formula": "y ~ treat"}, _sj(vcov="iid"), {"design": "rct"}, ()),
    ("regress", {"formula": "log(y) ~ treat + x1", "robust": "hc3"},
     _sj(controls=("x1",), y_transform="log", vcov="hc3"), {"design": "ols"}, ("y",)),
    ("regress", {"formula": "y ~ log(treat) + x1", "robust": "hc0"},
     _sj(controls=("x1",), d_transform="log", vcov="hc0"), {"design": "ols"}, ("treat",)),
    ("regress", {"formula": "y ~ treat + x1 + x2:x1", "robust": "hc1"},
     _sj(controls=("x1",), interactions=("x1*x2",)), {"design": "ols"}, ()),
    ("feols", {"fml": "y ~ treat | unit", "cluster": "unit+year"},
     _sj(fe=("unit",), vcov="twoway", cluster=("unit", "year")), {"design": "did"}, ()),
    ("feols", {"fml": "y ~ treat + x1 | year + unit", "weights": "pop", "vcov": {"CRV1": "region"}},
     _sj(controls=("x1",), fe=("unit", "year"), vcov="cluster", cluster="region", weight="pop"),
     {"design": "did"}, ()),
    ("iv", {"formula": "y ~ c1 + (d ~ z1 + z2 + z3)", "robust": "hc1"},
     _sj(treatment="d", controls=("c1",), instruments=("z1", "z2", "z3")), {"design": "iv"}, ()),
    ("iv", {"formula": "y ~ (d ~ z2)", "method": "liml", "cluster": "grp"},
     _sj(treatment="d", instruments=("z2",), iv_estimator="liml", vcov="cluster", cluster="grp"),
     {"design": "iv"}, ()),
    ("feols", {"fml": "y ~ c1 | grp | d ~ z1 + z2", "cluster": "grp"},
     _sj(treatment="d", controls=("c1",), fe=("grp",), instruments=("z1", "z2"), vcov="cluster", cluster="grp"),
     {"design": "iv"}, ()),
]


@pytest.mark.parametrize("tool,arguments,sj,card,positive", LIVE)
def test_same_key_as_statspai_code(tool, arguments, sj, card, positive):
    """StatsPAI's own restatement of the call against phack's restatement of the Spec."""
    theirs = pytest.importorskip("statspai.agent._ledger_spec")
    spec, why = theirs.spec_from_arguments(tool, arguments)
    assert why is None
    mine = history.canonical_spec(sj, card, positive=set(positive))
    assert history.spec_label(mine) == theirs.spec_label(spec)
    assert history.spec_key(mine) == theirs.spec_key(spec)
    assert mine == spec


def test_label_function_is_statspais():
    theirs = pytest.importorskip("statspai.agent._ledger_spec")
    spec = {"estimator": "x-thing", "outcome": "y", "outcome_transform": "log", "treatment": None,
            "controls": ["b", "a", "a#c"], "fixed_effects": [], "instruments": ["z"],
            "vce": {"type": "twoway", "cluster": ["u", "t"]}, "weights": "w", "sample": "early",
            "options": {"flag": True, "n": 3, "h": "0.25", "kernel": "epanechnikov"}}
    assert history.spec_label(spec) == theirs.spec_label(spec)
    assert history.spec_key(spec) == theirs.spec_key(spec)


# ------------------------------------------------- rows written without spec

NO_SPEC = [
    (_sj(did_estimator="did2s", fe=("unit", "year")), {"design": "did"}, None, "did2s"),
    (_sj(did_estimator="stacked", fe=("unit", "year")), {"design": "did"}, None, "stacked"),
    (_sj(fe=("unit", "year"), ev_window=(3, 3), ev_ref=-1, ev_estimand="avg_post"), {"design": "did"},
     None, "event-study"),
    (_sj(y_transform="log"), {"design": "ols"}, None, "log of y"),             # positivity unknown
    (_sj(y_transform="log"), {"design": "ols"}, {"treat"}, "log of y"),        # y not in the positive set
    (_sj(y_transform="log", imputation="zero"), {"design": "ols"}, {"y"}, "log of y"),
    (_sj(y_transform="asinh"), {"design": "ols"}, {"y"}, "asinh"),
    (_sj(d_transform="median_split"), {"design": "ols"}, {"y"}, "median_split"),
    (_sj(outcome="my outcome"), {"design": "ols"}, None, "one token"),
    (_sj(controls=("a=b",)), {"design": "ols"}, None, "one token"),
]


@pytest.mark.parametrize("sj,card,positive,why", NO_SPEC)
def test_no_spec_when_the_vocabulary_has_no_counterpart(sj, card, positive, why):
    with pytest.raises(history._NoSpec, match=why):
        history.canonical_spec(sj, card, positive=positive)
    row = {"key": "abcdefabcdef", "status": "ok", "coef": 1.0, "se": 0.5, "t": 2.0, "p": 0.05,
           "ci_low": 0.0, "ci_high": 2.0, "n": 100, "df": 98, "spec_json": json.dumps(sj)}
    (rec,) = history.to_records([row], {"data": {"n_rows": 100, "n_cols": 3}}, card, positive=positive)
    assert "spec" not in rec and "spec_key" not in rec
    assert why in rec["ext"]["phack"]["spec_note"]
    assert rec["result"]["estimate"] == 1.0 and rec["ext"]["phack"]["key"] == "abcdefabcdef"


def test_log_is_restated_only_for_a_positive_column():
    sj = _sj(y_transform="log", imputation="median")
    assert history.canonical_spec(sj, {"design": "ols"}, positive={"y"})["outcome_transform"] == "log"


# ------------------------------------------------- the CLI

def test_search_history_matches_the_ledger(tmp_path, capsys):
    out, hist = tmp_path / "iv_run", tmp_path / "specification-history.jsonl"
    data = os.path.join(DATA, "null_iv.csv")
    cli.main(["search", data, os.path.join(DATA, "null_iv_card.json"), "--out", str(out),
              "--max-specs", "30", "--no-plot", "--history", str(hist)])
    printed = json.loads(capsys.readouterr().out)
    led = pd.read_csv(out / "ledger.csv")
    recs = _read(hist)
    assert printed["history"] == {"path": str(hist), "n_records": len(led), "n_with_spec": len(led),
                                  "first_seq": 1, "last_seq": len(led)}
    assert len(recs) == len(led) > 0
    man = json.load(open(out / "manifest.json"))
    for rec, (_, row) in zip(recs, led.iterrows()):
        ext = rec["ext"]["phack"]
        assert ext["key"] == row["key"] and ext["label"] == row["label"] and ext["idx"] == row["idx"]
        assert rec["result"]["estimate"] == row["coef"] and rec["result"]["std_error"] == row["se"]
        assert rec["result"]["p_value"] == row["p"] and rec["result"]["ci"] == [row["ci_low"], row["ci_high"]]
        assert rec["result"]["statistic"] == {"name": "t", "value": row["t"]}
        assert rec["result"]["inference"]["df"] == row["df"] and rec["sample"]["n_obs"] == row["n"]
        assert rec["result"]["term"] == "d" and rec["spec"]["treatment"] == "d"
        assert rec["spec"]["estimator"] == {"2sls": "iv2sls", "liml": "liml"}[row["iv_estimator"]]
        assert rec["spec"]["instruments"] == sorted(row["instruments"].split("+"))
        assert {d["name"] for d in rec["result"]["diagnostics"]} >= {"first_stage_F", "ar_p"}
        assert rec["actor"] == {"type": "script"}
        assert rec["engine"]["name"] == "phack" and rec["engine"]["version"] == man["phack_version"]
        assert rec["search"] == {"id": "iv_run", "procedure": "exhaustive"}
        assert rec["plan"] is None and rec["parent"] is None
        assert rec["data"] == {"sha256": _sha256(data), "hash_status": "sha256", "hash_basis": "file_bytes",
                               "source_type": "local", "name": "null_iv.csv",
                               "n_rows": man["data"]["n_rows"], "n_cols": man["data"]["n_cols"]}
        assert ext["run"]["grid_sha1_of_keys"] == man["grid"]["sha1_of_keys"]
    assert sum(r["ext"]["phack"].get("preregistered", False) for r in recs) == 1
    clustered = [r for r in recs if r["spec"]["vce"]["type"] == "cluster"]
    assert clustered and all(set(r["sample"]["n_clusters"]) == {"grp"} for r in clustered)
    # no directory in the file: not the run's, not the data's
    text = hist.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and os.path.abspath(DATA) not in text and os.sep + "eval" not in text
    # the manifest is not touched by the flag: same keys as ever
    assert set(man["data"]) == {"path", "sha1", "n_rows", "n_cols", "columns"}


def test_search_history_procedure_actor_and_append(tmp_path, capsys):
    hist = tmp_path / "h.jsonl"
    args = ["search", os.path.join(DATA, "null_iv.csv"), os.path.join(DATA, "null_iv_card.json"),
            "--no-plot", "--summary", "--history", str(hist)]
    cli.main(args + ["--out", str(tmp_path / "walk"), "--procedure", "greedy", "--stop-at-alpha",
                     "--direction", "+", "--actor-type", "agent", "--actor-id", "agent-7", "--model", "some-model"])
    first = _read(hist)
    assert all(r["actor"] == {"type": "agent", "id": "agent-7", "model": "some-model"} for r in first)
    assert all(r["search"]["id"] == "walk" and r["search"]["procedure"] == "greedy" for r in first)
    walk = json.load(open(tmp_path / "walk" / "walk.json"))
    assert [r["ext"]["phack"]["key"] for r in first if r["search"]["reported"]] == [walk["reported_key"]]
    assert all(r["ext"]["phack"]["run"]["direction"] == "+" for r in first)
    # a second run appends after the first and does not rewrite it
    before = hist.read_bytes()
    cli.main(args + ["--out", str(tmp_path / "second"), "--max-specs", "8", "--actor-type", "human"])
    both = _read(hist)
    assert hist.read_bytes().startswith(before) and len(both) > len(first)
    assert {r["search"]["id"] for r in both[len(first):]} == {"second"}
    assert all(r["actor"] == {"type": "human"} and "reported" not in r["search"] for r in both[len(first):])
    capsys.readouterr()


def test_without_the_flag_every_file_is_byte_identical(tmp_path, monkeypatch, capsys):
    """Same search twice with the clock frozen, once with --history. Every file of the run
    directory must be the same bytes, and the run without the flag must not reach history."""
    clock = types.SimpleNamespace(perf_counter=lambda: 0.0, time=lambda: 0.0,
                                  strftime=lambda fmt: "2026-01-01T00:00:00+0000")
    monkeypatch.setattr(search, "time", clock)
    base = ["search", os.path.join(DATA, "null_iv.csv"), os.path.join(DATA, "null_iv_card.json"),
            "--out", "run", "--max-specs", "25", "--null-draws", "5", "--no-plot",
            "--procedure", "first_significant", "--budget", "12"]
    real_to_records, real_append = history.to_records, history.append

    def never(*a, **k):
        raise AssertionError("history code ran without --history")

    files = {}
    for name, extra in (("off", []), ("on", ["--history", str(tmp_path / "h.jsonl")])):
        work = tmp_path / name
        work.mkdir()
        monkeypatch.chdir(work)
        monkeypatch.setattr(history, "to_records", never if not extra else real_to_records)
        monkeypatch.setattr(history, "append", never if not extra else real_append)
        cli.main(base + extra)
        printed = json.loads(capsys.readouterr().out)
        assert ("history" in printed) == bool(extra)
        files[name] = {f: (work / "run" / f).read_bytes() for f in sorted(os.listdir(work / "run"))}
        assert sorted(os.listdir(work)) == ["run"]         # nothing else appears beside the run
    assert set(files["off"]) == set(files["on"]) >= {"ledger.csv", "audit.json", "manifest.json",
                                                    "card.json", "report.md", "walk.json", "p_null.npy"}
    for f in files["off"]:
        assert files["off"][f] == files["on"][f], f
    assert len(_read(tmp_path / "h.jsonl")) == len(pd.read_csv(tmp_path / "on" / "run" / "ledger.csv"))


def test_ingest_history_names_the_foreign_engine(tmp_path, capsys):
    df = pd.read_csv(os.path.join(DATA, "null_panel.csv"))
    card = grid.load_card(os.path.join(DATA, "null_panel_card.json"))
    full = grid.enumerate_specs(card)
    specs = grid.thin(full, 12, keep_keys=[grid.resolve_prereg(card, full)])
    out = polyglot.export(df, card, specs, str(tmp_path / "stata_run"), lang="stata",
                          data_path=os.path.join(DATA, "null_panel.csv"))
    led = search.run(df, card, specs=specs)
    raw = led[["key", "label", "coef", "se", "t", "p", "n", "status"]].astype(object).copy()
    raw.loc[raw.index[0], ["coef", "se", "t", "p", "status"]] = [".", ".", ".", ".", "error: r(2000)"]
    raw.loc[raw.index[1], ["coef", "se", "t", "p", "status"]] = [".", ".", ".", ".", "unsupported: no such command"]
    raw.to_csv(os.path.join(out["dir"], "ledger_raw.csv"), index=False)
    hist = tmp_path / "h.jsonl"
    cli.main(["ingest", out["dir"], "--no-plot", "--history", str(hist), "--actor-id", "ra-2"])
    assert json.loads(capsys.readouterr().out)["history"]["n_records"] == len(specs)
    recs = _read(hist)
    assert len(recs) == len(specs)
    for rec in recs:
        assert rec["engine"] == {"name": "stata", "version": "not recorded", "language": "stata",
                                 "adapter": {"name": "phack", "version": rec["engine"]["adapter"]["version"]}}
        assert rec["call"]["code"] == "do run_specs.do" and rec["call"]["language"] == "stata"
        assert rec["actor"] == {"type": "script", "id": "ra-2"}
        assert rec["search"] == {"id": "stata_run", "procedure": "exhaustive"}
        assert rec["data"]["name"] == "data.csv"           # the copy the runner estimated on
        assert rec["data"]["sha256"] == _sha256(os.path.join(out["dir"], "data.csv"))
        assert "distribution" not in rec["result"].get("inference", {})
    assert recs[0]["result"] == {"status": "failed", "estimate": None,
                                 "error": {"kind": "error", "message": "r(2000)"}}
    assert recs[1]["result"] == {"status": "unsupported", "estimate": None,
                                 "error": {"kind": "unsupported", "message": "no such command"}}
    assert recs[0]["sample"]["n_obs"] is None
    ok = led.set_index("key")
    for rec in recs[2:]:
        assert rec["result"]["status"] == "ok"
        assert rec["result"]["estimate"] == pytest.approx(ok.loc[rec["ext"]["phack"]["key"], "coef"], rel=1e-12)
    # the null panel has non-positive outcomes, so phack's log is a shifted log: no spec for those rows
    for rec in recs:
        logged = json.loads(led.set_index("key").loc[rec["ext"]["phack"]["key"], "spec_json"])["y_transform"] == "log"
        assert ("spec" not in rec) == logged
    assert str(tmp_path) not in hist.read_text(encoding="utf-8")


# ------------------------------------------------- one file, two tools

def test_appending_to_a_file_statspai_wrote(tmp_path):
    """Four records written by the StatsPAI MCP server, then two phack searches on the same
    data files. The StatsPAI lines stay as they were, `seq` stays the line number, and the
    three specifications both tools ran carry one key and the same numbers."""
    hist = tmp_path / "specification-history.jsonl"
    shutil.copy(os.path.join(FIX, "statspai_records.jsonl"), hist)
    theirs_raw = hist.read_bytes()
    n_theirs = theirs_raw.count(b"\n")
    assert n_theirs == 4
    written = []
    for card_raw, data_name, run_id in ((PANEL_CARD, "null_panel.csv", "panel"), (IV_CARD, "null_iv.csv", "iv")):
        led, man, card = _run(card_raw, data_name)
        written += history.append(hist, history.to_records(led, man, card, run_id=run_id))
    recs = _read(hist)                                 # every line valid, seq == line number
    assert hist.read_bytes().startswith(theirs_raw)
    assert [r["seq"] for r in written] == list(range(n_theirs + 1, len(recs) + 1))
    assert [r["engine"]["name"] for r in recs] == ["statspai"] * n_theirs + ["phack"] * len(written)
    assert all("spec_key" in r for r in written)
    mine = {r["spec_key"]: r for r in recs[n_theirs:]}
    shared = [r for r in recs[:n_theirs] if r["result"]["status"] == "ok"]
    assert len(shared) == 3
    for rec in shared:
        twin = mine[rec["spec_key"]]                    # KeyError here means the keys diverged
        assert twin["data"]["sha256"] == rec["data"]["sha256"]          # same bytes
        assert twin["sample"]["n_obs"] == rec["sample"]["n_obs"]
        # the same least-squares problem on the same bytes: equal up to rounding
        assert twin["result"]["estimate"] == pytest.approx(rec["result"]["estimate"], rel=1e-9)
        if rec["spec"]["vce"]["type"] == "hc1":
            assert twin["result"]["std_error"] == pytest.approx(rec["result"]["std_error"], rel=1e-9)
    assert recs[n_theirs - 1]["result"]["status"] == "failed"           # a failed call is a line too


def test_dataframe_rows_and_csv_rows_give_the_same_records(tmp_path):
    led, man, card = _run(PANEL_CARD, "null_panel.csv")
    led.to_csv(tmp_path / "ledger.csv", index=False)
    a = history.to_records(led, man, card, run_id="r", timestamp="2026-01-01T00:00:00Z")
    b = history.to_records(pd.read_csv(tmp_path / "ledger.csv"), man, card, run_id="r",
                           timestamp="2026-01-01T00:00:00Z")
    for x, y in zip(a, b):
        x.pop("record_id"); y.pop("record_id")
    assert a == b and len(a) == len(led)


def test_append_refuses_a_torn_file_and_a_nan(tmp_path):
    led, man, card = _run(IV_CARD, "null_iv.csv")
    recs = history.to_records(led, man, card)
    assert all("search" not in r for r in recs)        # no run id, no search block
    torn = tmp_path / "torn.jsonl"
    torn.write_bytes(b'{"seq": 1')
    with pytest.raises(history.HistoryError, match="newline"):
        history.append(torn, recs)
    assert torn.read_bytes() == b'{"seq": 1'
    good = tmp_path / "good.jsonl"
    history.append(good, recs)
    before = good.read_bytes()
    bad = [dict(recs[0], record_id="a" * 12), dict(recs[1], record_id="b" * 12, duration_ms=float("nan"))]
    with pytest.raises(history.HistoryError, match="JSON"):
        history.append(good, bad)
    assert good.read_bytes() == before                 # all or nothing
    assert not os.path.exists(str(good) + ".lock")
    with pytest.raises(history.HistoryError):
        history.make_actor("robot")


def test_processes_appending_at_once_leave_whole_lines(tmp_path):
    hist = tmp_path / "h.jsonl"
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from phack import history\n"
            "rec = json.loads(sys.argv[3])\n"
            "for i in range(40):\n"
            "    history.append(sys.argv[2], [dict(rec, record_id=f'{sys.argv[4]}-{i:06d}') for _ in range(1)])\n")
    led, man, card = _run(IV_CARD, "null_iv.csv")
    rec = history.to_records(led, man, card, run_id="r")[0]
    scripts = os.path.join(HERE, "..", "scripts")
    procs = [subprocess.Popen([sys.executable, "-c", code, scripts, str(hist), json.dumps(rec), f"proc{j}"])
             for j in range(3)]
    assert [p.wait(timeout=300) for p in procs] == [0, 0, 0]
    assert len(_read(hist)) == 120


def test_history_imports_nothing_heavy():
    """history.py is standard library only: it must not pull in StatsPAI, pandas or numpy."""
    with open(os.path.join(HERE, "..", "scripts", "phack", "history.py"), encoding="utf-8") as fh:
        src = fh.read()
    imported = set(re.findall(r"^\s*(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)", src, flags=re.M))
    assert imported <= {"__future__", "hashlib", "json", "math", "os", "re", "sys", "time", "uuid", "datetime"}
