"""
Specification history: the ledger of a run as one JSON line per estimate.

`ledger.csv` is one search, in phack's own columns. A specification history is
a file that outlives the search and that other tools append to as well: the
StatsPAI MCP server writes the same record format. `phack search --history
PATH` and `phack ingest --history PATH` append one `estimate` record per ledger
row to PATH. Without the flag nothing here runs.

  to_records()   ledger rows + manifest + card  ->  list of records
  append()       append records to the file, numbering them by line
  spec_label(), spec_key()   the label and key of a restated specification

A record restates the specification in a fixed vocabulary (`spec`) and hashes
a one-line label of it (`spec_key`, `sk1:` plus 16 hex digits of SHA-256), so
that the same specification run by two tools carries the same key. The label
grammar and the conventions are the ones StatsPAI uses, on purpose: the two
must agree character for character. phack's own 12-hex key stays in
`ext.phack.key`.

A row is written without `spec` when phack's choice has no exact counterpart
in that vocabulary. `ext.phack.spec_note` then says why. See
docs/specification-history.md for the cases.

Standard library only. This module does not import pandas, numpy or StatsPAI;
a DataFrame is accepted through its `to_dict("records")` method.
"""
from __future__ import annotations

import hashlib, json, math, os, re, sys, time, uuid
from datetime import datetime, timezone

SCHEMA_VERSION = "0.2"
KEY_PREFIX = "sk1:"
ACTOR_TYPES = ("human", "agent", "script")

# Top-level field order of a written line.
FIELD_ORDER = ("schema_version", "record_type", "seq", "record_id", "timestamp", "actor",
               "engine", "call", "spec", "spec_key", "data", "sample", "result", "plan",
               "parent", "search", "duration_ms", "ext")

_TOKEN = re.compile(r"^[^\s|+;=]+$")
_ERROR_MAX = 500
_DIAGNOSTICS = ("first_stage_F", "ar_p", "kappa", "n_instruments", "n_left", "n_right",
                "n_stacks", "n_treated_cohorts")
_PLAIN_VCOV = ("iid", "hc0", "hc1", "hc2", "hc3")
_IV_ESTIMATORS = {"2sls": "iv2sls", "liml": "liml"}
# imputation rules that cannot put a zero or a negative into a positive column
_KEEPS_POSITIVE = ("listwise", "mean", "median", "ffill", "interp")
_RUNNER_CALL = {"stata": ("do {runner}", "stata"), "r": ("Rscript {runner}", "shell"),
                "python": ("python {runner}", "shell"), "statspai": ("python {runner}", "shell")}
_RUNNER_LANGUAGE = {"stata": "stata", "r": "r", "python": "python", "statspai": "python"}


class HistoryError(ValueError):
    """A record could not be built or written as the format requires."""


class _NoSpec(Exception):
    """The row cannot be restated in the fixed vocabulary."""


# --------------------------------------------------------------------------
# Canonical label and key (grammar sk1). Must stay identical to StatsPAI's.
# --------------------------------------------------------------------------

def _tok(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _join(names) -> str:
    return "+".join(sorted(str(n) for n in (names or []))) or "none"


def spec_label(spec: dict) -> str:
    """Canonical label of a specification. Ten parts joined by `" | "`; lists
    are sorted by code point and joined with `+`; an empty list is `none`:

        est=<estimator> | y=<outcome>:<transform> | d=<treatment>:<transform>
         | x=<controls> | fe=<fixed_effects> | iv=<instruments>
         | vce=<type>[/<cluster>] | w=<weights> | s=<sample> | o=<k=v;...>
    """
    vce = spec.get("vce") or {}
    v = str(vce.get("type") or "iid")
    if vce.get("cluster"):
        v += "/" + _join(vce["cluster"])
    opts = spec.get("options") or {}
    o = ";".join(f"{k}={_tok(opts[k])}" for k in sorted(opts)) or "none"
    return " | ".join([
        f"est={spec['estimator']}",
        f"y={spec['outcome']}:{spec.get('outcome_transform') or 'level'}",
        f"d={spec.get('treatment') or 'none'}:{spec.get('treatment_transform') or 'level'}",
        f"x={_join(spec.get('controls'))}",
        f"fe={_join(spec.get('fixed_effects'))}",
        f"iv={_join(spec.get('instruments'))}",
        f"vce={v}",
        f"w={spec.get('weights') or 'none'}",
        f"s={spec.get('sample') or 'full'}",
        f"o={o}",
    ])


def spec_key(spec: dict) -> str:
    """`sk1:` plus the first 16 hex digits of SHA-256 of the label."""
    return KEY_PREFIX + hashlib.sha256(spec_label(spec).encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# Values out of a ledger row (a DataFrame row, or a row read back from CSV)
# --------------------------------------------------------------------------

def _plain(v):
    """A Python scalar, with missing values as None."""
    if v is not None and not isinstance(v, (str, bytes, list, tuple, dict)) and hasattr(v, "item"):
        v = v.item()                      # numpy scalar, without importing numpy
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _num(v):
    v = _plain(v)
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            return None
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def _int(v):
    v = _num(v)
    if v is None or v != int(v) or v < 0:
        return None
    return int(v)


def _bool(v):
    v = _plain(v)
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, str):
        return {"true": True, "false": False}.get(v.strip().lower())
    return bool(v)


def _rows(ledger) -> list:
    if hasattr(ledger, "to_dict"):
        return ledger.to_dict("records")
    return [dict(r) for r in ledger]


# --------------------------------------------------------------------------
# Spec (phack) -> spec (fixed vocabulary)
# --------------------------------------------------------------------------

def _name(value, what) -> str:
    if not isinstance(value, str) or not _TOKEN.match(value):
        raise _NoSpec(f"{what} {value!r} cannot be written as one token")
    return value


def _option(key, value):
    """An option value as a string, an integer or a boolean. A whole number is
    an integer and any other number its shortest repr, as StatsPAI writes it."""
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _NoSpec(f"option {key} is not finite")
        return int(value) if value == int(value) else repr(value)
    return _name(value, f"option {key}")


def _transform(kind, column, imputation, positive) -> str:
    if kind in ("level", "std"):
        return kind
    if kind == "log":
        # phack's log adds a shift when the variable has a value <= 0. Only a
        # variable known to be strictly positive is the plain logarithm.
        if positive is not None and column in positive and imputation in _KEEPS_POSITIVE:
            return "log"
        raise _NoSpec(f"log of {column}: not known to be strictly positive, and phack "
                      "shifts a variable with non-positive values before taking logs")
    raise _NoSpec(f"transform {kind!r} has no counterpart in the fixed vocabulary")


def _cluster_names(sj) -> list:
    cl = sj.get("cluster")
    if cl is None or cl == "None":
        return []
    return [str(c) for c in cl] if isinstance(cl, (list, tuple)) else [str(cl)]


def canonical_spec(sj: dict, card: dict, positive=None) -> dict:
    """Restate one `spec_json` in the fixed vocabulary, or raise `_NoSpec`.

    Conventions, shared with StatsPAI. The card's treatment is `treatment` and
    the controls are `controls`; an interaction `a*b` (phack enters the product
    only) is the control `a#b` with the parts sorted. With instruments the
    treatment is the endogenous regressor. A regression discontinuity has no
    treatment column and always carries `running`, `cutoff` and `kernel` as
    options. Every other choice is an option under phack's own axis name, and
    is written only when it departs from doing nothing (no outlier rule,
    listwise deletion, no lag, every unit kept).
    """
    design = card.get("design") or "ols"
    if design not in ("ols", "rct", "did", "rdd", "iv"):
        raise _NoSpec(f"design {design!r}")
    imputation = sj.get("imputation") or "listwise"
    options = {}
    spec = {}
    if design == "iv":
        if sj.get("iv_estimator") not in _IV_ESTIMATORS:
            raise _NoSpec(f"IV estimator {sj.get('iv_estimator')!r}")
        spec["estimator"] = _IV_ESTIMATORS[sj["iv_estimator"]]
    elif design == "rdd":
        spec["estimator"] = "rd_llr"
    else:
        if sj.get("ev_window") is not None:
            raise _NoSpec("event-study row: the estimate is a combination of event-time "
                          "coefficients, which the fixed vocabulary has no estimator for")
        did = sj.get("did_estimator") or "twfe"
        if did != "twfe":
            raise _NoSpec(f"{did}: the staggered-adoption convention names the first-treatment-period "
                          "column as the treatment, and phack has only the 0/1 indicator")
        spec["estimator"] = "ols"
    outcome = _name(sj.get("outcome"), "outcome")
    spec["outcome"] = outcome
    y_transform = _transform(sj.get("y_transform") or "level", outcome, imputation, positive)
    if y_transform != "level":
        spec["outcome_transform"] = y_transform
    if design == "rdd":
        if (sj.get("d_transform") or "level") != "level":
            raise _NoSpec("a treatment transform on a regression discontinuity")
        spec["treatment"] = None
    else:
        treatment = _name(sj.get("treatment"), "treatment")
        d_transform = _transform(sj.get("d_transform") or "level", treatment, imputation, positive)
        spec["treatment"] = treatment
        if d_transform != "level":
            spec["treatment_transform"] = d_transform
    controls = [_name(c, "control") for c in (sj.get("controls") or [])]
    for term in sj.get("interactions") or []:
        parts = str(term).split("*")
        if len(parts) != 2:
            raise _NoSpec(f"interaction {term!r}")
        controls.append("#".join(sorted(_name(p, "interaction") for p in parts)))
    spec["controls"] = sorted(set(controls))
    spec["fixed_effects"] = sorted({_name(f, "fixed effect") for f in (sj.get("fe") or [])})
    spec["instruments"] = sorted({_name(z, "instrument") for z in (sj.get("instruments") or [])}
                                 if design == "iv" else [])
    vcov, clusters = sj.get("vcov"), [_name(c, "cluster") for c in _cluster_names(sj)]
    if vcov in _PLAIN_VCOV and not clusters:
        spec["vce"] = {"type": vcov}
    elif vcov == "cluster" and len(clusters) == 1:
        spec["vce"] = {"type": "cluster", "cluster": clusters}
    elif vcov == "twoway" and len(set(clusters)) == 2:
        spec["vce"] = {"type": "twoway", "cluster": sorted(clusters)}
    else:
        raise _NoSpec(f"variance {vcov!r} with cluster {sj.get('cluster')!r}")
    if sj.get("weight") not in (None, "None", ""):
        spec["weights"] = _name(sj["weight"], "weight")
    if (sj.get("subsample") or "full") != "full":
        spec["sample"] = _name(sj["subsample"], "subsample")
    if (sj.get("outlier_rule") or "none") != "none":
        options["outlier_rule"] = sj["outlier_rule"]
        options["outlier_basis"] = card.get("outlier_basis") or "outcome"
    if imputation != "listwise":
        options["imputation"] = imputation
    if sj.get("lag"):
        options["lag"] = int(sj["lag"])
    if design == "did" and (sj.get("comparison_group") or "all") != "all":
        options["comparison_group"] = sj["comparison_group"]
    if design == "rdd":
        options["running"] = _name(card.get("running"), "running variable")
        options["cutoff"] = float(card.get("cutoff") or 0.0)
        options["kernel"] = sj.get("kernel") or "triangular"
        bw = sj.get("bandwidth")
        if isinstance(bw, (list, tuple)) and len(bw) == 2 and bw[0] == "abs":
            options["bandwidth"] = float(bw[1])
        elif isinstance(bw, (int, float)) and not isinstance(bw, bool):
            options["bw_multiplier"] = float(bw)
            options["bw_selector"] = sj.get("bw_selector") or "rot"
        else:
            raise _NoSpec(f"bandwidth {bw!r}")
        options["poly"] = int(sj.get("poly", 1))
        options["donut"] = float(sj.get("donut") or 0.0)
        options["rdd_inference"] = sj.get("rdd_inference") or "conventional"
    if options:
        spec["options"] = {k: _option(k, options[k]) for k in sorted(options)}
    return spec


# --------------------------------------------------------------------------
# Record assembly
# --------------------------------------------------------------------------

def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _utc(stamp):
    """The manifest's local time with offset, as UTC. None when it has no offset."""
    try:
        t = datetime.strptime(str(stamp), "%Y-%m-%dT%H:%M:%S%z")
    except ValueError:
        return None
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub(text: str) -> str:
    home = os.path.expanduser("~")
    return text.replace(home, "~") if len(home) > 1 else text


def make_actor(type="script", id=None, model=None) -> dict:
    if type not in ACTOR_TYPES:
        raise HistoryError(f"actor type must be one of {ACTOR_TYPES}, not {type!r}")
    actor = {"type": type}
    if id:
        actor["id"] = str(id)[:120]
    if model:
        actor["model"] = str(model)[:200]
    return actor


def _data_block(manifest, data_path) -> dict:
    mdata = manifest.get("data") or {}
    path = data_path or mdata.get("path")
    if path and os.path.isfile(path):
        data = {"sha256": file_sha256(path), "hash_status": "sha256", "hash_basis": "file_bytes"}
    else:
        data = {"sha256": None, "hash_status": "not_hashed",
                "note": "the data file was not found when the history was written"}
    data["source_type"] = "local"
    if path:
        data["name"] = os.path.basename(str(path).rstrip("/\\"))
    data["n_rows"] = _int(mdata.get("n_rows"))
    data["n_cols"] = _int(mdata.get("n_cols"))
    return data


def _result(row, level=0.95) -> dict:
    """`result` of one row. Every phack interval, and the one `phack ingest`
    rebuilds for a foreign runner, is a 95% interval."""
    status = str(_plain(row.get("status")) or "error: no status recorded")
    if status != "ok":
        head, _, rest = status.partition(":")
        rest = rest.strip()
        if head.strip().lower() == "unsupported":
            kind = "unsupported"
        else:
            # "error: ValueError: message" -> kind ValueError
            first, sep, _ = rest.partition(":")
            kind = first.strip() if sep and re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", first.strip()) else "error"
        return {"status": "unsupported" if kind == "unsupported" else "failed", "estimate": None,
                "error": {"kind": kind, "message": (_scrub(rest or status)[:_ERROR_MAX] or status)}}
    res = {"status": "ok", "estimand": None, "term": None,
           "estimate": _num(row.get("coef")), "std_error": _num(row.get("se"))}
    low, high = _num(row.get("ci_low")), _num(row.get("ci_high"))
    res["ci"] = [low, high] if low is not None or high is not None else None
    res["ci_level"] = level if res["ci"] is not None else None
    res["ci_method"] = None
    p = _num(row.get("p"))
    res["p_value"] = p if p is not None and 0 <= p <= 1 else None
    if _num(row.get("t")) is not None:
        res["statistic"] = {"name": "t", "value": _num(row.get("t"))}
    return res


def _run_block(manifest) -> dict:
    """What belongs to the whole search and not to one estimate."""
    run = {}
    for k in ("seed", "alpha"):
        if manifest.get(k) is not None:
            run[k] = manifest[k]
    card = manifest.get("card") or {}
    for src, dst in (("name", "card_name"), ("sha1", "card_sha1"), ("direction", "direction")):
        if card.get(src) is not None:
            run[dst] = card[src]
    grid = manifest.get("grid") or {}
    for k in ("n_specs", "thinned_to", "sha1_of_keys"):
        if grid.get(k) is not None:
            run["grid_" + k] = grid[k]
    if isinstance(manifest.get("null"), dict):
        run["null"] = {k: v for k, v in manifest["null"].items() if v is not None}
    return run


def to_records(ledger, manifest: dict, card: dict, *, run_id=None, actor=None,
               data_path=None, positive=None, timestamp=None) -> list:
    """One `estimate` record per ledger row, in ledger order.

    ledger     the ledger: a DataFrame, or an iterable of row dicts
    manifest   the run's manifest.json (version, data, grid, procedure, seed)
    card       the loaded design card
    run_id     `search.id`; the CLI passes the run directory's name
    actor      `{"type": ..., "id": ..., "model": ...}`; default `{"type": "script"}`
    data_path  the file the estimates were computed on, hashed with SHA-256
               (default: the manifest's data path)
    positive   names of columns known to be strictly positive in that file.
               A `log` transform is restated as the plain logarithm only for these
    timestamp  RFC 3339 UTC; default the manifest's time, else now

    Records carry no `seq`: `append` numbers them. Failed and unsupported rows
    are records too.
    """
    from . import __version__
    actor = dict(actor) if actor else {"type": "script"}
    if actor.get("type") not in ACTOR_TYPES:
        raise HistoryError(f"actor type must be one of {ACTOR_TYPES}")
    language = manifest.get("language")                # set by `phack ingest` only
    runner = manifest.get("runner")
    version = str(manifest.get("phack_version") or __version__)
    design = card.get("design") or "ols"
    if language:
        engine = {"name": str(language), "version": "not recorded",
                  "language": _RUNNER_LANGUAGE.get(language, str(language)),
                  "adapter": {"name": "phack", "version": version}}
    else:
        engine = {"name": "phack", "version": version, "language": "python",
                  "runtime": "Python " + sys.version.split()[0]}
    data = _data_block(manifest, data_path)
    stamp = timestamp or _utc(manifest.get("timestamp")) or _now()
    procedure = (manifest.get("procedure") or {}).get("name") or "exhaustive"
    run = _run_block(manifest)
    prereg = manifest.get("preregistered_key")
    subsamples = card.get("subsamples") or {}
    positive = None if positive is None else set(positive)

    out = []
    for row in _rows(ledger):
        key = str(_plain(row.get("key")))
        ext = {"key": key, "design": design}
        for col in ("label", "idx", "order", "k", "resid_var", "p_dir", "p_pilot", "coef_pilot", "n_pilot"):
            v = _plain(row.get(col))
            if v is not None and not (isinstance(v, float) and not math.isfinite(v)):
                ext[col] = v
        for col in ("psd_ok", "sign_ok"):
            if _bool(row.get(col)) is not None:
                ext[col] = _bool(row[col])
        flags = sorted(c[5:] for c in row if str(c).startswith("flag_") and _bool(row[c]))
        if flags:
            ext["flags"] = flags
        if prereg and key == prereg:
            ext["preregistered"] = True

        try:
            sj = json.loads(row["spec_json"]) if isinstance(_plain(row.get("spec_json")), str) else None
        except ValueError:
            sj = None
        spec = None
        if sj is None:
            sj = {}
            ext["spec_note"] = "the row has no spec_json"
        else:
            try:
                spec = canonical_spec(sj, card, positive)
            except _NoSpec as exc:
                ext["spec_note"] = str(exc)[:300]

        if language:
            template, call_language = _RUNNER_CALL.get(language, ("{runner}", "shell"))
            call = {"code": template.format(runner=runner or "the exported runner"),
                    "language": call_language}
            if runner:
                call["entrypoint"] = str(runner)
                ext["runner"] = str(runner)
            ext["call_note"] = "the runner fits every row of specs.csv; this record is the row with this key"
        else:
            call = {"code": "phack.search.run(data, card, specs=[s for s in "
                            f"phack.grid.enumerate_specs(card) if s.key() == {key!r}])",
                    "language": "python", "entrypoint": "phack.search.run"}
        if isinstance(manifest.get("seed"), int) and not isinstance(manifest.get("seed"), bool):
            call["seed"] = manifest["seed"]

        result = _result(row)
        ok = result["status"] == "ok"
        clusters = _cluster_names(sj)
        if ok:
            if design != "rdd" and sj.get("ev_window") is None and isinstance(sj.get("treatment"), str):
                result["term"] = sj["treatment"]
            inference = {}
            if isinstance(sj.get("vcov"), str):
                inference["vce"] = sj["vcov"]
            if clusters:
                inference["cluster"] = clusters
            if _num(row.get("df")) is not None:
                inference["df"] = _num(row.get("df"))
            if not language:
                inference["distribution"] = "t"       # every phack estimator uses t(df)
            inference["sided"] = "two"                # `p` is two-sided; p_dir is in ext.phack
            result["inference"] = inference
            diagnostics = [{"name": c, "value": _num(row.get(c))} for c in _DIAGNOSTICS
                           if _num(row.get(c)) is not None]
            if design == "rdd" and _num(row.get("bandwidth")) is not None:
                diagnostics.append({"name": "bandwidth", "value": _num(row.get("bandwidth"))})
            if diagnostics:
                result["diagnostics"] = diagnostics

        sample = {"n_obs": _int(row.get("n")) if ok else None}
        groups = _int(row.get("n_clusters"))
        if groups is not None and len(clusters) == 1:
            sample["n_clusters"] = {clusters[0]: groups}
        elif groups is not None:
            ext["n_clusters"] = groups                # two-way: one number, not one per variable
        name = sj.get("subsample") or "full"
        sample["restrictions"] = [str(subsamples[name])] if name != "full" and subsamples.get(name) else []

        rec = {"schema_version": SCHEMA_VERSION, "record_type": "estimate",
               "record_id": str(uuid.uuid4()), "timestamp": stamp, "actor": dict(actor),
               "engine": dict(engine), "call": call}
        if spec is not None:
            rec["spec"] = spec
            rec["spec_key"] = spec_key(spec)
        rec["data"] = dict(data)
        rec["sample"] = sample
        rec["result"] = result
        rec["plan"] = None
        rec["parent"] = None
        if run_id:
            search = {"id": str(run_id), "procedure": procedure}
            if _bool(row.get("reported")) is not None:
                search["reported"] = _bool(row["reported"])
            rec["search"] = search
        ms = _num(row.get("ms"))
        if ms is not None and ms >= 0:
            rec["duration_ms"] = ms
        if run:
            ext["run"] = run
        rec["ext"] = {"phack": ext}
        out.append(rec)
    return out


# --------------------------------------------------------------------------
# Appending
# --------------------------------------------------------------------------

class _Lock:
    """Exclusive lock file next to the history, so two writers cannot read the
    same last line number. A lock older than 60 s is taken as abandoned."""

    def __init__(self, path, timeout=10.0):
        self.path, self.timeout = str(path) + ".lock", timeout

    def __enter__(self):
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return self
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.path) > 60:
                        os.unlink(self.path)
                        continue
                except OSError:
                    continue              # the holder released it between the two calls
                if time.monotonic() > deadline:
                    raise HistoryError(f"could not lock {os.path.basename(self.path)}")
                time.sleep(0.02)

    def __exit__(self, *exc):
        try:
            os.unlink(self.path)
        except OSError as err:
            print(f"[phack history: lock file not removed: {err}]", file=sys.stderr)


def _count_lines(path) -> int:
    """Lines in the file. Refuses a file whose last line is torn, so a new
    record is never glued onto half of an old one."""
    if not os.path.exists(path):
        return 0
    lines, last = 0, b"\n"
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            lines += chunk.count(b"\n")
            last = chunk[-1:]
    if last != b"\n":
        raise HistoryError(f"{os.path.basename(str(path))} does not end with a newline; "
                           "its last record may be torn")
    return lines


def _dump(record: dict) -> bytes:
    ordered = {k: record[k] for k in FIELD_ORDER if k in record}
    ordered.update({k: record[k] for k in sorted(record) if k not in ordered})
    line = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return line.encode("utf-8") + b"\n"


def append(path, records) -> list:
    """Append `records` to the history at `path`, one line each, and return
    them as written.

    `seq` is the line number, assigned under a lock file so that two processes
    writing the same file never share one. Records already in the file, from
    this or another tool, are never rewritten. All lines are serialised before
    the file is touched, go out through a descriptor opened with O_APPEND, and
    are synced before the lock is released. Raises `HistoryError` and writes
    nothing when a record is not valid JSON (a NaN, for one).
    """
    path = str(path)
    records = [dict(r) for r in records]
    if not records:
        return []
    with _Lock(path):
        start = _count_lines(path)
        blob = bytearray()
        for i, rec in enumerate(records, 1):
            rec["seq"] = start + i
            try:
                blob += _dump(rec)
            except (TypeError, ValueError) as exc:
                raise HistoryError(f"record {i} is not valid JSON: {exc}") from exc
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            view = memoryview(bytes(blob))
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
    return records
