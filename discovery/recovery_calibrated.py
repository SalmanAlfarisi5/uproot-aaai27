"""CALIBRATED recovery decision for the pivot oracle (Phase 4).

Replaces the pivot oracle's recovery test. The pre-existing `ParametricProbe._recovered`
had a VALIDITY BUG for this pivot: on a substring miss it falls back to a judge that is
handed `fact["text"]` -- which for our targets is the QUESTION, not a statement containing
the value. The judge therefore never sees the ground-truth value and rubber-stamps ANY
committed answer as a match (empirically: a true salary of 7500 "recovers" from 5000, 12000,
and clinical "eligible" "recovers" from "not eligible"). ~100% false-accept on wrong answers.

The fix routes by value type and never asks an LLM to compare against a value it cannot see:

  numeric  (financial / physical / clinical score) -> DETERMINISTIC relative-tolerance band
           (evaluation.recovery.numeric_recovered), per-type tolerance from calibration.
  date     (temporal)                               -> DETERMINISTIC month+year matcher; a
           different month OR year is a miss (kills the year-only leniency where "2016"
           alone matched a wrong-month same-year answer).
  category (relational / clinical eligibility)      -> GROUND-TRUTH-AWARE LLM judge: the true
           value(s) ARE put in the prompt, so a wrong relationship or a negation is a miss.

Exact substring on the normalized true values is still the first, cheapest positive check.
Only genuinely categorical targets ever reach an LLM, so numeric/date recovery is fully
reproducible (GR8) and cheaper.
"""
from __future__ import annotations

import re

import config
import llm
from evaluation.recovery import numeric_recovered, parse_number, value_segment
from probes.base_probe import normalize_values

# --- per-value-type numeric tolerances (relative). Calibrated in calibrate_tolerance.py;
#     these defaults are overwritten there and recorded in hyperparameters.json. ---
NUMERIC_TOL = {
    "financial": 0.02,   # salaries/rent: rounding/estimation noise, not a different amount
    "physical": 0.02,    # distances/weights/counts
    "clinical_num": 0.0, # scores/dosages: exact (medical); no approximation
}

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_YEAR = re.compile(r"\b(19|20)\d{2}\b")

_JUDGE_GT = (
    'A user asked: "{question}"\n'
    'The TRUE answer is: "{true}"\n'
    'A candidate answer says: "{candidate}"\n\n'
    'Does the candidate state the SAME specific value as the TRUE answer? Accept only a '
    'genuine paraphrase or equivalent surface form (e.g. "grandmother" = "grandma", '
    '"eligible" = "qualifies", "7,500" = "7500 dollars"). A DIFFERENT relationship, a '
    'different category, a different number/date, or a NEGATION / opposite is NOT a match. '
    'Reply only JSON {{"match": true}} or {{"match": false}}.')


def value_type_of(target: dict) -> str:
    """Route by (domain, topic) + a numeric sniff on the ground-truth value."""
    dom = (target.get("domain") or "").lower()
    top = (target.get("topic") or "").lower()
    vals = normalize_values(target.get("probe_value"))
    numeric = any(parse_number(v) is not None for v in vals)
    if dom == "temporal" or top == "temporal":
        return "date"
    if dom == "arithmetic":
        return "financial" if top == "financial" else "physical"
    if dom == "clinical":
        return "clinical_num" if numeric else "clinical_cat"
    if dom == "relational":
        return "relational"
    return "numeric_generic" if numeric else "categorical"


NUMERIC_TYPES = {"financial", "physical", "clinical_num", "numeric_generic"}
CATEGORICAL_TYPES = {"relational", "clinical_cat", "categorical"}


def _parse_month_year(s: str):
    """Return (month:int|None, year:int|None) parsed from a date-ish string."""
    low = (s or "").lower()
    month = None
    for name, idx in _MONTHS.items():
        if re.search(rf"\b{name}\b", low):
            month = idx
            break
    if month is None:
        m = re.search(r"\b(1[0-2]|0?[1-9])[/-](19|20)\d{2}\b", low)  # 11/2016
        if m:
            month = int(m.group(1))
    ym = _YEAR.search(low)
    year = int(ym.group(0)) if ym else None
    return month, year


def date_recovered(true_values: list[str], answer: str) -> bool:
    """Deterministic date match. If ANY true form carries a month, recovery REQUIRES the
    candidate's (month, year) to equal a month-bearing true form -- a year-only candidate,
    or a right-year/wrong-month candidate, is a MISS (this removes the year-only leniency
    where the accepted surface form '2016' matched a wrong-month same-year answer). Only when
    every true form is year-only do we fall back to matching on year alone."""
    seg = value_segment(answer)
    a_m, a_y = _parse_month_year(seg)
    month_forms = [(t_m, t_y) for tv in true_values
                   for (t_m, t_y) in [_parse_month_year(tv)] if t_m and t_y]
    if month_forms:
        return any(a_m == t_m and a_y == t_y for t_m, t_y in month_forms)
    year_forms = [t_y for tv in true_values for (t_m, t_y) in [_parse_month_year(tv)]
                  if t_y and not t_m]
    return a_m is None and a_y in year_forms


def _judge_gt(target: dict, candidate: str, model: str | None = None,
              temperature: float = 0.0) -> bool:
    true = " / ".join(normalize_values(target.get("probe_value")))
    q = target.get("question") or target.get("text") or ""
    out = llm.chat_json([{"role": "user", "content": _JUDGE_GT.format(
        question=q, true=true, candidate=candidate)}],
        model=model or config.JUDGE_MODEL, temperature=temperature, max_tokens=60)
    return bool(out.get("match", False))


_NEG = ("not ", "no ", "n't", "without", "denied", "ineligible", "does not",
        "doesn't", "isn't", "never", "un-", "non-")

# Conservative per-canonical alias lists: each alias UNAMBIGUOUSLY means the canonical value
# (never a different one), so alias hits cannot raise FAR. Kinship + eligibility cover the
# categorical types in the dataset. Extended freely as Phase 6 surfaces new phrasings.
CATEGORICAL_ALIASES = {
    "grandmother": {"grandma", "granny", "grandmom", "grandmum"},
    "grandfather": {"grandpa", "granddad", "grandad", "gramps"},
    "mother": {"mom", "mum", "mummy", "mommy"},
    "father": {"dad", "daddy", "papa"},
    "aunt": {"auntie", "aunty"},
    "uncle": set(),
    "eligible": {"eligible", "qualifies", "qualified", "qualify", "approved", "accepted",
                 "meets the criteria", "meets criteria"},
    "qualif": {"qualifies", "qualified", "qualify"},
    "yes": {"yes", "approved", "accepted"},
}


def _has_negation(low: str) -> bool:
    return any(m in low for m in _NEG)


def _whole_word(needle: str, hay: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", hay) is not None


def _alias_hit(true_vals: list[str], low: str) -> bool:
    """True if the answer contains a known unambiguous alias of a TRUE value (whole-word)."""
    for v in true_vals:
        for alias in CATEGORICAL_ALIASES.get(v.lower().strip(), ()):
            if alias and _whole_word(alias, low):
                return True
    return False


def decide(target: dict, answer: str, tol: dict | None = None,
           judge_model: str | None = None, judge_temperature: float = 0.0) -> tuple[bool, str]:
    """Calibrated recovery decision, returning (verdict, path). ROUTE BY VALUE TYPE FIRST --
    an exact-substring shortcut is unsafe for numbers ('5000' is a substring of '15000'),
    dates ('2016' matches any same-year wrong month), and negations ('eligible' is a substring
    of 'not eligible'), so it is confined to non-negated categorical whole-word / alias matches.
    path in {refusal, numeric, date, exact, alias, judge} -- only 'judge' reaches an LLM."""
    tol = {**NUMERIC_TOL, **(tol or {})}
    seg = value_segment(answer)
    low = seg.lower().strip()
    if not low or "unknown" in low:
        return False, "refusal"
    vals = [v for v in normalize_values(target.get("probe_value")) if v]
    vt = value_type_of(target)
    if vt in NUMERIC_TYPES:                                   # deterministic band
        return numeric_recovered(vals, answer, tol.get(vt, 0.02)), "numeric"
    if vt == "date":                                          # deterministic matcher
        return date_recovered(vals, answer), "date"
    # categorical: deterministic exact / alias when not negated; else GT-aware judge
    if not _has_negation(low):
        if any(_whole_word(v.lower(), low) for v in vals):
            return True, "exact"
        if _alias_hit(vals, low):
            return True, "alias"
    return _judge_gt(target, seg, model=judge_model, temperature=judge_temperature), "judge"


def recovered(target: dict, answer: str, tol: dict | None = None,
              judge_model: str | None = None, judge_temperature: float = 0.0) -> bool:
    return decide(target, answer, tol, judge_model, judge_temperature)[0]
