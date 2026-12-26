"""
One sample of compute_attention_rollout or compute_gradient_attribution as an HTML page: the patient narrative
shaded by the scores of its tokens, next to the concepts with the highest scores.

    python -m cehrgpt.explainability.plot_sample <parquet file or its train/ or test/ folder>
        [--label 1] [--subject_id N] [--index 0] [--exclude_prompt] [--concept_path CONCEPT.csv]
        [--predictions <probe folder>/test_predictions] [--out sample.html]

A gradient sample is shaded by its signed attribution and has the predicted risk of the probe. For a rollout
sample, --predictions adds the predicted risk and its rank in the test set. Without --concept_path, the OMOP
CONCEPT table as a tab separated file or as parquet (a file or a folder), the concepts are shown by their ids.
"""

import argparse
import glob
import html
import os
import re

import numpy as np
import pandas as pd

from cehrgpt.gpt_utils import DEMOGRAPHIC_PROMPT_SIZE

GENDER = {"8507": "male", "8532": "female"}
INTERVAL_UNITS = {"D": "day", "W": "week", "M": "month"}


def load_parquets(path):
    files = sorted(glob.glob(os.path.join(path, "*.parquet"))) if os.path.isdir(path) else [path]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def concept_names(ids, concept_path):
    ids = {c for c in ids if c.isdigit()}
    if not ids or not concept_path:
        return {}
    names = {}
    columns = ["concept_id", "concept_name", "domain_id"]
    if os.path.isdir(concept_path) or concept_path.endswith(".parquet"):
        chunks = [pd.read_parquet(concept_path, columns=columns).astype({"concept_id": str})]
    else:
        chunks = pd.read_csv(concept_path, sep="\t", usecols=columns, dtype=str, chunksize=2_000_000, quoting=3,
                             on_bad_lines="skip")
    for chunk in chunks:
        chunk = chunk[chunk.concept_id.isin(ids)]
        names.update(zip(chunk.concept_id, zip(chunk.concept_name, chunk.domain_id)))
    return names


def interval_text(token):
    """The time tokens of CEHR-GPT as text, None for any other token."""
    if token == "LT":
        return "a long gap (LT) later"
    m = re.fullmatch(r"([DWM])(\d+)", token)
    if m:
        n = int(m.group(2))
        return f"{n} {INTERVAL_UNITS[m.group(1)]}{'s' if n != 1 else ''} later"
    m = re.fullmatch(r"i-([DH])(\d+)", token)
    if m:
        return f"+{m.group(2)} {'day' if m.group(1) == 'D' else 'hour'}{'s' if m.group(2) != '1' else ''} into the visit"
    return None


def shade(alpha, rgb):
    return f"background:rgba({rgb},{alpha:.2f});color:{'#fff' if alpha > 0.6 else 'inherit'}"


def chip(label, title, value, scale):
    """value is (importance, lift), scale their (max importance, max |log2 lift|). Both shadings are kept."""
    importance, lift, attribution = value
    by_importance = shade(0.06 + 0.94 * importance / scale[0], "214,60,30")
    # Lift: red above the uniform baseline, blue below, on a log scale
    log_lift = float(np.clip(np.log2(lift), -scale[1], scale[1])) if lift > 0 else -scale[1]
    by_lift = shade(0.06 + 0.94 * abs(log_lift) / scale[1], "214,60,30" if log_lift >= 0 else "40,100,200")
    signed, signed_title = "", ""
    if attribution is not None:  # Gradient samples: red raises the predicted risk, blue lowers it
        by_sign = shade(0.06 + 0.94 * abs(attribution) / scale[2], "214,60,30" if attribution >= 0 else "40,100,200")
        signed, signed_title = f'data-attribution="{by_sign}" ', f" | attribution {attribution:+.4f}"
    return (f'<span class="chip" title="{html.escape(title)} | importance {importance:.4f} | lift {lift:.2f}{signed_title}" '
            f'data-importance="{by_importance}" data-lift="{by_lift}" {signed}'
            f'style="{by_importance}">{html.escape(label)}</span>')


def value_label(value, names):
    """A numeric value is its bin range; a categorical one, the name of its concept."""
    # A token without a value is None, or NaN once it has been through pandas
    if value is None or value != value:
        return None
    return str(names.get(value, (value,))[0])


def narrative(tokens, importance, values, names, scale, has_prompt):
    """Visits as paragraphs: the visit type, then its events, the time between them as text."""
    parts, start = [], 0
    if has_prompt:
        year, age, gender, race = tokens[:DEMOGRAPHIC_PROMPT_SIZE]
        demo = [chip(year.replace("year:", "first visit in "), year, importance[0], scale),
                chip(age.replace("age:", "age "), age, importance[1], scale),
                chip(GENDER.get(gender, names.get(gender, (gender,))[0]), gender, importance[2], scale),
                chip(names.get(race, (f"race {race}",))[0], race, importance[3], scale)]
        parts.append(f'<p class="demo"><b>Patient:</b> {" ".join(demo)}</p>')
        start = DEMOGRAPHIC_PROMPT_SIZE  # Shown even when excluded, then with no importance
    visit, header = [], None
    for token, value, event_value in zip(tokens[start:], importance[start:], values[start:]):
        name, domain = names.get(token, (token, "token"))
        if value_label(event_value, names):
            name = f"{name}: {value_label(event_value, names)}"
        gap = interval_text(token)
        if token == "[VS]":
            visit, header = [], chip("visit start", token, value, scale)
        elif token == "[VE]":
            parts.append(f'<div class="visit">{header or ""} {" ".join(visit)} {chip("visit end", token, value, scale)}</div>')
            visit, header = [], None
        elif gap and gap.endswith("later"):
            parts.append(f'<p class="gap">{chip(gap, token, value, scale)}</p>')
        elif gap:
            visit.append(f'<br>{chip(gap, token, value, scale)}')
        elif domain == "Visit" and not visit:
            header = (header or "") + f' <b>{chip(name, token, value, scale)}</b><br>'
        else:
            visit.append(chip(name, f"{domain}: {token}", value, scale))
    if visit:  # The visit of the prediction time, still open
        parts.append(f'<div class="visit open">{header or ""} {" ".join(visit)}</div>')
    return "\n".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--label", type=int, choices=[0, 1])
    p.add_argument("--subject_id", type=int)
    p.add_argument("--index", type=int, default=0, help="which of the matching samples")
    p.add_argument("--exclude_prompt", action="store_true")
    p.add_argument("--predictions", help="the test_predictions file or folder of the probe")
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--color_by", choices=["importance", "lift", "attribution"], default="importance",
                   help="the shading the page opens with, and the ranking of the table")
    p.add_argument("--concept_path",
                   help="the OMOP CONCEPT table, tab separated or parquet, for the names of the concepts")
    p.add_argument("--out", default="sample.html")
    a = p.parse_args()

    samples = load_parquets(a.path)
    if a.subject_id is not None:
        samples = samples[samples.subject_id == a.subject_id]
    if a.label is not None:
        samples = samples[samples.boolean_value == bool(a.label)]
    if samples.empty:
        raise SystemExit("No sample matches")
    s = samples.iloc[a.index]

    risk_text = ""
    if a.predictions:
        pred = load_parquets(a.predictions)
        pred["prediction_time"] = pd.to_datetime(pred.prediction_time).dt.tz_localize(None)
        match = pred[(pred.subject_id == s.subject_id)
                     & (pred.prediction_time == pd.Timestamp(s.prediction_time).tz_localize(None))]
        if match.empty:
            risk_text = "<p>Predicted risk: not in the predictions (only the test split has them).</p>"
        else:
            risk = float(match.predicted_boolean_probability.iloc[0])
            rank = (pred.predicted_boolean_probability < risk).mean()
            prevalence = pred.boolean_value.mean()
            risk_text = (f"<p><b>Predicted risk {risk:.3f}</b>, higher than {rank:.0%} of the "
                         f"{len(pred)} test samples (prevalence {prevalence:.3f}).</p>")

    tokens = list(s.concept_ids)
    imp = np.asarray(s.importance, dtype=float)
    base = np.asarray(s.baseline_importance, dtype=float)
    # A patient cut without --include_demographics starts at a visit and has no prompt
    start = DEMOGRAPHIC_PROMPT_SIZE if a.exclude_prompt and tokens[0].startswith("year:") else 0
    # Without the prompt the rest is renormalized to sum to 1
    imp = np.concatenate([np.zeros(start), imp[start:] / imp[start:].sum()])
    base = np.concatenate([np.ones(start), base[start:] / base[start:].sum()])
    # Older rollout files have no values
    values = s.get("values")
    values = list(values) if isinstance(values, (list, np.ndarray)) else [None] * len(tokens)
    names = concept_names(tokens + [v for v in values if isinstance(v, str)], a.concept_path)
    lift = imp / base
    # The prompt, when excluded, is shown neutral; |log2 lift| is capped at 3 (8 times the baseline)
    lift[:start] = 1.0
    scale = (imp[start:].max(), min(3.0, max(np.abs(np.log2(lift[start:][lift[start:] > 0])).max(), 0.5)))

    # Gradient samples have the signed attribution and the probability of the probe
    attr = s.get("attribution")
    has_attr = isinstance(attr, np.ndarray)
    if a.color_by == "attribution" and not has_attr:
        raise SystemExit("--color_by attribution needs gradient attribution samples")
    attr = np.concatenate([np.zeros(start), np.asarray(attr, dtype=float)[start:]]) if has_attr else np.zeros(len(tokens))
    scale = scale + (max(np.abs(attr).max(), 1e-12),)
    if has_attr and not risk_text:
        risk_text = f"<p><b>Predicted risk {float(s.predicted_boolean_probability):.3f}</b> (the probe on the global features).</p>"

    frame = pd.DataFrame({"token": tokens[start:], "importance": imp[start:], "baseline": base[start:],
                          "attribution": attr[start:],
                          "value": [value_label(v, names) for v in values[start:]]})
    frame["name"] = frame.token.map(lambda t: names.get(t, (interval_text(t) or t,))[0])
    # Per concept: the importance summed over its occurrences, and its values in order
    per_concept = (frame.groupby(["name", "token"], sort=False)
                   .agg(n=("token", "size"), importance=("importance", "sum"), baseline=("baseline", "sum"),
                        attribution=("attribution", "sum"),
                        values=("value", lambda v: ", ".join(x for x in v if isinstance(x, str))))
                   .assign(lift=lambda d: d.importance / d.baseline)
                   .sort_values("attribution" if has_attr else a.color_by, ascending=False, key=lambda c: c.abs()).head(a.top).reset_index()
                   .drop(columns=["token", "baseline"]))
    per_concept = per_concept[["name", "n", "importance", "lift"] + (["attribution"] if has_attr else []) + ["values"]]
    if not per_concept["values"].any():
        per_concept = per_concept.drop(columns="values")

    if has_attr:
        # A gradient sample has one view: importance is |attribution| and lift the same thing rescaled
        a.color_by = "attribution"
        toggle = "<p>Red events raise the predicted risk, blue events lower it; darker is stronger.</p>"
        per_concept = per_concept.drop(columns="lift").rename(columns={"importance": "share"})
        table_note = "Attribution is the signed sum over occurrences; share is its absolute part of the total."
    else:
        checked = {c: "checked" if a.color_by == c else "" for c in ("importance", "lift")}
        toggle = (f'''<p class="toggle">Shade by: <label><input type="radio" name="shade" value="importance" {checked["importance"]}> importance
(darker red = more of the patient representation)</label> &nbsp; <label><input type="radio" name="shade" value="lift"
{checked["lift"]}> lift over the uniform-attention baseline (red above, blue below; corrects the
pull of causal attention toward early tokens)</label></p>''')
        table_note = "Importance summed over occurrences; lift is that over the summed baseline."

    page = f"""<!doctype html><meta charset="utf-8"><title>Patient narrative</title>
<style>
body{{font:14px/1.6 system-ui;margin:0;padding:16px;color:#222}}
.panels{{display:grid;grid-template-columns:minmax(0,3fr) minmax(320px,2fr);gap:20px;align-items:start}}
.panel{{border:1px solid #ddd;border-radius:8px;padding:12px;max-height:calc(100vh - 180px);overflow:auto}}
.panel h3{{margin-top:0}}
@media (max-width:900px){{.panels{{grid-template-columns:1fr}} .panel{{max-height:none}}}}
.chip{{padding:1px 6px;margin:2px;border-radius:4px;display:inline-block}}
.visit{{border-left:3px solid #ccc;padding:4px 10px;margin:6px 0}} .open{{border-color:#d63c1e}} .gap{{margin:2px 0;color:#666}}
table{{border-collapse:collapse;font-size:13px;width:100%}} td,th{{border-bottom:1px solid #ddd;padding:3px 6px;text-align:left;vertical-align:top}}
</style>
<h2>Subject {s.subject_id}: outcome {'positive' if s.boolean_value else 'negative'}, prediction time {s.prediction_time}</h2>
{risk_text}
<p>{len(tokens) - start} tokens{' (demographic prompt excluded, the rest renormalized)' if a.exclude_prompt else ''}.
Hover an event for its code and scores.</p>
{toggle}<p>
The last visit, outlined in red, is the one open at the prediction time. Values are the bins the model sees.</p>
<div class="panels">
<div class="panel"><h3>Narrative</h3>
{narrative(tokens, list(zip(imp, lift, attr if has_attr else [None] * len(tokens))), values, names, scale, has_prompt=tokens[0].startswith('year:'))}
</div>
<div class="panel"><h3>Top {a.top} concepts by {a.color_by}</h3><p>{table_note}</p>
{per_concept.to_html(index=False, float_format=lambda x: f'{x:.4f}', escape=True)}
</div></div>
<script>
function shadeBy(key) {{ document.querySelectorAll('.chip').forEach(c => c.style.cssText = c.dataset[key]); }}
document.querySelectorAll('input[name=shade]').forEach(r => r.addEventListener('change', () => shadeBy(r.value)));
shadeBy('{a.color_by}');
</script>"""
    with open(a.out, "w") as f:
        f.write(page)
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
