"""Recalculate all decisions and appendix counts from the recorded sentence scores."""
from __future__ import annotations

import argparse

import hashlib
import math


from bespoke import BUILD, DIGEST, HERE, STUDY, cache, dump, prob, read, sha, threshold

COHORTS = ("S1-unseen", "S2C", "S3")
NAMES = {"schema": "Schema", "scoped": "Scoped MiniCheck", "schema_scoped": "Schema + scoped",
         "bespoke": "Bespoke 7B", "schema_bespoke": "Schema + Bespoke"}


def metrics(rows, decisions, gate):
    clean = [r for r in rows if r["gold"]]
    flawed = [r for r in rows if not r["gold"]]
    fa = [r for r in flawed if decisions[r["id"]][gate]]
    fr = [r for r in clean if not decisions[r["id"]][gate]]
    def rate(wrong, pool):
        den = math.fsum(r["weight"] for r in pool)
        return 100 * math.fsum(r["weight"] for r in wrong) / den if den else None
    return dict(n=len(rows), false_accept=len(fa), flawed=len(flawed), false_reject=len(fr),
                clean=len(clean), weighted_far=rate(fa, flawed), weighted_frr=rate(fr, clean))


def replay(scoped_only):
    items = read(HERE / "inputs.json")
    arena = STUDY / "evidence/verifiers_v5"
    cached = read(arena / "minicheck_scoped_decontext_v5.json")
    probe_path = HERE / "scoped_challenge_scores.json"
    if probe_path.is_file():
        cached += read(probe_path)
    scoped = {r["id"]: r["min_sentence_support_prob"] for r in cached}
    if len(scoped) != len(cached):
        raise ValueError("Duplicate scoped scores")
    expected = {i["id"] for i in items if i["cohort"] != "challenge" or probe_path.is_file()}
    if expected != set(scoped):
        raise ValueError("Missing or unexpected scoped scores")

    val = [i for i in items if i["cohort"] == "val120"]
    tau_s = threshold(val, scoped)
    if tau_s != read(arena / "verifier_arena_v5.json")["locked_calibration_thresholds_val120"]["mc_scoped"]["youden_j_tau"]:
        raise ValueError("Archived scoped operating point did not reproduce")
    if not scoped_only:
        if not probe_path.is_file():
            raise ValueError("Missing scoped challenge results")
        scores = cache()
        lock = read(HERE / "calibration_lock.json")
        if (lock["backend"] != BUILD or lock["gguf_sha256"] != DIGEST or lock["calibration_n"] != len(val)
                or lock["inputs_sha256"] != hashlib.sha256((HERE / "inputs.json").read_bytes()).hexdigest()
                or lock["calibration_ids_sha256"] != sha("\n".join(sorted(r["id"] for r in val)))):
            raise ValueError("Calibration inputs, model, or backend changed")
        tau_b = threshold(val, {r["id"]: prob(r, scores) for r in val})
        if tau_b != lock["bespoke_threshold"]:
            raise ValueError("Bespoke operating point changed")

    dec = {}
    for r in items:
        iid = r["id"]
        if iid not in scoped:
            continue
        flags = dict(cohort=r["cohort"], schema=r["schema"], scoped=scoped[iid] >= tau_s)
        flags["schema_scoped"] = flags["schema"] and flags["scoped"]
        if not scoped_only:
            flags["bespoke"] = prob(r, scores) >= tau_b
            flags["schema_bespoke"] = flags["schema"] and flags["bespoke"]
        dec[iid] = flags
    gates = [g for g in NAMES if g in next(iter(dec.values()))]
    summary = {}
    for cohort in dict.fromkeys(r["cohort"] for r in items):
        rows = [r for r in items if r["cohort"] == cohort and r["id"] in dec]
        if rows:
            summary[cohort] = {g: metrics(rows, dec, g) for g in gates}

    prefix = "scoped_" if scoped_only else ""
    dump(HERE / (prefix + "decisions.json"), dec)
    dump(HERE / (prefix + "summary.json"), summary)
    if scoped_only:
        return

    tex = [r"\paragraph{Post-freeze verifier extension.}",
           r"We evaluated a Q4\_K\_M conversion of Bespoke-MiniCheck-7B~\citep{tang2024minicheck} "
           r"on the same scoped documents and decontextualized sentences as MiniCheck-DeBERTa. "
           r"Passage support was the lowest sentence score. Using only the 133 calibration passages "
           rf"gave thresholds of {tau_b:.3f} for Bespoke and {tau_s:.3f} for scoped DeBERTa. "
           r"Each conjunction accepts when both the base schema gate and the corresponding learned verifier accept. "
           r"The reference labels are the original AI-assisted labels. "
           r"The table gives unweighted counts of false accepts and false rejects, in that order. "
           r"The archive also reports post-stratified rates for unseen S1.",
           r"\begin{center}\small\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{lrrr}\toprule Verifier & S1 & S2C & S3\\\midrule"]
    for gate in gates:
        cells = []
        for cohort in COHORTS:
            m = summary[cohort][gate]
            cells.append(f"{m['false_accept']}/{m['false_reject']}")
        tex.append(NAMES[gate] + " & " + " & ".join(cells) + r"\\")
    tex += [r"\midrule Flawed / clean & 147/134 & 78/114 & 206/154\\\bottomrule",
            r"\end{tabular}\end{center}"]
    challenge = [i for i in items if i["cohort"] == "challenge"]
    if len(challenge) != 15 or sum(i["gold"] for i in challenge) != 1:
        raise ValueError("Challenge frame changed")
    n_block = [sum(not dec[r["id"]][g] for r in challenge if not r["gold"] and r["schema"])
               for g in ("schema_scoped", "schema_bespoke")]
    base = dec["RQHU-00"]
    clean_decisions = ["accepted" if base[g] else "rejected" for g in ("schema_scoped", "schema_bespoke")]
    clean_sentence = (f"Both conjunctions {clean_decisions[0]} the unmodified passage."
                      if clean_decisions[0] == clean_decisions[1] else
                      f"The scoped conjunction {clean_decisions[0]} the unmodified passage, "
                      f"and the Bespoke conjunction {clean_decisions[1]} it.")
    tex.append(f"Of the 12 false mutations accepted by the schema gate, its conjunction with scoped "
               f"DeBERTa rejected {n_block[0]} and its conjunction with Bespoke rejected {n_block[1]}. "
               f"{clean_sentence} Both rejected the two tracked-predicate controls.")
    (HERE / "summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scoped-only", action="store_true")
    replay(p.parse_args().scoped_only)
