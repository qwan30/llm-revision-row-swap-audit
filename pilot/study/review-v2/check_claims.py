"""Recheck selected numerical claims in a trusted, extracted study and its PDF."""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import fitz
from scipy.stats import t


def read(path):
    return json.loads(Path(path).read_bytes())


def check(label, observed, expected):
    if observed != expected:
        raise ValueError(f"{label}: got {observed}, expected {expected}")
    print(f"OK {label}: {observed}")


def verify_receipt():
    receipt = Path("evidence/analysis_receipt_v6.json")
    check("receipt", hashlib.sha256(receipt.read_bytes()).hexdigest(),
          "96ea6c3f2aae68292e6360da5bcef085fb0eb1feb848af6b8e287f482904003b")
    files = read(receipt)["artifact_sha256s"]
    for name, digest in files.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed evidence: {name}")
    check("bound files", len(files), 162)


def paired(label, differences, expected):
    check(label + " blocks", len(differences), 30)
    value = mean(differences)
    radius = t.ppf(0.975, 29) * stdev(differences) / 30**0.5
    check(label + " pp", [round(float(x), 2) for x in (value, value-radius, value+radius)], expected)


def wave():
    rows = read("evidence/v5_prospective/study3_analysis_v5.json")["per_passage_scores"]
    donor_labels = Counter(c["label"] for row in rows if row["arm"] == "stale"
                           for c in row["target_claims"] if c["exact_stale_seed_retention"])
    check("Wave 1 donor labels", dict(donor_labels), {"misattributed": 121, "ambiguous": 13})
    blocks = defaultdict(dict)
    for r in rows:
        key = r["arm"], r["model_family"]
        group = blocks[r["group"]]
        if key in group or len(r["target_claims"]) != 2:
            raise ValueError(r["key"])
        group[key] = sum(c["label"] != "correct" for c in r["target_claims"])
    totals = Counter()
    differences = []
    for group in blocks.values():
        if set(group) != {(a, m) for a in ("stale", "placeholder") for m in MODELS}:
            raise ValueError("Unpaired checkpoint")
        counts = Counter()
        for (arm, _), count in group.items():
            counts[arm] += count
        totals.update(counts)
        differences.append(12.5 * (counts["stale"] - counts["placeholder"]))
    check("Wave 1", dict(totals), {"stale": 162, "placeholder": 57})
    paired("Wave 1", differences, [43.75, 34.20, 53.30])


def row_substitution():
    cases = [c for c in read("tmlr_upgrade/study3c/cases.json") if c["split"] == "sealed_heldout"]
    check("Study 3C paired tables", len(cases), 30)
    check("ties in manipulated pairs", sum(len(set(row["scores"])) != 2 for c in cases
          for row in (c["rows"][c["replacement_slot"]], c["replacement"])), 0)
    results = read("tmlr_upgrade/study3c/result.json")["endpoints"]
    for key, counts, interval in [
        ("primary_target_slot_stale", [70, 33], [15.42, 6.78, 24.06]),
        ("secondary_target_correct", [152, 188], [-15.00, -23.62, -6.38]),
        ("secondary_exact_stale_anywhere", [94, 36], [24.17, 15.68, 32.65]),
        ("secondary_other_panel_mention", [12, 6], [5.00, 0.48, 9.52]),
    ]:
        entry = results[key]
        check(key, [entry["counts"][a] for a in ("present", "absent")], counts)
        paired(key, list(entry["block_differences_pp"].values()), interval)
    cfg = read("tmlr_upgrade/frontier_v2/frontier_aggregate_v6.json")["configurations"]
    check("Q4 Holm p", sorted(cfg[m]["contrasts"]["study3c"]["holm_p"] for m in MODELS),
          [0.125, 0.375, 0.375, 0.375])
    phi = read("tmlr_upgrade/mechanistic_v6/mechanistic_results_v6.json")[
        "m4_phi4_quantization_corroboration_specificity"]["study3c"]
    for arm, counts in (("present_arm", [26, 18]), ("absent_arm", [14, 1])):
        check(arm, [phi[arm][k+"_count"] for k in ("q4_k_m", "q8_0")], counts)
    delta = phi["pure_table_corroboration_contrast"]
    check("Phi interaction", [round(x, 2) for x in [delta["q8_minus_q4_diff_in_diff_pp"],
          *delta["q8_minus_q4_diff_in_diff_t95_pp"]]], [8.33, -6.44, 23.11])


def supporting_checks():
    background = read("tmlr_upgrade/mechanistic_v6/mechanistic_results_v6.json")[
        "m1_scigen_collateral_and_order"]
    arms = background["arms"]
    contrast = background["bg_contrasts_q4"]["mask_vs_regen"]
    check("eligible articles", contrast["n_blocks_with_bg"], 23)
    check("background pp by article", round(contrast["difference_pp"], 2), 73.42)
    check("background pp pooled", round(arms["mask_then_revise"]["bg_kept_pct"] -
          arms["regenerate_from_table"]["bg_kept_pct"], 2), 76.56)
    for arm, count in (("direct_stale", 230), ("mask_then_revise", 248), ("regenerate_from_table", 52)):
        check(arm + " background", [arms[arm]["bg_kept_count"], arms[arm]["bg_total_count"]], [count, 256])
    sg = read("tmlr_upgrade/external_prose/result.json")["arm_summary"]
    for arm, values in (("direct_stale", [188, 53]), ("mask_then_revise", [220, 6]),
                        ("regenerate_from_table", [221, 2])):
        check(arm, [sg[arm][k+"_count"] for k in ("target_recovered", "stale_retained")], values)
    host = read("tmlr_upgrade/frontier_v2/openrouter_heldout/results.json")
    check("hosted returns", [host["returned_responses"], host["planned_responses"]], [259, 1260])
    model = host["models"]["deepseek/deepseek-v4.1-flash-1017"]
    pro = host["models"]["deepseek/deepseek-v4-pro-0813"]
    check("Flash and Pro responses", [model["returned"], pro["returned"]], [180, 79])
    check("Flash capped and blank", [model["quality"]["finish_reasons"]["length"],
          len(model["quality"]["empty_output_ids"])], [27, 23])
    for k, counts, bounds in [("wave1", [5, 5], [-18.3, 15.0]),
                              ("study3c", [8, 4], [-13.3, 26.7]),
                              ("scigen", [1, 4], [-13.3, 3.3])]:
        c = model["contrasts"][k]
        check(k + " interrupted or blank", c["blank_or_interrupted_counts"], counts)
        check(k + " bounds", [round(x, 1) for x in
              c["bounds_pp_if_blank_or_interrupted_outcomes_unknown"]], bounds)


def ordered(section, text, values):
    start = 0
    for value in values:
        match = re.search(r"(?<![\d./+-])" + re.escape(value) + r"(?!\d|[./]\d)", text[start:])
        if not match:
            raise ValueError(f"{section}: missing or misplaced {value}")
        start += match.end()
    print(f"OK {section}: {values}")


def check_text(full):
    text = re.sub(r"\s+", "", full).replace("−", "-")

    def section(start, end):
        _, marker, tail = text.partition(start)
        content, stop, _ = tail.partition(end)
        if not marker or not stop:
            raise ValueError(f"Cannot locate {start} through {end}")
        return content

    abstract = section("Abstract", "1Introduction")
    results = section("4Results", "5Discussion")
    discussion = section("5Discussion", "Limitations")
    appendix = section("Study3Csecondaryoutcomes", "ConfigurationReturned")
    wave1 = ["57/240", "162/240", "+43.75", "[+34.20,+53.30]"]
    ordered("abstract", abstract, wave1 + ["70/240", "33/240", "53/240", "6/240", "220/240", "221/240"])
    ordered("main findings", results, wave1 + ["134/240", "121swaps", "13ambiguous",
            "70slots", "33with", "15.42", "[6.78,24.06]",
            "53/240", "6/240", "188/240", "220/240", "221/240", "248/256", "230/256", "52/256"])
    ordered("discussion", discussion, ["220/240", "221/240", "-0.42", "[-5.39,+4.56]", "22/64"])
    ordered("appendix", appendix, ["94/240", "36/240", "152/240", "188/240", "12/120", "6/120",
            "26/60", "18/60", "14/60", "1/60", "[-6.44,+23.11]", "259/1,260", "[-18.3,+15.0]",
            "[-13.3,+26.7]", "[-13.3,+3.3]"])
    stale = [s for s in ("upwardbias", "downwardbias", "remained18/60",
             "legitimatecomparatornumbers", "validcomparatornumbers", "counttokensanywhere") if s in text]
    check("obsolete PDF strings", stale, [])
    check("parser attribution in abstract", "theparserdetected" in abstract, True)
    check("SciGen instruction change", "changesininstructionsanddraftcontent" in results, True)
    check("tie claim limited to manipulated row", "Neitherscorepairinthemanipulatedrow" in results, True)
    ordered("background weighting", results, ["76.56", "+73.42", "[+58.99,+87.86]"])


def rendered(path):
    with fitz.open(path) as doc:
        check_text(" ".join(page.get_text() for page in doc))


MODELS = ("llama3.1-8b", "mistral-7b", "phi4-mini", "qwen2.5-7b")

if __name__ == "__main__":
    verify_receipt()
    wave()
    row_substitution()
    supporting_checks()
    rendered(sys.argv[1] if len(sys.argv) > 1 else "paper_v6/main.pdf")
