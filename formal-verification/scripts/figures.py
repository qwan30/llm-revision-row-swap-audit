"""Read submitted vector graphics and compare their geometry to archived statistics."""
from pathlib import Path
import json
import re
import fitz

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

source = Path("../pilot/study/TMLR-submit-v7/source/generated_v6")
stats = json.loads(Path("evidence/secondary.json").read_bytes())
models = ["qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini", "phi4-mini-q8"]
series = ["wave1", "study3c", "scigen"]
results = {}
with fitz.open(source / "checkpoint-figure.pdf") as doc:
    page = doc[0]
    words = [w[4] for w in page.get_text("words")]
    assert words[:6] == ["−40", "−20", "0", "20", "40", "60"]
    assert words[10:20:2] == ["Qwen2.5-7B", "Llama-3.1-8B", "Mistral-7B", "Phi-4-Mini", "Phi-4-Mini"]
    assert words[11:20:2] == ["(Q4_K_M)"]*4 + ["(Q8_0)"]
    assert words[20:] == "Wave 1 error 3C target-slot stale SciGen donor".split()
    paths = page.get_drawings()
    ticks = sorted(d["rect"].x0 for d in paths if d["rect"].width == 0 and d["rect"].height == 3.5)
    assert len(ticks) == 6
    scale = (ticks[-1] - ticks[0])/100
    assert all(abs((x-ticks[2])/scale - 20*(i-2)) < .001 for i,x in enumerate(ticks))
    markers = [d for d in paths if d["type"]=="fs" and d["rect"].width > 3.9 and d["rect"].height > 3.9]
    legend = sorted([d for d in markers if d["rect"].y0 < 20],key=lambda d:d["rect"].x0)
    points = sorted([d for d in markers if d["rect"].y0 > 20],key=lambda d:d["rect"].y0)
    intervals = sorted([d for d in paths if d["type"]=="s" and d["rect"].height==0 and d["rect"].y0>20 and d["rect"].width>10 and d["color"] in [m["fill"] for m in legend]],key=lambda d:d["rect"].y0)
    assert len(legend)==3 and len(intervals)==len(points)==15
    tex = (source/"checkpoint-table.tex").read_text().splitlines()[4:9]
    for i,model in enumerate(models):
        results[model]={}
        printed = [float(x) for x in re.findall(r"[+-]\d+\.\d+",tex[i].split("&",1)[1])]
        assert len(printed)==3
        for j,study in enumerate(series):
            marker, line = points[3*i+j], intervals[3*i+j]
            assert marker["fill"] == legend[j]["fill"] == line["color"]
            r, bar = marker["rect"], line["rect"]
            assert abs((r.y0+r.y1)/2-bar.y0)<.001
            observed = [(x-ticks[2])/scale for x in ((r.x0+r.x1)/2,bar.x0,bar.x1)]
            data = stats[model][study]
            expected = [data["difference_pp"],*data["paired_bootstrap_95_pp"]]
            assert round(expected[0],2)==printed[j]
            assert max(abs(x-y) for x,y in zip(observed,expected,strict=True))<.001,(model,study,observed,expected)
            results[model][study] = dict(pdf=observed,archive=expected)

with fitz.open(source/"scigen-figure.pdf") as doc:
    page = doc[0]
    words = [w[4] for w in page.get_text("words")]
    assert words[:3]==["0","50","100"] and words[6:13]=="Direct edit Mask then revise Table only".split()
    assert words[16:19]==["0","0.5","1"]
    paths = page.get_drawings()
    ticks = sorted(d["rect"].x0 for d in paths if d["rect"].width==0 and d["rect"].height==3.5)
    bars = sorted([d["rect"] for d in paths if d["type"]=="f" and 20<d["rect"].height<30],key=lambda r:(r.x0,r.y0))
    assert len(bars)==len(ticks)==6
    rows = (source/"scigen-table.tex").read_text().splitlines()[4:7]
    out = []
    for k,bar in enumerate(bars):
        j,i = divmod(k,3)
        start,mid,end = ticks[3*j:3*j+3]
        assert abs(mid-(start+end)/2)<.001 and abs(start-bar.x0)<.001
        displayed = re.findall(r"\d+\.\d+",rows[i])[0 if j==0 else -1]
        assert displayed == words[13+i if j==0 else -3+i]
        value = bar.width/(end-start)*(100 if j==0 else 1)
        assert round(value,1 if j==0 else 3)==float(displayed)
        out.append(dict(pdf=value,printed=displayed))
    results["scigen_bars"]=out

Path("evidence/figures.json").write_text(json.dumps(results,indent=2))
print("15 point estimates, 30 interval endpoints and six SciGen bars agreed.")


