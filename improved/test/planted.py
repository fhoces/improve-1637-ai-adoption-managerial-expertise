"""Plant each error of the frozen note in a copy of the code and see that the checks fail.
python3 test/planted.py <made-up inputs folder>
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
PLANTS = {
    "P1 manager filter on the first digit (SOC 13 joins)": ("pipeline.py", 'str.startswith(SETTINGS["manager_soc_prefix"])',
                                                           'str.startswith(SETTINGS["manager_soc_prefix"][0])'),
    "P2 NAICS 51 and 54 kept": ("pipeline.py", 'd = d[~d["naics2"].isin(s["excluded_naics2"])]', "d = d"),
    "P3 equal weights across zones": ("pipeline.py", 'fe["x"] = fe["v"] * fe["B"]',
                                      'fe["x"] = fe["B"] / fe.groupby("gvkey")["czone"].transform("nunique")'),
    "P4 Compustat merged one year off": ("pipeline.py", "d = fy.merge(ctrl,", 'd = fy.merge(ctrl.assign(fyear=ctrl["fyear"] + 1),'),
    "P5 20-posting cut-off ignored": ("pipeline.py", 'rel = (g.sum() / n)[n >= s["min_skill_postings"]]', "rel = (g.sum() / n)"),
    "P6 AI share over managerial postings": ("pipeline.py", 'fy["ai_share"] = fy["ai"] / fy["total"]',
                                             'fy["ai_share"] = fy["ai"] / fy["managers"]'),
}
inputs = Path(sys.argv[1]).resolve()
work = Path(tempfile.mkdtemp(prefix="planted-", dir=HERE.parent))
lines, bad = [], 0
for name, (fname, old, new) in PLANTS.items():
    c = work / name[:2]
    shutil.copytree(CODE, c, ignore=shutil.ignore_patterns("__pycache__"))
    src = (c / fname).read_text()
    assert src.count(old) == 1, f"plant site not found once: {name}"
    (c / fname).write_text(src.replace(old, new))
    r = subprocess.run([sys.executable, str(HERE / "test_all.py"), str(inputs), str(c)], capture_output=True, text=True)
    failed = [l.split(":")[0] for l in r.stdout.splitlines() if "FAILED" in l]
    caught = r.returncode == 1 and failed
    bad += not caught
    lines.append(f"{name}: {'caught by ' + ', '.join(failed) if caught else 'NOT CAUGHT'}")
shutil.rmtree(work)
print("\n".join(lines))
sys.exit(1 if bad else 0)
