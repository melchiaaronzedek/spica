"""Verify the release offline. The default path uses only the Python standard library."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("reproduced"))
    ap.add_argument("--numpy", action="store_true", help="Also run the cost model and NumPy tests")
    ap.add_argument("--figures", action="store_true", help="Render the ten data figures with Matplotlib")
    ap.add_argument("--diagrams", action="store_true", help="Add four TikZ diagrams with Tectonic")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Keep Python assertions enabled")
    out = args.out.resolve()
    if out == ROOT or (ROOT in out.parents and out.relative_to(ROOT).parts[0] in
                       ("artifact","experiments","src","examples","tests","docs","selector_check")):
        ap.error("Use a separate output directory")
    entries = (ROOT/"MANIFEST.sha256").read_text().splitlines()
    for line in entries:
        digest, name = line.split("  ",1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise SystemExit("Changed file "+name)
    print("Verified",len(entries),"files",flush=True)
    out.mkdir(exist_ok=True,parents=True)

    def run(script,*args):
        subprocess.run([sys.executable,"-B",script,*args],cwd=ROOT,check=True)

    for script in ("reference","test_replay","check_k1","check_certificate"):
        run("artifact/"+script+".py")
    run("artifact/replay.py","--out",out)
    run("artifact/studies.py","--out",out,*(["--model"] if args.numpy else []))
    for script,filename in (("speed","speed.svg"),("plot","scaling.svg")):
        run("artifact/"+script+".py",out/filename)
        if (out/filename).read_bytes()!=(ROOT/"docs"/filename).read_bytes():
            raise SystemExit("Figure changed "+filename)
    if args.numpy:
        run("experiments/test_inputs.py")
    if args.figures or args.diagrams:
        run("artifact/figures/render.py","--out",out/"figures",*(["--diagrams"] if args.diagrams else []))
    print("Checks passed. Results in",out)


if __name__ == "__main__":
    main()
