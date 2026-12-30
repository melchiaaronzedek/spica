"""Recompute the one-GPU tables, phase breakdown, append costs and model choices."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median
import replay


def calculate():
    series = json.loads((Path(__file__).parent/"figures/series.json").read_text())
    tables = {}
    one = []
    for r in replay.load("one_gpu_ms"):
        label, nq, k = r["collection"], r["queries"], r["k"]
        record = dict(collection=label, queries=nq, k=k)
        for order, mode in (("canonical", "canon"), ("compatibility", "faiss")):
            time = replay.mid(r[order], 3)
            speed = replay.mid(r[order+"_faiss"], 3)/time
            record.update({order+"_ms":time, order+"_vs_faiss":speed})
            if nq == 512:
                ref = series["breadth"][label][mode]
                for name in ("cuVS", "PyTorch"):
                    ratio = r[name.lower()]/time
                    replay.check(isclose(ratio, ref[name]), name+" speed-up")
                    record[order+"_vs_"+name] = ratio
                expected = ref["FAISS"]
            else:
                expected = dict(series["byk"][label][mode])[k]
            replay.check(isclose(speed, expected), "FAISS speed-up")
        one.append(record)
    replay.check(len(one)==36, "Missing one-GPU cells")
    tables["one_gpu"] = one
    cert = []
    for r in replay.load("certified_ms"):
        label, k = r["collection"], r["k"]
        t = replay.mid(r["spica"],3)
        record = dict(collection=label, k=k, spica_ms=t)
        for col, name in (("certex","CertEx"), ("zarc_best","Zarc, best setting"), ("zarc_same_job",None)):
            gain = replay.mid(r[col],3)/t
            record["vs_"+col] = gain
            if name:
                replay.check(isclose(gain,series["certified"][name][label][str(k)]), name)
        cert.append(record)
    replay.check(len(cert)==40,"Missing certified comparisons")
    tables["certified"] = cert
    profiles = []
    for row in replay.load("deep_phases"):
        t = {key:replay.mid([replay.mid(v) for v in repeats],3) for key,repeats in row["seconds"].items()}
        profiles.append({key:row[key] for key in ("order","layout","k")} | t)
    replay.check(len(profiles)==12,"Missing phase records")
    tables["deep_phases"] = profiles
    appends = []
    records = replay.load("appends")
    for plan,k in sorted({(r["plan"],r["k"]) for r in records}):
        rows = [r for r in records if (r["plan"],r["k"])==(plan,k)]
        replay.check(all(r["byte_equal"] for r in rows),"Append disagrees with rebuild")
        a,b,c = [replay.mid([r[key] for r in rows],3) for key in ("append_s","search_ms","rebuilt_ms")]
        appends.append(dict(plan=plan,k=k,append_s=a,search_ms=b,rebuilt_ms=c,ratio=median(r["search_ms"]/r["rebuilt_ms"] for r in rows), cold_s=median(r["cold_s"] for r in rows), warm_s=median(r["warm_s"] for r in rows)))
    replay.check(len(appends)==6, "Append coverage")
    tables["appends"] = appends
    studies = {}
    for r in replay.load("extensions"):
        key = (r["study"],r["collection"],r["method"])
        observed = replay.mid(r["times_ms"],3 if key[0]=="knng" else 7)
        replay.check(isclose(observed,r["median_ms"]), f"Median mismatch {key}")
        studies.setdefault(key,[]).append(observed)
    tables["extensions"] = [dict(study=k[0],collection=k[1],method=k[2],ms=replay.mid(v,3))
                             for k,v in studies.items()]
    replay.check(len(studies)==122, "Wrong number of extension comparisons")
    energy = replay.load("energy")
    for entry in energy:
        value = entry["J_total"]/(entry["calls"]*entry["queries"])
        replay.check(isclose(value,entry["J_per_query"]), "Energy accounting")
    tables["energy"] = energy
    print("One-GPU comparisons",len(one),"certified comparisons",len(cert),"phase profiles",len(profiles))
    print("Append plans",len(appends)//2,"all recorded answers equal")
    return tables


def model():
    import cost_model as model
    theta = replay.load("calibration")
    coeff = [theta[k] for k in model.TH]
    rows, keys = [], set()
    for r in replay.load("precision"):
        key = (r["dataset"], r["queries"], r["k"], r["vectors"], r["dimensions"])
        replay.check(key not in keys, "Duplicate precision configuration")
        keys.add(key)
        times = {}
        for prec,v in r["features"].items():
            refused = v["kept_pairs"] > model.MAX_PAIRS
            replay.check(refused == v["refused"] == (prec not in r["prediction_ms"]), "Candidate limit")
            result = dict(dataset=key[0],queries=key[1],k=key[2],vectors=key[3],dimensions=key[4],screen=prec,refused=refused)
            if not refused:
                t = model.predict_ms(coeff, key[1],r["vectors"],r["dimensions"],prec,v["kept_pairs"],v["occupied_tiles"])
                replay.check(isclose(t,r["prediction_ms"][prec]),"Cost model mismatch")
                times[prec] = t
                result.update(prediction_ms=t,observed_ms=median(r["observed_ms"][prec]))
            rows.append(result)
        replay.check(min(times,key=times.get)==r["choice"],"Prediction changed")
    replay.check(len(keys)==51 and len(rows)==255 and sum(x["refused"] for x in rows)==59,"Precision grid")
    print("Recomputed 51 screen choices and 59 refusals from the archived sample estimates")
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("reproduced"))
    parser.add_argument("--model",action="store_true",help="Also recompute the cost model with NumPy")
    args = parser.parse_args()
    tables = calculate()
    if args.model:
        tables["model"] = model()
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        with (args.out/(name+".csv")).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
