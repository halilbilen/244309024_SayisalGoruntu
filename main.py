"""Fluo-N2DH-GOWT1 üzerinde klasik görüntü işleme ile hücre sayımı.

Görüntü işleme adımlarında NumPy ve Pillow kullanıyorum.
Çalıştırma: python main.py all --data-root Fluo-N2DH-GOWT1/Fluo-N2DH-GOWT1
"""
# Halil İbrahim Bilen 244309024

from __future__ import annotations



import argparse

import csv

import heapq

import json

import math

import random

import time

from collections import deque

from pathlib import Path



import numpy as np

from PIL import Image, ImageDraw, ImageFont, ImageFilter



SEED_TEXT = "090242026"  # Burada öğrenci numaramın son beş hanesini 2026 ile birleştiriyorum.

SEED = int(SEED_TEXT)

BASE = Path(__file__).resolve().parent

OUT = BASE / "outputs"

ART = OUT / "figures"

DATA_DEFAULT = BASE / "Fluo-N2DH-GOWT1" / "Fluo-N2DH-GOWT1"





def read_gray(path: Path) -> np.ndarray:

    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)





def read_labels(path: Path) -> np.ndarray:

    return np.asarray(Image.open(path), dtype=np.uint16)





def list_frames(folder: Path) -> list[int]:

    return sorted(int(p.stem[1:]) for p in folder.glob("t*.tif"))





def select_frames(data_root: Path) -> list[dict]:

    """Kare gruplarını zamansal boşluğu koruyarak tekrarlanabilir biçimde seçiyorum."""

    rng = random.Random(SEED)

    seq1 = list_frames(data_root / "01")

    seq2 = list_frames(data_root / "02")

    if len(seq1) < 15 or len(seq2) < 25:

        raise ValueError("The dataset does not contain enough frames.")

    # Önce doğrulama karelerini seçiyorum. Arada beş boş kare bırakmayan

    # kareleri çıkarıp kalanlardan geliştirme kümesini oluşturuyorum.

    val = sorted(rng.sample(seq1, 5))

    eligible = [n for n in seq1 if all(abs(n-v) >= 6 for v in val)]

    dev = sorted(rng.sample(eligible, 10))

    # Test için beşer karelik üç blok seçiyorum. Başlangıçlar en az on

    # kare farklı olunca blokların arasında en az beş boş kare kalıyor.

    starts = []

    candidates = list(range(min(seq2), max(seq2)-3))

    for _ in range(10000):

        trial = sorted(rng.sample(candidates, 3))

        if trial[1]-trial[0] >= 10 and trial[2]-trial[1] >= 10:

            starts = trial

            break

    if not starts:

        raise RuntimeError("Could not select separated test blocks.")

    test = sorted(n for s in starts for n in range(s, s+5))

    rows = []

    for group, seq, numbers in [("development", "01", dev), ("validation", "01", val), ("test", "02", test)]:

        for n in numbers:

            rows.append({"group": group, "sequence": seq, "frame": n,

                         "image_file": f"t{n:03d}.tif",

                         "track_file": f"man_track{n:03d}.tif",

                         "seed_text": SEED_TEXT, "seed_integer": SEED})

    return rows





def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):

    path.parent.mkdir(parents=True, exist_ok=True)

    if fields is None:

        fields = list(rows[0]) if rows else []

    with path.open("w", newline="", encoding="utf-8-sig") as f:

        w = csv.DictWriter(f, fieldnames=fields)

        w.writeheader(); w.writerows(rows)





def load_selections() -> list[dict]:

    with (OUT / "selected_frames.csv").open(encoding="utf-8-sig") as f:

        return list(csv.DictReader(f))





def count_reference(data_root: Path, seq: str, n: int) -> int:

    a = read_labels(data_root / f"{seq}_GT" / "TRA" / f"man_track{n:03d}.tif")

    return int(np.unique(a[a > 0]).size)





def otsu_threshold(a: np.ndarray) -> int:

    hist = np.bincount(a.ravel(), minlength=256).astype(np.float64)

    total = a.size

    sum_total = np.dot(np.arange(256), hist)

    weight0 = np.cumsum(hist)

    sum0 = np.cumsum(hist * np.arange(256))

    den = weight0 * (total-weight0)

    score = np.zeros(256, dtype=np.float64)

    valid = den > 0

    score[valid] = ((sum_total*weight0[valid]-sum0[valid]*total)**2)/den[valid]

    return int(np.argmax(score))





def intensity_transform(a: np.ndarray, method: str) -> np.ndarray:

    x = a.astype(np.float32)

    if method == "original": return a.copy()

    if method == "stretch":

        lo, hi = np.percentile(x, [1, 99.5])

        return np.uint8(np.clip((x-lo)*255/max(hi-lo, 1), 0, 255))

    hist = np.bincount(a.ravel(), minlength=256)

    cdf = hist.cumsum().astype(np.float64)

    if method == "equalize":

        cdf = (cdf-cdf[np.flatnonzero(hist)[0]])

        cdf = cdf * 255 / max(cdf[-1], 1)

        return np.uint8(cdf[a])

    if method == "clahe":

        # Kırpılmış histogramla bölgesel eşitleme yapıyorum. Her piksel için

        # en yakın bölge merkezinin dönüşümünü kullanıyorum.

        h, w = a.shape; tiles_y, tiles_x = 8, 8; clip_limit = 2.0

        maps = np.zeros((tiles_y, tiles_x, 256), np.uint8)

        for ty in range(tiles_y):

            y0, y1 = ty*h//tiles_y, (ty+1)*h//tiles_y

            for tx in range(tiles_x):

                x0, x1 = tx*w//tiles_x, (tx+1)*w//tiles_x

                tile = a[y0:y1, x0:x1]

                hh = np.bincount(tile.ravel(), minlength=256).astype(np.int64)

                limit = max(1, int(clip_limit*tile.size/256))

                excess = int(np.maximum(hh-limit, 0).sum())

                hh = np.minimum(hh, limit)

                hh += excess//256

                hh[:excess%256] += 1

                cc = hh.cumsum().astype(np.float64)

                nz = np.flatnonzero(hh)

                cc = (cc-cc[nz[0]])*255/max(cc[-1]-cc[nz[0]], 1)

                maps[ty, tx] = np.uint8(np.clip(cc, 0, 255))

        out = np.zeros_like(a)

        for ty in range(tiles_y):

            y0, y1 = ty*h//tiles_y, (ty+1)*h//tiles_y

            for tx in range(tiles_x):

                x0, x1 = tx*w//tiles_x, (tx+1)*w//tiles_x

                out[y0:y1, x0:x1] = maps[ty, tx][a[y0:y1, x0:x1]]

        return out

    if method == "match":

        # Referans dağılımı için yalnızca geliştirme karelerini kullanıyorum.

        ref = np.load(OUT / "histogram_reference.npy")

        src_hist = np.bincount(a.ravel(), minlength=256).astype(np.float64)

        src_cdf = np.cumsum(src_hist)/a.size

        ref_cdf = np.cumsum(ref)/ref.sum()

        lut = np.searchsorted(ref_cdf, src_cdf, side="left").clip(0, 255).astype(np.uint8)

        return lut[a]

    raise ValueError(method)





def gaussian_blur(a: np.ndarray, size: int) -> np.ndarray:

    sigma = 0.8 if size == 3 else 1.2

    ax = np.arange(size, dtype=np.float32)-size//2

    k = np.exp(-(ax*ax)/(2*sigma*sigma)); k /= k.sum()

    x = np.pad(a.astype(np.float32), ((0,0),(size//2,size//2)), mode="reflect")

    x = sum(k[i]*x[:, i:i+a.shape[1]] for i in range(size))

    x = np.pad(x, ((size//2,size//2),(0,0)), mode="reflect")

    x = sum(k[i]*x[i:i+a.shape[0], :] for i in range(size))

    return np.uint8(np.clip(x, 0, 255))





def median_filter(a: np.ndarray, size: int = 3) -> np.ndarray:

    p = np.pad(a, size//2, mode="reflect")

    windows = np.lib.stride_tricks.sliding_window_view(p, (size,size))

    return np.median(windows, axis=(-1,-2)).astype(np.uint8)





def sharpen(a: np.ndarray) -> np.ndarray:

    blur = gaussian_blur(a, 3).astype(np.int16)

    return np.uint8(np.clip(a.astype(np.int16)*2-blur, 0, 255))





def box_mean(a: np.ndarray, size: int) -> np.ndarray:

    p = np.pad(a.astype(np.float64), size//2, mode="reflect")

    integ = np.pad(p, ((1,0),(1,0))).cumsum(0).cumsum(1)

    n = size

    return (integ[n:,n:]-integ[:-n,n:]-integ[n:,:-n]+integ[:-n,:-n])/(n*n)





def threshold_image(a: np.ndarray, method: str, fixed: int = 60, block: int = 31, c: float = 3) -> np.ndarray:

    if method == "otsu": t=otsu_threshold(a); return a > t

    if method == "fixed": return a > fixed

    if method == "adaptive": return a.astype(np.float32) > (box_mean(a, block)-c)

    raise ValueError(method)





def morphology(mask: np.ndarray, op: str, size: int) -> np.ndarray:

    p = np.pad(mask, size//2, mode="constant", constant_values=(op == "erosion"))

    w = np.lib.stride_tricks.sliding_window_view(p, (size,size))

    if op == "erosion": return w.all(axis=(-1,-2))

    return w.any(axis=(-1,-2))





def apply_morphology(mask: np.ndarray, operations: list[tuple[str,int]]) -> np.ndarray:

    for op, size in operations:

        if op in ("opening", "opening3"):

            mask = morphology(morphology(mask, "erosion", size), "dilation", size)

        elif op in ("closing", "closing3"):

            mask = morphology(morphology(mask, "dilation", size), "erosion", size)

        else: mask = morphology(mask, op, size)

    return mask





def connected_components(mask: np.ndarray, min_area: int = 0, connectivity: int = 8) -> tuple[int, list[int], np.ndarray]:

    """Bağlı bileşenleri yatay piksel dizileri üzerinden etiketliyorum. Sayımı ve dizi etiketlerini döndürüyorum."""

    parent = [0]

    area = [0]

    runs = []

    prev = []

    for y, row in enumerate(mask):

        padded = np.pad(row.astype(np.int8), (1,1))

        d = np.diff(padded)

        starts = np.flatnonzero(d == 1); ends = np.flatnonzero(d == -1)

        curr = []

        i = 0

        for x0, x1 in zip(starts, ends):

            lab = len(parent); parent.append(lab); area.append(int(x1-x0)); curr.append((int(x0),int(x1),lab))

            while i < len(prev) and prev[i][1] < x0-(1 if connectivity==8 else 0): i += 1

            j = i

            while j < len(prev) and prev[j][0] <= x1+(1 if connectivity==8 else 0):

                union(parent, lab, prev[j][2]); j += 1

            runs.append((y,int(x0),int(x1),lab))

        prev = curr

    areas = {}

    for _,_,_,lab in runs:

        r=find(parent,lab); areas[r]=areas.get(r,0)+area[lab]

    valid={r for r,a in areas.items() if a>=min_area}

    # Watershed ya da hata incelemesinde kullanmak için her piksel dizisinin temsilci etiketini döndürüyorum.

    compact={r:i+1 for i,r in enumerate(valid)}

    labels=np.zeros(mask.shape,dtype=np.int32)

    for y,x0,x1,lab in runs:

        r=find(parent,lab)

        if r in compact: labels[y,x0:x1]=compact[r]

    return len(valid), [areas[r] for r in valid], labels





def find(parent, x):

    while parent[x] != x:

        parent[x] = parent[parent[x]]; x = parent[x]

    return x





def union(parent, a, b):

    ra,rb=find(parent,a),find(parent,b)

    if ra != rb: parent[rb]=ra





PIPELINES = {

    "P1": {"intensity":"original","filter":"none","segmentation":"otsu","morphology":[["opening",5]],"min_area":50,"fixed":60,"adaptive_block":31,"adaptive_c":3},

    "P2": {"intensity":"stretch","filter":"gaussian3","segmentation":"otsu","morphology":[["closing",3]],"min_area":50,"fixed":60,"adaptive_block":31,"adaptive_c":3},

    "P3": {"intensity":"clahe","filter":"gaussian3","segmentation":"otsu","morphology":[["opening",3],["closing",5]],"min_area":80,"fixed":60,"adaptive_block":31,"adaptive_c":3},

}





def run_config(image: np.ndarray, cfg: dict) -> tuple[int, dict, np.ndarray]:

    a=intensity_transform(image,cfg["intensity"])

    filt=cfg["filter"]

    if filt.startswith("gaussian"): a=gaussian_blur(a,int(filt[-1]))

    elif filt.startswith("median"): a=median_filter(a,int(filt[-1]))

    elif filt=="sharpen": a=sharpen(a)

    mask=threshold_image(a,cfg["segmentation"],cfg.get("fixed",60),cfg.get("adaptive_block",31),cfg.get("adaptive_c",3))

    mask=apply_morphology(mask,[(op,int(k)) for op,k in cfg.get("morphology",[])])

    count,areas,labels=connected_components(mask,int(cfg.get("min_area",50)))

    return count,{"threshold":otsu_threshold(a) if cfg["segmentation"]=="otsu" else "-","foreground_pixels":int(mask.sum()),"components_before_area":len(areas),"mean_area":float(np.mean(areas)) if areas else 0},mask





def baseline(image: np.ndarray, min_area: int=50) -> tuple[int,np.ndarray]:

    m=threshold_image(image,"otsu")

    count,_,_=connected_components(m,min_area)

    return count,m





def metrics(refs: list[int], preds: list[int]) -> dict:

    e=np.asarray(preds,dtype=float)-np.asarray(refs,dtype=float)

    return {"MAE":float(np.mean(np.abs(e))),"RMSE":float(np.sqrt(np.mean(e*e))),"Mean_Time_s":None}





def save_selection(data_root: Path):

    rows=select_frames(data_root)

    write_csv(OUT/"selected_frames.csv",rows)

    # Histogram eşleştirmesinin referansını geliştirme kümesinden çıkarıyorum.

    dev=[r for r in rows if r["group"]=="development"]

    hist=np.zeros(256,np.float64)

    for r in dev: hist+=np.bincount(read_gray(data_root/r["sequence"]/r["image_file"]).ravel(),minlength=256)

    np.save(OUT/"histogram_reference.npy",hist)

    refs=[]

    for r in rows:

        if r["group"]!="test":

            refs.append({**r,"reference_count":count_reference(data_root,r["sequence"],int(r["frame"]))})

    write_csv(OUT/"development_validation_references.csv",refs)

    return rows





def data_inspection(data_root: Path, rows: list[dict]):

    # Geliştirme ve doğrulamada test görüntülerini açmıyorum.

    # Test karelerini nihai ayarları JSON'a yazdıktan sonra okuyorum.

    summary=[]; hist_by_group={"development":np.zeros(256),"validation":np.zeros(256)}

    for r in rows:

        if r["group"]=="test": continue

        a=read_gray(data_root/r["sequence"]/r["image_file"])

        summary.append({"sequence":r["sequence"],"group":r["group"],"frame":r["frame"],"height":a.shape[0],"width":a.shape[1],"dtype":str(a.dtype),"min":int(a.min()),"max":int(a.max()),"mean":float(a.mean()),"std":float(a.std())})

        hist_by_group[r["group"]]+=np.bincount(a.ravel(),minlength=256)

    write_csv(OUT/"dataset_summary.csv",summary)

    # Grafikleri ek bir çizim kütüphanesi gerektirmeden Pillow ile çiziyorum.

    ART.mkdir(parents=True,exist_ok=True)

    plot_hist(hist_by_group,ART/"histograms.png")

    # Yoğunluk dönüşümlerini ve histogramları aynı örnek karede gösteriyorum.

    selected_dev=next(r for r in rows if r["group"]=="development")

    sample=read_gray(data_root/"01"/selected_dev["image_file"])

    names=["original","stretch","equalize","clahe"]

    montage_transforms(sample,names,ART/"intensity_comparison.png")





def plot_hist(histories: dict, path: Path):

    im=Image.new("RGB",(1200,560),"white"); d=ImageDraw.Draw(im)

    colors={"development":"#2563eb","validation":"#e11d48","test":"#16a34a"}

    d.text((30,15),"Pixel intensity histograms (development and validation)",fill="black")

    for name,h in histories.items():

        if h.sum()==0: continue

        vals=np.log1p(h/h.sum()*100000)

        mx=max(vals.max(),1)

        pts=[(50+i*4.3,500-vals[i]/mx*420) for i in range(256)]

        d.line(pts,fill=colors[name],width=2)

        d.text((920,35+25*list(histories).index(name)),name,fill=colors[name])

    d.line((50,500,1140,500),fill="#333"); d.line((50,80,50,500),fill="#333")

    im.save(path)





def fitfont(size=22,bold=False):

    paths=[Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),

           Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]

    for p in paths:

        if p.exists(): return ImageFont.truetype(str(p),size)

    return ImageFont.load_default()





def montage_transforms(a: np.ndarray,names:list[str],path:Path):

    canvas=Image.new("RGB",(1600,570),"white"); d=ImageDraw.Draw(canvas)

    for i,n in enumerate(names):

        x=10+i*398

        b=intensity_transform(a,n); thumb=Image.fromarray(b).resize((375,270))

        canvas.paste(thumb,(x,48)); d.text((x,14),n,font=fitfont(22,True),fill="black")

        h=np.bincount(b.ravel(),minlength=256); scale=max(h.max(),1)

        points=[(x+j*1.45, 540-h[j]/scale*205) for j in range(256)]

        d.line(points,fill="#2454a6",width=2)

        d.line((x,542,x+370,542),fill="#64748b")

        d.text((x,548),"Yoğunluk değeri 0-255",font=fitfont(12),fill="#475569")

    canvas.save(path)





def run_experiments(data_root: Path, rows: list[dict]):

    refs={ (r["sequence"],int(r["frame"])):int(r["reference_count"]) for r in csv.DictReader((OUT/"development_validation_references.csv").open(encoding="utf-8-sig"))}

    dev=[r for r in rows if r["group"]=="development"]

    configs=[

      ("E01","original","none","otsu",[],50),

      ("E02","stretch","none","otsu",[],50),

      ("E03","equalize","none","otsu",[],50),

      ("E04","clahe","none","otsu",[],50),

      ("E05","original","gaussian3","otsu",[],50),

      ("E06","original","gaussian5","otsu",[],50),

      ("E07","original","median3","otsu",[],50),

      ("E08","original","sharpen","otsu",[],50),

      ("E09","original","none","fixed",[],50),

      ("E10","original","none","adaptive",[],50),

      ("E11","original","none","otsu",[["opening",3]],50),

      ("E12","original","none","otsu",[["closing",3]],50),

      ("E13","original","none","otsu",[["opening",5]],50),

      ("E14","original","none","otsu",[["erosion",3],["dilation",5]],50),

      ("E15","match","gaussian3","otsu",[["opening",3]],50),

      ("E16","original","none","otsu",[["erosion",3]],50),

      ("E17","original","none","otsu",[["dilation",5]],50),

      ("E18","original","none","otsu",[],25),

      ("E19","original","none","otsu",[],100),

    ]

    results=[]

    for exp,intensity,filt,seg,morph,minarea in configs:

        preds=[]; ts=[]

        cfg={"intensity":intensity,"filter":filt,"segmentation":seg,"morphology":morph,"min_area":minarea,"fixed":60,"adaptive_block":31,"adaptive_c":3}

        for r in dev:

            image=read_gray(data_root/r["sequence"]/r["image_file"])

            t=time.perf_counter(); pred,_,_=run_config(image,cfg); ts.append(time.perf_counter()-t); preds.append(pred)

        re=[refs[(r["sequence"],int(r["frame"]))] for r in dev]

        met=metrics(re,preds)

        results.append({"experiment_id":exp,"intensity":intensity,"filter":filt,"segmentation":seg,"morphology":json.dumps(morph),"min_area":minarea,"fixed_threshold":60,"adaptive_block":31,"adaptive_C":3,"MAE":met["MAE"],"RMSE":met["RMSE"],"mean_time_s":float(np.mean(ts))})

    write_csv(OUT/"experiments.csv",results)

    return results





def evaluate_pipelines(data_root:Path,rows:list[dict]):

    refs={ (r["sequence"],int(r["frame"])):int(r["reference_count"]) for r in csv.DictReader((OUT/"development_validation_references.csv").open(encoding="utf-8-sig"))}

    candidates=[]

    for name,cfg in PIPELINES.items():

        for group in ["development","validation"]:

            subset=[r for r in rows if r["group"]==group]; preds=[]; times=[]

            for r in subset:

                a=read_gray(data_root/r["sequence"]/r["image_file"])

                t=time.perf_counter(); p,_,_=run_config(a,cfg); times.append(time.perf_counter()-t); preds.append(p)

            y=[refs[(r["sequence"],int(r["frame"]))] for r in subset]

            met=metrics(y,preds)

            candidates.append({"pipeline":name,"group":group,"MAE":met["MAE"],"RMSE":met["RMSE"],"mean_time_s":float(np.mean(times)),"frames":len(subset)})

    write_csv(OUT/"pipeline_results.csv",candidates)

    vals=[r for r in candidates if r["group"]=="validation"]

    chosen=min(vals,key=lambda r:(r["MAE"],r["RMSE"],r["mean_time_s"]))["pipeline"]

    cfg=dict(PIPELINES[chosen]); cfg["pipeline_id"]=chosen

    cfg["selection_rule"]="Lowest validation MAE; ties by RMSE, runtime, then fixed candidate order"

    cfg["seed_text"]=SEED_TEXT

    (OUT/"final_pipeline.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")

    return candidates,chosen,cfg





def save_locked_test_predictions(data_root:Path,rows:list[dict],cfg:dict):

    test=[r for r in rows if r["group"]=="test"]

    out=[]

    for r in test:

        a=read_gray(data_root/r["sequence"]/r["image_file"])

        start=time.perf_counter(); pred,_,_=run_config(a,cfg); sec=time.perf_counter()-start

        tb=time.perf_counter(); base,_=baseline(a); base_sec=time.perf_counter()-tb

        out.append({"sequence":r["sequence"],"frame":r["frame"],"image_file":r["image_file"],"baseline_prediction":base,"baseline_runtime_s":base_sec,"final_prediction":pred,"final_pipeline":cfg["pipeline_id"],"runtime_s":sec})

    write_csv(OUT/"test_predictions_locked.csv",out)

    return out





def score_test(data_root:Path):

    # Test referanslarını kilitli tahmin dosyası oluştuktan sonra okuyorum.

    rows=load_selections(); preds=list(csv.DictReader((OUT/"test_predictions_locked.csv").open(encoding="utf-8-sig")))

    table=[]

    for p in preds:

        n=int(p["frame"]); seq=p["sequence"]

        ref=count_reference(data_root,seq,n)

        table.append({**p,"reference_count":ref,"baseline_error":int(p["baseline_prediction"])-ref,"final_error":int(p["final_prediction"])-ref})

    write_csv(OUT/"test_results.csv",table)

    truth=[int(r["reference_count"]) for r in table]

    summary=[]

    for label,key in [("Baseline","baseline_prediction"),("Final","final_prediction")]:

        pp=[int(r[key]) for r in table]; met=metrics(truth,pp)

        tkey="baseline_runtime_s" if label=="Baseline" else "runtime_s"

        summary.append({"method":label,"MAE":met["MAE"],"RMSE":met["RMSE"],"mean_time_s":float(np.mean([float(r[tkey]) for r in table])),"frames":len(table)})

    write_csv(OUT/"test_metrics.csv",summary)

    return table,summary





def plot_counts(rows:list[dict],path:Path,title:str,series:list[tuple[str,str,str]]):

    w,h=1200,560; im=Image.new("RGB",(w,h),"white"); d=ImageDraw.Draw(im)

    d.text((25,18),title,fill="black",font=fitfont(24,True))

    vals=[]

    for _,k,_,_ in series: vals.extend([int(r[k]) for r in rows])

    lo,hi=min(vals,default=0),max(vals,default=1); hi=max(hi,lo+1)

    x0,x1,y0,y1=70,1150,80,490

    d.line((x0,y1,x1,y1),fill="#222"); d.line((x0,y0,x0,y1),fill="#222")

    for i,(lab,key,color,groupkey) in enumerate(series):

        groups={}

        for r in rows: groups.setdefault(r.get(groupkey,"all"),[]).append(r)

        for group,items in groups.items():

            items=sorted(items,key=lambda r:int(r["frame"]))

            pts=[]

            for j,r in enumerate(items):

                x=x0+(int(r["frame"])/91)*(x1-x0)

                y=y1-(int(r[key])-lo)/(hi-lo)*(y1-y0)

                pts.append((x,y))

            d.line(pts,fill=color,width=3)

            for x,y in pts: d.ellipse((x-4,y-4,x+4,y+4),fill=color)

    for i,(lab,key,color,_) in enumerate(series): d.text((850,35+i*25),lab,fill=color,font=fitfont(16,True))

    im.save(path)





def render_examples(data_root:Path,rows:list[dict],cfg:dict,table:list[dict]|None=None):

    ART.mkdir(parents=True,exist_ok=True)

    # Bir geliştirme karesinin işlem adımlarını referans etiketleriyle birlikte gösteriyorum.

    r=next(r for r in rows if r["group"]=="development")

    a=read_gray(data_root/r["sequence"]/r["image_file"]); tr=intensity_transform(a,cfg["intensity"])

    if cfg["filter"].startswith("gaussian"): fl=gaussian_blur(tr,int(cfg["filter"][-1]))

    elif cfg["filter"].startswith("median"): fl=median_filter(tr,int(cfg["filter"][-1]))

    elif cfg["filter"]=="sharpen": fl=sharpen(tr)

    else: fl=tr

    m=threshold_image(fl,cfg["segmentation"],cfg.get("fixed",60),cfg.get("adaptive_block",31),cfg.get("adaptive_c",3))

    mm=apply_morphology(m,[(op,int(k)) for op,k in cfg.get("morphology",[])])

    stages=[a,tr,fl,np.uint8(m)*255,np.uint8(mm)*255]

    labels=["Original","Intensity: "+cfg["intensity"],"Filter: "+cfg["filter"],"Segmentation: "+cfg["segmentation"],"Morphology"]

    stage_montage(stages,labels,ART/"pipeline_stages.png")

    comparison_figure(a,ART/"segmentation_morphology.png")

    pipeline_diagram(ART/"pipeline_diagram.png")

    if table:

        plot_test_counts(table,ART/"temporal_counts.png")

        error_examples(data_root,table,ART/"test_examples.png")





def stage_montage(stages:list[np.ndarray],labels:list[str],path:Path):

    canvas=Image.new("RGB",(1850,350),"white"); d=ImageDraw.Draw(canvas)

    for i,(a,label) in enumerate(zip(stages,labels)):

        x=10+i*368

        thumb=Image.fromarray(a).convert("RGB").resize((350,280))

        canvas.paste(thumb,(x,42)); d.text((x,12),label,fill="black",font=fitfont(17,True))

    canvas.save(path)





def comparison_figure(a:np.ndarray,path:Path):

    """Eşikleme ve morfoloji çıktılarını aynı geliştirme karesinde karşılaştırıyorum."""

    panels=[]

    for seg in ["fixed","otsu","adaptive"]:

        m=threshold_image(a,seg,60,31,3)

        panels.append((np.uint8(m)*255,f"{seg} (threshold)"))

        if seg=="otsu":

            for op,k in [("erosion",3),("dilation",5),("opening",3),("closing",5)]:

                mm=apply_morphology(m,[(op,k)])

                n,_,_=connected_components(mm,50)

                panels.append((np.uint8(mm)*255,f"Otsu + {op} {k}x{k}: {n} objects"))

    cols=4; canvas=Image.new("RGB",(4*370,2*335),"white"); d=ImageDraw.Draw(canvas)

    for i,(im,label) in enumerate(panels):

        x=(i%cols)*370+8; y=(i//cols)*335+31

        thumb=Image.fromarray(im).convert("RGB").resize((352,278))

        canvas.paste(thumb,(x,y)); d.text((x,y-23),label,fill="black",font=fitfont(15,True))

    canvas.save(path)





def pipeline_diagram(path:Path):

    im=Image.new("RGB",(1500,470),"white"); d=ImageDraw.Draw(im)

    boxes=[("Tiff kare","8-bit grayscale"),("Yoğunluk dönüşümü", "Final JSON parametresi"),("Filtre", "Gaussian / median / none"),("Eşikleme", "Otsu / fixed / adaptive"),("Morfoloji", "erosion, dilation, opening, closing"),("Bağlı bileşen", "min alan eşiği"),("Hücre sayısı", "bir kare için tahmin")]

    x=18; y=155; bw=185; bh=150; gap=27

    for i,(title,sub) in enumerate(boxes):

        x=18+i*(bw+gap)

        d.rounded_rectangle((x,y,x+bw,y+bh),radius=16,fill="#eff6ff",outline="#1d4ed8",width=3)

        d.text((x+12,y+30),title,font=fitfont(19,True),fill="#111827")

        words=sub.split(); lines=[]; cur=""

        for word in words:

            test=(cur+" "+word).strip()

            if len(test)>20: lines.append(cur); cur=word

            else: cur=test

        if cur: lines.append(cur)

        for j,line in enumerate(lines): d.text((x+12,y+76+j*24),line,font=fitfont(16),fill="#374151")

        if i<len(boxes)-1:

            ax=x+bw+3; ay=y+bh//2

            d.line((ax,ay,ax+gap-7,ay),fill="#2563eb",width=4)

            d.polygon([(ax+gap-7,ay),(ax+gap-17,ay-8),(ax+gap-17,ay+8)],fill="#2563eb")

    d.text((24,365),"Tahminler yalnızca geliştirme ve doğrulamada ayarlanır; test tahminleri final konfigürasyonu kaydedildikten sonra üretilir.",font=fitfont(20),fill="#111827")

    im.save(path)





def error_examples(data_root:Path,table:list[dict],path:Path):

    ordered=sorted(table,key=lambda r:abs(int(r["final_error"])))

    picks=[ordered[0],ordered[len(ordered)//2],ordered[-1]]

    canvas=Image.new("RGB",(1500,440),"white"); d=ImageDraw.Draw(canvas)

    captions=["Doğruya en yakın", "Temsilî hata", "En büyük hata"]

    for i,(r,caption) in enumerate(zip(picks,captions)):

        a=read_gray(data_root/r["sequence"]/r["image_file"])

        x=15+i*500

        d.text((x,18),caption,font=fitfont(21,True),fill="#111827")

        vis=intensity_transform(a,"stretch")

        base_mask=threshold_image(a,"otsu")

        cfg=json.loads((OUT/"final_pipeline.json").read_text(encoding="utf-8"))

        _,_,fin_mask=run_config(a,cfg)

        # Kontrastı gerilmiş görüntüde sadece baseline'ın bulduğu alanları kırmızı,

        # sadece nihai yöntemin bulduklarını mavi, ortak alanları beyaz çiziyorum.

        rgb=np.stack([vis,vis,vis],axis=-1).astype(np.uint8)

        b=base_mask; f=fin_mask

        rgb[b & ~f]=[245,90,80]; rgb[f & ~b]=[75,145,255]; rgb[b & f]=[245,245,245]

        thumb=Image.fromarray(rgb).resize((460,335))

        canvas.paste(thumb,(x,58))

        d.text((x,398),f"t{int(r['frame']):03d}: gerçek {r['reference_count']}, baseline {r['baseline_prediction']}, final {r['final_prediction']}",font=fitfont(15),fill="#1f2937")

    d.text((20,422),"Kırmızı: yalnız baseline | Mavi: yalnız nihai | Beyaz: iki maskenin kesişimi",font=fitfont(14),fill="#475569")

    canvas.save(path)





def plot_test_counts(rows:list[dict],path:Path):

    w,h=1400,640; im=Image.new("RGB",(w,h),"white"); d=ImageDraw.Draw(im)

    d.text((26,18),"Test blokları: gerçek ve tahmin edilen hücre sayıları",fill="#111827",font=fitfont(24,True))

    rows=sorted(rows,key=lambda r:int(r["frame"]))

    blocks=[]

    for r in rows:

        if not blocks or int(r["frame"])-int(blocks[-1][-1]["frame"])>1: blocks.append([r])

        else: blocks[-1].append(r)

    vals=[int(r[k]) for r in rows for k in ("reference_count","baseline_prediction","final_prediction")]

    lo,hi=min(vals),max(vals); hi=max(hi,lo+1)

    x0,x1,y0,y1=70,1330,100,540

    colors={"reference_count":"#111827","baseline_prediction":"#e11d48","final_prediction":"#2563eb"}

    names={"reference_count":"Gerçek","baseline_prediction":"Baseline","final_prediction":"Nihai pipeline"}

    span=(x1-x0)/len(blocks)

    for bi,block in enumerate(blocks):

        pts_by={k:[] for k in colors}

        for j,r in enumerate(block):

            x=x0+bi*span+span*(j+0.5)/len(block)

            for k in colors:

                y=y1-(int(r[k])-lo)/(hi-lo)*(y1-y0); pts_by[k].append((x,y))

        for k,pts in pts_by.items():

            d.line(pts,fill=colors[k],width=3)

            for x,y in pts: d.ellipse((x-5,y-5,x+5,y+5),fill=colors[k])

        d.text((x0+bi*span+12,y1+25),f"Blok {bi+1}: t{int(block[0]['frame']):03d}-t{int(block[-1]['frame']):03d}",fill="#374151",font=fitfont(18,True))

    for v in range(lo,hi+1):

        y=y1-(v-lo)/(hi-lo)*(y1-y0)

        d.line((x0-4,y,x1,y),fill="#e5e7eb",width=1); d.text((28,y-9),str(v),fill="#4b5563",font=fitfont(15))

    d.line((x0,y0,x0,y1),fill="#374151"); d.line((x0,y1,x1,y1),fill="#374151")

    for i,k in enumerate(colors):

        x=850+i*155; d.line((x,65,x+28,65),fill=colors[k],width=4); d.text((x+36,54),names[k],fill=colors[k],font=fitfont(16,True))

    d.text((x0,y1+62),"Zaman blokları arasında çizgi bağlantısı yoktur; yalnızca aynı 5 karelik blok içi değişim gösterilir.",fill="#4b5563",font=fitfont(15))

    im.save(path)





def write_notebook():

    # Notebook'u yeniden çalıştırılabilir tutmak için hücre çıktılarını boş bırakıyorum.

    import json as _json

    cells=[

      {"cell_type":"markdown","metadata":{},"source":["# Klasik Yöntemlerle Mikroskobik Hücre Sayımı\n","Bu notebook, seçim, geliştirme deneyleri, doğrulama, kilitli test tahmini ve rapor dosyalarını `main.py` üzerinden üretir. Test referansları final tahminleri yazılana dek okunmaz."]},

      {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["from pathlib import Path\n","import main\n","data_root = main.DATA_DEFAULT\n","rows = main.save_selection(data_root)\n","main.data_inspection(data_root, rows)\n","rows[:3]"]},

      {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["experiments = main.run_experiments(data_root, rows)\n","experiments"]},

      {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["pipeline_results, chosen, final_config = main.evaluate_pipelines(data_root, rows)\n","chosen, pipeline_results"]},

      {"cell_type":"markdown","metadata":{},"source":["## Test kilidi\n","Aşağıdaki hücre, seçilen yöntemin 15 test karesi üzerindeki tahminlerini önce ayrı CSV'ye yazar. Sonraki hücre ancak bu dosya oluştuktan sonra referans anotasyonları okur."]},

      {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["locked_predictions = main.save_locked_test_predictions(data_root, rows, final_config)\n","locked_predictions"]},

      {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["test_table, test_summary = main.score_test(data_root)\n","main.render_examples(data_root, rows, final_config, test_table)\n","test_summary"]},

      {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["import subprocess, sys\n","subprocess.run([sys.executable, 'make_report.py'], check=True)"]},

    ]

    nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10+"}},"nbformat":4,"nbformat_minor":5}

    (BASE/"main.ipynb").write_text(_json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")





def main_cli():

    parser=argparse.ArgumentParser(description=__doc__)

    parser.add_argument("stage",choices=["all","select","inspect","experiments","validate","lock-test","score-test"],default="all",nargs="?")

    parser.add_argument("--data-root",type=Path,default=DATA_DEFAULT)

    args=parser.parse_args(); OUT.mkdir(exist_ok=True); ART.mkdir(parents=True,exist_ok=True)

    stage=args.stage; data=args.data_root

    if stage in ("all","select"): rows=save_selection(data)

    else: rows=load_selections()

    if stage in ("all","inspect"): data_inspection(data,rows)

    if stage in ("all","experiments"): run_experiments(data,rows)

    if stage in ("all","validate"): candidates,chosen,cfg=evaluate_pipelines(data,rows)

    if stage in ("all","lock-test"):

        cfg=json.loads((OUT/"final_pipeline.json").read_text(encoding="utf-8")); save_locked_test_predictions(data,rows,cfg)

    if stage in ("all","score-test"):

        table,summary=score_test(data)

        cfg=json.loads((OUT/"final_pipeline.json").read_text(encoding="utf-8")); render_examples(data,rows,cfg,table)

    write_notebook()

    print(f"Stage {stage} complete. Outputs: {OUT}")



if __name__=="__main__": main_cli()
