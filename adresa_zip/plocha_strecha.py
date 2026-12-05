"""Nízke strechy: súvislé merané povrchy a priečne rezy okrajmi."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve, distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import binned_statistic_2d
from shapely.geometry import MultiPoint, Point, box
from shapely.ops import unary_union

STEP = 0.5


def export_flat(found, folder, address, log):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    points, origin, sources = found
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rect = MultiPoint(points[::4, :2]).minimum_rotated_rectangle
    direction = np.diff(np.array(rect.exterior.coords)[:2], axis=0)[0]
    angle = np.arctan2(direction[1], direction[0]) % (np.pi / 2)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    xy = points[:, :2] @ rot
    base = np.floor(xy.min(axis=0))
    bins = [np.arange(v, m + STEP*1.1, STEP) for v,m in zip(base, xy.max(axis=0))]
    def raster(stat):
        return binned_statistic_2d(*xy.T, points[:,2], statistic=stat, bins=bins)[0]
    z = raster("median")
    count = raster("count")
    valid = (count >= 3) & (raster("std") < .16)
    ids = np.arange(z.size).reshape(z.shape)
    start, end = [], []
    for axis in (0, 1):
        a,b = ((slice(None,-1),slice(None)),(slice(1,None),slice(None))) if axis==0 else ((slice(None),slice(None,-1)),(slice(None),slice(1,None)))
        ok = valid[a] & valid[b] & (abs(z[a]-z[b]) < .19)
        start.extend(ids[a][ok]); end.extend(ids[b][ok])
    graph = coo_matrix((np.ones(len(start)),(start,end)),shape=(z.size,z.size))
    _, labels = connected_components(graph,directed=False)
    counts = np.bincount(labels)
    groups = np.flatnonzero(counts >= 32)
    groups = sorted(groups,key=lambda g:-counts[g])
    if not groups:
        raise ValueError("V mračne sa nenašla súvislá plocha aspoň 8 m².")
    tree = cKDTree(xy)
    faces, edges, profiles, obj = [], [], [], ["# metre, lokalny zaciatok v model.json"]
    vertex = 0
    fig = Figure(figsize=(10,10)); ax = fig.subplots()
    labels = labels.reshape(z.shape)
    for g in groups:
        mask = labels==g
        ij = np.argwhere(mask)
        # Fill only isolated one-cell sampling gaps, retaining larger holes.
        mask |= (~np.isfinite(z)) & (convolve(mask.astype(int),np.ones((3,3),int),mode="constant")>=7)
        cells = np.argwhere(mask)
        if len(cells) < 32: continue
        region = unary_union([box(*(base+STEP*i),*(base+STEP*(i+1))) for i in cells]).simplify(.42,preserve_topology=True)
        if region.geom_type != "Polygon": continue
        fid = f"P{len(faces)+1:02}"
        def real(v): return np.asarray(v) @ rot.T
        centers = base+(ij+.5)*STEP
        near = cKDTree(centers)
        heights = z[tuple(ij.T)]
        core = distance_transform_edt(mask)[tuple(ij.T)]>=3
        use = core if core.sum()>=10 else np.ones(len(ij),bool)
        design = np.c_[centers[use],np.ones(use.sum())]
        coef = np.linalg.lstsq(design,heights[use],rcond=None)[0]
        residual = heights[use]-design@coef
        faces.append(dict(id=fid,plocha_meranych_buniek_m2=len(ij)*STEP**2,sklon_trendu_percent=float(100*np.linalg.norm(coef[:2])),odchylka_P90_m=float(np.quantile(abs(residual),.9)),vyska_m_Bpv=float(np.median(heights)+origin[2]),obrysy=[]))
        # Measured mesh, preserving changes of fall within each contiguous field.
        obj.append("o "+fid)
        corner_index={}
        for i,j in cells:
            corners=[(i,j),(i+1,j),(i+1,j+1),(i,j+1)]
            for key in corners:
                if key in corner_index: continue
                x,y=key
                adj=z[max(0,x-1):x+1,max(0,y-1):y+1]
                same=labels[max(0,x-1):x+1,max(0,y-1):y+1]==g
                pos=base+STEP*np.array(key)
                h=np.median(adj[same]) if same.any() else heights[near.query(pos)[1]]
                vertex+=1; corner_index[key]=vertex
                obj.append("v %.3f %.3f %.3f"%(*real(pos),h))
            a,b,c1,d=(corner_index[k] for k in corners)
            obj.extend([f"f {a} {b} {c1}", f"f {a} {c1} {d}"])
        tag=real(np.array(region.representative_point().coords)[0])
        ax.text(*tag,fid,fontsize=7,ha="center")
        for ring in [region.exterior,*region.interiors]:
            coords=np.array(ring.coords)
            drawn=real(coords); ax.plot(*drawn.T,color="#486979",lw=.6)
            faces[-1]["obrysy"].append(drawn.tolist())
            for a,b in zip(coords,coords[1:]):
                delta=b-a; length=np.linalg.norm(delta)
                edge=dict(id=f"H{len(edges)+1:03}",plocha=fid,dlzka_podorys_m=round(float(length),2),typ="obrys meranej plochy")
                edges.append(edge)
                if length<3: continue
                tangent=delta/length
                normal=np.array([-tangent[1],tangent[0]])
                if not region.covers(Point((a+b)/2+.30*normal)):normal=-normal
                samples=[]
                stations=[]
                for along in np.linspace(.7,length-.7,max(3,int(length))):
                    mid=a+tangent*along
                    subset=tree.query_ball_point(mid,2.2)
                    off=xy[subset]-mid
                    across=off@normal
                    close=abs(off@tangent)<.43
                    inner=points[np.asarray(subset,int)[close & (across> .8) & (across<1.9)],2]
                    if len(inner)<5:continue
                    h=float(np.median(inner))
                    if abs(h-heights[near.query(mid+normal)[1]])>.25:continue
                    bins_x=np.arange(-1.15,.76,.15)
                    curve=[]
                    for x in bins_x:
                        vals=points[np.asarray(subset,int)[close & (abs(across-x)<.075)],2]
                        curve.append(float(np.median(vals)-h) if len(vals)>=2 else np.nan)
                    if np.isfinite(curve).any():
                        samples.append(curve); stations.append((mid,h))
                if len(samples)<3: continue
                arr=np.array(samples)
                curve=np.array([np.nanmedian(col) if np.isfinite(col).sum()>=max(3,len(samples)*.55) else np.nan for col in arr.T])
                raised=(curve>.12)&(curve<1.5)
                if np.any(raised[:-1]&raised[1:]):
                    edge["typ"]="kandidát na atiku"
                    edge["prevysenie_m"]=round(float(np.max(curve[raised])),2)
                    # Crown tilt requires independent evidence across several stations.
                    run=max(np.split(np.flatnonzero(raised),np.where(np.diff(np.flatnonzero(raised))>1)[0]+1),key=len)
                    fits=[]
                    if len(run)>=5:
                        inside=run[1:-1]
                        for sample in arr:
                            good=inside[np.isfinite(sample[inside])]
                            if len(good)>=3 and np.ptp(sample[good])<.12:
                                fits.append(np.polyfit(bins_x[good],sample[good],1)[0]*100)
                    if len(fits)>=5 and np.ptp(np.percentile(fits,[20,80]))<4:
                        edge["priecny_spad_percent"]=round(float(np.median(fits)),1)
                    # Export measured crown samples as points, avoiding an invented solid cap.
                    obj.append("g "+edge["id"]+"_koruna_vzorky")
                    for (mid,h),sample in zip(stations,arr):
                        for k in run:
                            if np.isfinite(sample[k]) and abs(sample[k]-curve[k])<.10:
                                loc=real(mid+bins_x[k]*normal)
                                vertex+=1
                                obj.extend(["v %.3f %.3f %.3f"%(*loc,h+sample[k]),f"p {vertex}"])
                    profiles.append((edge["id"],bins_x,curve))
                    ax.plot(*real([a,b]).T,color="#cd572d",lw=1.8)
                    ax.text(*real((a+b)/2),edge["id"],fontsize=5,color="#953319")
    if not faces:raise ValueError("Bez merateľných plôch.")
    ax.set_aspect("equal");ax.set_xlabel("Východ [m]");ax.set_ylabel("Sever [m]")
    ax.set_title(address+"\nSúvislé merané povrchy · oranžová = možná atika")
    with PdfPages(folder/"koty.pdf") as pdf:
        pdf.savefig(fig)
        for offset in range(0,len(profiles),9):
            fig=Figure(figsize=(11.7,8.3));axes=fig.subplots(3,3).ravel()
            for sub in axes:sub.set_visible(False)
            for sub,(name,x,y) in zip(axes,profiles[offset:offset+9]):
                sub.set_visible(True);sub.plot(x,y,".-");sub.axhline(0,color="gray");sub.set_title(name);sub.set_xlabel("Do strechy [m]");sub.set_ylabel("Nad krytinou [m]")
            fig.tight_layout();pdf.savefig(fig)
        for face in faces:
            fig=Figure(figsize=(11.7,8.3));sub=fig.subplots()
            sub.set_title(face["id"]+" · pôdorysné kóty meraného obrysu [m]")
            rows=iter(e for e in edges if e["plocha"]==face["id"])
            for loop in face["obrysy"]:
                coords=np.asarray(loop)
                sub.plot(*coords.T,lw=.8,color="#456776")
                for a,b in zip(coords,coords[1:]):
                    e=next(rows);mid=(a+b)/2
                    if e["typ"]=="kandidát na atiku":sub.plot(*np.array([a,b]).T,color="#cd572d",lw=2)
                    sub.annotate(e["id"],mid,fontsize=5)
            sub.set_aspect("equal");sub.grid(alpha=.18);pdf.savefig(fig)
        for offset in range(0,len(edges),42):
            fig=Figure(figsize=(8.3,11.7));sub=fig.subplots();sub.axis("off")
            sub.set_title("Pôdorysné kóty obrysu meraných plôch")
            for n,e in enumerate(edges[offset:offset+42]):
                sub.text(0, .97-n*.023,f"{e['id']}    {e['plocha']}    {e['dlzka_podorys_m']:.2f} m     {e['typ']}",fontsize=8)
            pdf.savefig(fig)
    with (folder/"hrany.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["id","plocha","dlzka_podorys_m","typ","prevysenie_m","priecny_spad_percent"]);w.writeheader();w.writerows(edges)
    data=dict(adresa=address,zaciatok=origin,subory=sources,krok_m=STEP,plochy=faces,hrany=edges)
    (folder/"model.json").write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
    (folder/"strecha.obj").write_text("\n".join(obj),encoding="utf-8")
    log(f"{len(faces)} súvislých povrchov, {len(profiles)} úsekov s možnou atikou.")
