from pathlib import Path
import csv
import json
import math
import numpy as np
import laspy
from pyproj import CRS,Transformer
from scipy.ndimage import label
from shapely.geometry import Polygon
from roviny import reconstruct

TYPES={"h":"hrebeň","n":"nárožie","u":"úžľabie","o":"odkvap","s":"štít"}
JTSK=CRS.from_epsg(8353)


def cloud_center(files):
    bounds = []
    for path in files:
        with laspy.open(path) as reader:
            header = reader.header
            if header.point_count == 0:
                continue
            crs = header.parse_crs()
            if crs is None and "jtsk03" not in path.name.lower():
                raise ValueError(f"Chýba súradnicový systém súboru {path.name}.")
            transform = Transformer.from_crs(crs or JTSK, JTSK, always_xy=True)
            bounds.append(transform.transform_bounds(*header.mins[:2], *header.maxs[:2]))
    if not bounds:
        raise ValueError("Súbory neobsahujú žiadne body.")
    bounds = np.asarray(bounds)
    return (bounds[:, :2].min(axis=0) + bounds[:, 2:].max(axis=0)) / 2


def building(files,lat=None,lon=None):
    automatic = lat is None and lon is None
    origin=cloud_center(files) if automatic else np.array(Transformer.from_crs(4326,JTSK,always_xy=True).transform(lon,lat))
    chunks=[]
    used=[]
    for f in files:
        with laspy.open(f) as reader:
            h=reader.header
            crs=h.parse_crs()
            if crs is None and "jtsk03" not in Path(f).name.lower():
                raise ValueError(f"Neznámy súradnicový systém: {Path(f).name}")
            native=crs or JTSK
            to_native=Transformer.from_crs(JTSK,native,always_xy=True)
            bbox=to_native.transform_bounds(*(origin-90),*(origin+90))
            if any(h.maxs[i]<bbox[i] or h.mins[i]>bbox[i+2] for i in (0,1)):continue
            to_local=Transformer.from_crs(native,JTSK,always_xy=True)
            count=0
            for d in reader.chunk_iterator(250000):
                x,y=np.asarray(d.x),np.asarray(d.y)
                m=(d.classification==6)&(x>=bbox[0])&(x<=bbox[2])&(y>=bbox[1])&(y<=bbox[3])
                if np.any(m):
                    e,n=to_local.transform(x[m],y[m]);chunk=np.column_stack((e-origin[0],n-origin[1],np.asarray(d.z)[m]))
                    chunks.append(chunk);count+=len(chunk)
            if count:used.append(Path(f).name)
    if not chunks:return None
    p=np.unique(np.vstack(chunks).round(3),axis=0)
    grid=np.floor((p[:,:2]-p[:,:2].min(axis=0))/.5).astype(int)
    mask=np.zeros(grid.max(axis=0)+1,bool);mask[tuple(grid.T)]=True
    labels,_=label(mask,np.ones((3,3)));groups=labels[tuple(grid.T)]
    sizes=np.bincount(groups);valid=sizes[groups]>=100
    if not valid.any():return None
    idx=np.flatnonzero(valid)[np.argmin(np.linalg.norm(p[valid,:2],axis=1))]
    if not automatic and np.linalg.norm(p[idx,:2])>6:return None
    p=p[groups==groups[idx]]
    if np.max(abs(p[:,:2]))>=89:raise ValueError("Budova zasahuje za pracovný výrez 180 m.")
    z0=float(np.floor(p[:,2].min()));p[:,2]-=z0
    return p,[*origin,z0],used


def export_model(found,folder,address,log):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import PdfPages
    points,origin,used=found
    planes=reconstruct(points)
    if not planes:raise ValueError("Mračno neposkytlo dostatok bodov na modelovanie rovín.")
    folder.mkdir(parents=True,exist_ok=True)
    faces=[];edges=[];index={};obj=["# metre; S-JTSK JTSK03 / Bpv; lokalny zaciatok "+str(origin)]
    nv=0
    for pl in planes:
        v=np.asarray(pl["vertices_3d"],float)
        if len(v)<3:continue
        polygon=Polygon(v[:,:2])
        if not polygon.is_valid or polygon.area<.1:continue
        ident=f"P{len(faces)+1:02}"
        obj.append("o "+ident)
        for pt in v:obj.append("v %.5f %.5f %.5f"%tuple(pt))
        obj.append("f "+" ".join(str(nv+k+1) for k in range(len(v))));nv+=len(v)
        sideids=[]
        for a,b in zip(v,np.roll(v,-1,axis=0)):
            key=tuple(sorted((tuple(np.round(a,3)),tuple(np.round(b,3)))))
            if key not in index:
                row=dict(id=f"H{len(edges)+1:02}",typ="neurčená",start=a.tolist(),end=b.tolist(),polygony=[],dlzka_3d=float(np.linalg.norm(a-b)),podorys=float(np.linalg.norm((a-b)[:2])))
                index[key]=row;edges.append(row)
            row=index[key];row["polygony"].append(ident);sideids.append(row["id"])
            vector=b[:2]-a[:2];length=np.linalg.norm(vector)
            if length>0:
                unit=vector/length;offset=pl["points"][:,:2]-a[:2];along=offset@unit
                near=(abs(offset@np.array([-unit[1],unit[0]]))<.55)&(along>=0)&(along<=length)
                bins=max(1,math.ceil(length))
                support=np.count_nonzero(np.histogram(along[near],bins=bins,range=(0,length))[0])/bins
                row["podpora"]=min(row.get("podpora",1),float(support))
        pitch=pl["slope_deg"]
        faces.append(dict(id=ident,vrcholy=v.tolist(),hrany=sideids,sklon=float(pitch),obvod=float(np.linalg.norm(v-np.roll(v,-1,axis=0),axis=1).sum()),plocha=polygon.area/math.cos(math.radians(pitch))))
    if not faces:raise ValueError("Nevznikol žiadny platný polygón.")
    from shapely.ops import unary_union
    from shapely.geometry import LineString, Point
    polygons=[Polygon(np.asarray(f["vrcholy"])[:,:2]) for f in faces]
    border=unary_union(polygons).boundary
    fit=[np.linalg.lstsq(np.c_[np.asarray(f["vrcholy"])[:,:2],np.ones(len(f["vrcholy"]))],np.asarray(f["vrcholy"])[:,2],rcond=None)[0] for f in faces]
    seams=[]
    for h in edges:
        a,b=np.asarray(h["start"]),np.asarray(h["end"]);d=b-a
        js=[int(k[1:])-1 for k in h["polygony"]];line=LineString([a[:2],b[:2]])
        if len(js)==2 and line.length>.001:
            n=np.array([-d[1],d[0]])/line.length;mid=(a[:2]+b[:2])/2
            if not polygons[js[0]].covers(Point(mid+.005*n)):n=-n
            bend=(fit[js[0]][:2]-fit[js[1]][:2])@n
            if abs(bend)<.015:h["typ"]="spoj v rovine"
            elif bend>0:h["typ"]="úžľabie"
            else:h["typ"]="hrebeň" if abs(d[2])/line.length<.025 else "nárožie"
            seams.append(h["id"])
        elif border.buffer(.04).covers(line):
            h["typ"]="okraj plochej časti" if faces[js[0]]["sklon"]<4.6 else ("odkvap (odhad)" if abs(d[2])/max(line.length,.001)<.15 else "šikmý okraj")
    overlap=max(0.,sum(p.area for p in polygons)-unary_union(polygons).area)
    log(f"Prekryv pôdorysov {overlap:.1f} m². Vonkajšie okraje sú odvodené z bodov.")
    from itertools import combinations
    from shapely.ops import polygonize
    boundaries=[p.boundary for p in polygons]
    for i,j in combinations(range(len(polygons)),2):
        shared=polygons[i].intersection(polygons[j])
        if shared.area<1e-7:continue
        a,b,c=fit[i]-fit[j];normal=np.array([a,b])
        norm=np.linalg.norm(normal)
        if norm<1e-8:continue
        midpoint=np.array(shared.centroid.coords[0])
        center=midpoint-normal*(midpoint@normal+c)/norm**2
        x0,y0,x1,y1=shared.bounds
        tangent=np.array([-b,a])*max(1,np.hypot(x1-x0,y1-y0))/norm
        boundaries.append(LineString([center-tangent,center+tangent]))
    upper_area=0.
    for cell in polygonize(unary_union(boundaries)):
        point=cell.representative_point()
        covering=[i for i,p in enumerate(polygons) if p.covers(point)]
        if covering:
            roof=max(covering,key=lambda i:fit[i]@[point.x,point.y,1])
            upper_area+=cell.area*np.sqrt(1+fit[roof][:2]@fit[roof][:2])
    model=dict(adresa=address,zaciatok=origin,subory=used,pocet_bodov=len(points),horny_povrch_m2=upper_area,prekryv_podorysov_m2=overlap,polygony=faces,hrany=edges,priesecnice=seams)
    (folder/"model.json").write_text(json.dumps(model,ensure_ascii=False,indent=2),encoding="utf-8")
    (folder/"strecha.obj").write_text("\n".join(obj)+"\n",encoding="utf-8")
    with (folder/"hrany.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f,delimiter=";");w.writerow(["Hrana","Polygóny","Typ","Pôdorys [m]","Dĺžka 3D [m]","Pokrytie [%]"])
        for h in edges:w.writerow([h["id"]," / ".join(h["polygony"]),h["typ"],round(h["podorys"],3),round(h["dlzka_3d"],3),round(100*h.get("podpora",0))])
    with PdfPages(folder/"koty.pdf") as pdf:
        for face in [None,*faces]:
            fig=Figure(figsize=(11.69,8.27));ax=fig.add_axes([.07,.14,.60,.72]);fig.text(.06,.92,address,fontsize=17)
            selected=[face] if face else faces
            for s in selected:
                v=np.asarray(s["vrcholy"]);ax.fill(*v[:,:2].T,alpha=.25);ax.plot(*np.vstack((v,v[0]))[:,:2].T,lw=.8)
                c=Polygon(v[:,:2]).representative_point();ax.text(c.x,c.y,s["id"],ha="center")
            ids=set(face["hrany"]) if face else set()
            for h in edges:
                if face and h["id"] in ids:
                    xy=(np.asarray(h["start"])+h["end"])/2;ax.text(*xy[:2],h["id"],fontsize=8,ha="center",bbox=dict(facecolor="white",edgecolor="none",pad=1))
            ax.set_aspect("equal");ax.set_xlabel("východ [m]");ax.set_ylabel("sever [m]")
            if face:
                lines=[face["id"],f"Sklon {face['sklon']:.1f}°",f"Šikmá plocha {face['plocha']:.2f} m²",f"Obvod {face['obvod']:.2f} m","", "Hrana     Dĺžka po streche"]
                lines += [f"{h['id']}    {h['dlzka_3d']:.2f} m    {h['typ']}" for h in edges if h["id"] in ids]
            else:
                lines=["Pracovné zameranie",f"{len(points)} bodov budovy",f"{len(faces)} polygónov",f"Súčet plôch {sum(s['plocha'] for s in faces):.1f} m²",f"Horný povrch {upper_area:.1f} m²",f"Prekryv v pôdoryse {overlap:.1f} m²","", "Detail každej plochy je","na nasledujúcich stranách."]
            fig.text(.71,.81,"\n".join(lines),va="top",fontsize=min(11,390/max(35,len(lines))),linespacing=1.5)
            fig.text(.06,.045,"Zdroj bodov: "+", ".join(used)[:120]+"\nObvod je odhad z LiDAR. Pred objednávkou over okraje, presahy a napojenia.",fontsize=8)
            pdf.savefig(fig)
    log(f"Hotovo: {len(faces)} polygónov, {len(edges)} strán po zlúčení zhodných koncov.")
