"""Local project reader and dimension export for both RoofAIStudio model formats."""
import csv
import io
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages


class Drawing:
    def __init__(self, path):
        self.path = Path(path)
        with zipfile.ZipFile(path) as archive:
            self.model = json.loads(archive.read("model.json"))
            self.cloud = None
            if "body.npy" in archive.namelist():
                with archive.open("body.npy") as f:
                    self.cloud = np.load(io.BytesIO(f.read()), allow_pickle=False)
        self.faces = []
        self.edges = []
        origin_z = self.model["zaciatok"][2]
        for p in self.model.get("plochy", []):
            rings = p["obrysy"]
            height = p["vyska_m_Bpv"] - origin_z
            face = dict(id=p["id"], rings=rings, z=height, area=p["plocha_meranych_buniek_m2"])
            self.faces.append(face)
            rows = iter(e for e in self.model["hrany"] if e["plocha"] == p["id"])
            for ring in rings:
                for a,b in zip(ring, ring[1:]):
                    e = next(rows)
                    self.edges.append(dict(id=e["id"], face=p["id"], a=a,b=b,kind=e["typ"], rise=e.get("prevysenie_m"),fall=e.get("priecny_spad_percent")))
        for p in self.model.get("polygony", []):
            v = p["vrcholy"]
            self.faces.append(dict(id=p["id"], rings=[[q[:2] for q in v+[v[0]]]], z=float(np.mean([q[2] for q in v])), area=p["plocha"], heights=[q[2] for q in v+[v[0]]]))
        if self.model.get("polygony"):
            for e in self.model["hrany"]:
                self.edges.append(dict(id=e["id"],face=e["polygony"][0],a=e["start"][:2],b=e["end"][:2],kind=e["typ"]))
        if not self.faces:
            raise ValueError("ZIP neobsahuje rozpoznaný výkres.")
        self.dimensions = self.model.get("rucne_koty", [])
        self.lookup = {f["id"]: f for f in self.faces}

    def payload(self):
        cloud = self.cloud
        sample = [] if cloud is None else cloud[::max(1,math.ceil(len(cloud)/16000))].round(2).tolist()
        return dict(address=self.model["adresa"],faces=self.faces,edges=self.edges,cloud=sample,dimensions=self.dimensions)

    def section(self, edge_id, t):
        e = next(e for e in self.edges if e["id"] == edge_id)
        if self.cloud is None:
            return []
        a,b = np.array(e["a"]),np.array(e["b"])
        direction = (b-a)/max(.001,np.linalg.norm(b-a))
        mid = a+(b-a)*np.clip(t,0,1)
        nearby=self.cloud[np.all(abs(self.cloud[:,:2]-mid)<3.5,axis=1)]
        delta=nearby[:,:2]-mid
        across=delta@np.array([-direction[1],direction[0]])
        mask=(abs(delta@direction)<.22)&(abs(across)<3)
        return np.column_stack([across[mask],nearby[mask,2]+self.model["zaciatok"][2]]).round(3).tolist()

    def export(self, dims, target):
        checked=[]
        for d in dims:
            face=self.lookup[d["face"]]
            ring=face["rings"][d["ring"]][:-1]
            i,j=d["i"],d["j"]
            if not 0<=i<len(ring) or not 0<=j<len(ring) or i==j:raise ValueError("Vyber dva rôzne rohy.")
            a,b=ring[i],ring[j]
            checked.append(dict(id=f"K{len(checked)+1:02}",face=face["id"],ring=d["ring"],i=i,j=j,a=a,b=b,length=math.dist(a,b)))
        model=dict(self.model,rucne_koty=checked)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage=Path(tmp)
            with zipfile.ZipFile(self.path) as src,zipfile.ZipFile(stage/"export.zip","w",zipfile.ZIP_DEFLATED) as dst:
                import shutil
                for info in src.infolist():
                    if info.filename in ("model.json","kontrola.pdf","koty_kontrola.csv","strecha.obj"):continue
                    with src.open(info) as reader,dst.open(info.filename,"w",force_zip64=True) as writer:shutil.copyfileobj(reader,writer)
                dst.writestr("model.json",json.dumps(model,ensure_ascii=False))
                obj=src.read("strecha.obj").split(b"\n# RoofAIStudio dimensions")[0]+b"\n# RoofAIStudio dimensions\n"
                table=io.StringIO();writer=csv.writer(table,delimiter=";");writer.writerow(["Kóta","Plocha","Pôdorys [m]"])
                with PdfPages(stage/"kontrola.pdf") as pdf:
                    for selected in [None,*dict.fromkeys(d["face"] for d in checked)]:
                        fig=Figure(figsize=(11.7,8.3));ax=fig.subplots()
                        for f in self.faces:
                            if selected and f["id"]!=selected:continue
                            for r in f["rings"]:ax.plot(*np.array(r).T,color="#637c79",lw=.9)
                        for d in checked:
                            if selected and d["face"]!=selected:continue
                            a,b=np.array(d["a"]),np.array(d["b"])
                            ax.plot(*np.stack([a,b]).T,color="#ab431b",lw=2,marker="|")
                            ax.text(*((a+b)/2),f"{d['id']} · {d['length']:.2f} m",fontsize=9,bbox=dict(fc="white",ec="none",alpha=.85))
                        ax.set_aspect("equal");ax.set_title(model["adresa"]+" · "+(selected or "Kontrola kót"));ax.set_xlabel("Východ [m]");ax.set_ylabel("Sever [m]");pdf.savefig(fig)
                for d in checked:
                    writer.writerow([d["id"],d["face"],f"{d['length']:.3f}"])
                    f=self.lookup[d["face"]]
                    obj+=f"g {d['id']}\n".encode()
                    for pt,idx in [(d["a"],d["i"]),(d["b"],d["j"])]:
                        z=f["heights"][idx] if "heights" in f else f["z"]
                        obj+=("v %.4f %.4f %.4f\n"%(*pt,z)).encode()
                    obj+=b"l -2 -1\n"
                dst.write(stage/"kontrola.pdf","kontrola.pdf")
                dst.writestr("koty_kontrola.csv",table.getvalue().encode("utf-8-sig"));dst.writestr("strecha.obj",obj)
            os.replace(stage/"export.zip",target)
