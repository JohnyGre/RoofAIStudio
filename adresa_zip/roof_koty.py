"""RoofAIStudio: lokálny pracovný postup adresa → mračno → kóty."""
import ast
import unicodedata
from html.parser import HTMLParser
import os
import zipfile
import queue
import re
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import requests
from kotovanie import building,export_model
from mapka_prijem import checkpoint,wait_export,open_export

DATA=Path.home()/"RoofAI-zakazky"



def default_account():
    account=os.getenv("GMAIL_USER") or os.getenv("GMAIL_EMAIL")
    if account:return account
    settings=Path.home()/".roof_ai_studio"/"koty-gmail.txt"
    if settings.is_file():return settings.read_text(encoding="utf-8").strip()
    monitor=Path(__file__).resolve().parents[1]/"tools"/"gmail_monitor.py"
    if monitor.is_file():
        for node in ast.parse(monitor.read_text(encoding="utf-8-sig")).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="GMAIL_USER" for t in node.targets):
                if isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):return node.value.value
    return ""


def package(out,target):
    required=["model.json","strecha.obj","hrany.csv","koty.pdf"]
    if not all((out/f).is_file() and (out/f).stat().st_size for f in required):
        raise ValueError("Výstupy sú neúplné.")
    with zipfile.ZipFile(target,"x",zipfile.ZIP_DEFLATED,allowZip64=True) as archive:
        for item in sorted(out.rglob("*")):
            if item.is_file():archive.write(item,item.relative_to(out))
    with zipfile.ZipFile(target) as archive:
        if archive.testzip():raise ValueError("Kontrola ZIP zlyhala.")


class AddressText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts=[]
    def handle_data(self,text):
        self.parts.append(text)


def registry_point(address):
    # OMA exposes the complete streetnumber and WGS84 coordinates on a house page.
    parts=[x.strip() for x in address.split(",") if x.strip()]
    if len(parts)!=2:return None
    match=re.fullmatch(r"(.+?)\s+(?:(\d+)/)?(\d+[a-zA-Z]?)",parts[0])
    if not match:return None
    street,inventory,number=match.groups()
    def slug(text):
        plain=unicodedata.normalize("NFKD",text).encode("ascii","ignore").decode().lower()
        return re.sub(r"[^a-z0-9]+","-",plain).strip("-")
    url=f"https://{slug(parts[1])}.oma.sk/u/{slug(street)}/{number.upper()}"
    resp=requests.get(url,timeout=15)
    if resp.status_code!=200:return None
    doc=AddressText();doc.feed(resp.text);txt=" ".join(" ".join(doc.parts).split())
    guard=r"streetnumber:\s*"+(re.escape(inventory) if inventory else r"\d+")+r"[ /]+"+re.escape(number)+r"\b"
    if not re.search(guard,txt,re.I):return None
    coords=re.search(r"lon:\s*([0-9.]+)\s*,\s*lat:\s*([0-9.]+)",txt,re.I)
    if coords:return float(coords[2]),float(coords[1])
    return None


def locate(address,gps):
    if gps.strip():
        lat,lon=map(float,gps.split(","))
    else:
        address=re.sub(r"\b\d{3}\s?\d{2}\b","",address).strip()
        try:
            point=registry_point(address)
        except requests.RequestException:
            point=None
        if point and 47<point[0]<50 and 16<point[1]<23:return point
        r=requests.get("https://nominatim.openstreetmap.org/search",params=dict(q=address,countrycodes="sk",format="jsonv2",addressdetails=1,limit=5),headers={"User-Agent":"RoofAIStudio/3 Slovak roof measurement"},timeout=20)
        r.raise_for_status()
        requested=set(re.findall(r"(?<!\w)\d+[a-zA-Z]?(?!\w)",address.casefold()))
        match=[]
        for item in r.json():
            number=item.get("address",{}).get("house_number","").casefold()
            house_parts=set(re.split(r"[/\s-]+",number))
            last_house=re.search(r"/(\d+[a-z]?)\b",address.casefold())
            if requested and (requested<=house_parts or (last_house and number==last_house.group(1))):
                match.append(item)
        if len(match)!=1:raise ValueError("Presný dom sa nepodarilo jednoznačne nájsť. Doplň GPS bod na streche a spusti znova.")
        lat,lon=float(match[0]["lat"]),float(match[0]["lon"])
    if not (47<lat<50 and 16<lon<23):raise ValueError("GPS má mať tvar zemepisná šírka, dĺžka na Slovensku.")
    return lat,lon


class Window:
    def __init__(self,root):
        self.root=root;root.title("RoofAIStudio • Kótovanie striech");root.geometry("720x560")
        self.events=queue.Queue();self.stop=threading.Event();self.files=[];self.last=None
        frame=ttk.Frame(root,padding=20);frame.pack(fill="both",expand=True);frame.columnconfigure(1,weight=1)
        ttk.Label(frame,text="Zameranie strechy",font=("Segoe UI",18,"bold")).grid(row=0,column=0,columnspan=2,sticky="w",pady=(0,12))
        fields=[]
        for i,(label,value) in enumerate([("Adresa domu",""),("GPS (voliteľné)",""),("Gmail pre export",default_account()),("Heslo aplikácie Gmail","")],1):
            ttk.Label(frame,text=label).grid(row=i,column=0,sticky="w",padx=(0,14))
            entry=ttk.Entry(frame,show="*" if i==4 else "");entry.insert(0,value);entry.grid(row=i,column=1,sticky="ew",pady=3);fields.append(entry)
        self.flat=tk.BooleanVar(value=False)
        ttk.Checkbutton(frame,text='Plochá strecha s atikou',variable=self.flat).grid(row=8,column=0,sticky='w')
        self.fields=fields
        self.source=tk.StringVar(value="Zdroj: nový výrez z Mapky")
        ttk.Label(frame,textvariable=self.source).grid(row=5,column=0,columnspan=2,sticky="w",pady=8)
        bar=ttk.Frame(frame);bar.grid(row=6,column=0,columnspan=2,sticky="w")
        self.go=ttk.Button(bar,text="Objednať a vytvoriť ZIP",command=self.start);self.go.pack(side="left")
        ttk.Button(bar,text="Vybrať ZIP / LAZ",command=self.choose).pack(side="left",padx=4)
        ttk.Button(bar,text="Použiť Mapku",command=self.remote).pack(side="left")
        ttk.Button(bar,text="Zastaviť čakanie",command=self.stop.set).pack(side="left",padx=4)
        self.log=tk.Text(frame,height=11,wrap="word",font=("Segoe UI",10));self.log.grid(row=7,column=0,columnspan=2,sticky="nsew",pady=10);frame.rowconfigure(7,weight=1)
        self.open=ttk.Button(frame,text="Otvoriť výsledný ZIP",command=lambda:os.startfile(self.last));self.open.grid(row=8,column=1,sticky="e");self.open.state(["disabled"])
        root.after(120,self.poll)
    def choose(self):
        f=filedialog.askopenfilenames(title="Vyber všetky prekrývajúce sa dlaždice výrezu",filetypes=[("Mračno bodov","*.laz *.las *.zip")])
        if f:self.files=list(map(Path,f));self.source.set(f"Zdroj: {len(f)} lokálnych súborov")
    def remote(self):
        self.files=[];self.source.set("Zdroj: nový výrez z Mapky")
    def poll(self):
        while not self.events.empty():
            kind,msg=self.events.get()
            if kind=="finish":
                self.go.state(["!disabled"])
                if msg:self.last=msg;self.open.state(["!disabled"])
            else:self.log.insert("end",msg+"\n");self.log.see("end")
        self.root.after(120,self.poll)
    def start(self):
        addr,gps,account,password=[e.get().strip() for e in self.fields]
        password=password or os.getenv("GMAIL_APP_PASSWORD","")
        if not addr or (not self.files and not(account and password)):
            messagebox.showinfo("Zameranie","Zadaj adresu. Pri priamom príjme vyplň Gmail a jeho heslo aplikácie alebo vyber lokálne LAZ.");return
        self.stop.clear();self.go.state(["disabled"]);self.log.delete("1.0","end")
        threading.Thread(target=self.work,args=(addr,gps,account,password,self.files.copy(),self.flat.get()),daemon=True).start()
    def work(self,address,gps,account,password,files,flat=False):
        log=lambda s:self.events.put(("log",s))
        result=None;browser=None
        try:
            log("Hľadám presný adresný bod…");lat,lon=locate(address,gps);log(f"GPS: {lat:.7f}, {lon:.7f}")
            DATA.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=DATA) as temp:
                stage=Path(temp);found=None
                if not files:
                    marker=checkpoint(account,password)
                    settings=Path.home()/".roof_ai_studio"/"koty-gmail.txt"
                    settings.parent.mkdir(parents=True,exist_ok=True)
                    settings.write_text(account,encoding="utf-8")
                    browser=open_export(lat,lon,account,log,self.stop)
                    def check(paths):
                        nonlocal found
                        found=building(paths,lat,lon)
                        return found is not None
                    files=wait_export(account,password,marker,stage/"prijem",check,log,self.stop)
                else:
                    expanded=[]
                    for i,path in enumerate(files):
                        if path.suffix.lower()!=".zip":expanded.append(path);continue
                        dest=stage/f"import_{i}";dest.mkdir()
                        with zipfile.ZipFile(path) as archive:
                            for j,entry in enumerate(archive.infolist()):
                                if Path(entry.filename).suffix.lower() in (".laz",".las"):
                                    local=dest/f"{j}_{Path(entry.filename).name}"
                                    import shutil
                                    with archive.open(entry) as src,local.open("wb") as dst:shutil.copyfileobj(src,dst)
                                    expanded.append(local)
                    found=building(expanded,lat,lon) if expanded else None
                if not found:raise ValueError("Pri adrese nie je dosť bodov budovy triedy 6. Over GPS a rozsah výrezu.")
                if self.stop.is_set():raise ValueError("Zastavené.")
                log(f"Vybraných {len(found[0])} bodov. Počítam roviny, hrany a kóty…")
                out=stage/"vysledky"
                if flat:
                    from plocha_strecha import export_flat
                    export_flat(found,out,address,log)
                else:
                    export_model(found,out,address,log)
                if (stage/"prijem").exists():
                    dest=out/"mracno";dest.mkdir()
                    for i,f in enumerate(files):f.replace(dest/f"{i}_{f.name}")
                slug=re.sub(r"[^\w.-]+","_",address)[:80]
                final=DATA/(datetime.now().strftime("%Y%m%d-%H%M%S")+"_"+slug+"_"+uuid.uuid4().hex[:6])
                tempzip=stage/"zakazka.zip"
                package(out,tempzip)
                final=final.parent/(final.name+".zip")
                tempzip.rename(final)
                result=final
                log("Hotový ZIP: "+str(final))
        except Exception as exc:log("Zameranie sa nedokončilo: "+str(exc))
        finally:
            if browser:
                pw,context=browser
                try:
                    if context:context.close()
                except Exception:pass
                finally:
                    try:pw.stop()
                    except Exception:pass
            self.events.put(("finish",result))


if __name__=="__main__":
    root=tk.Tk();Window(root);root.mainloop()
