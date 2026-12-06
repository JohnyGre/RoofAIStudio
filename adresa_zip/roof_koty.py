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


def process_job(session,address,gps,account,password,files,flat=False):
    log=lambda s:session.events.put(("log",s))
    result=None;browser=None
    try:
        automatic = bool(files) and not (address.strip() or gps.strip())
        if automatic:
            lat = lon = None
            log("Čítam súradnice zo súborov. Vyberám budovu najbližšie k stredu výrezu.")
        else:
            log("Určujem polohu budovy…")
            lat, lon = locate(address, gps)
            log(f"GPS: {lat:.7f}, {lon:.7f}")
        if not address and files:
            name = re.sub(r"^[0-9a-f]{32}_", "", files[0].stem)
            address = f"{name} · " + ("stred výrezu" if automatic else "výber podľa GPS")
        DATA.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DATA) as temp:
            stage=Path(temp);found=None
            if not files:
                log("Overujem prihlásenie do Gmailu pred objednaním výrezu…")
                marker=checkpoint(account,password)
                settings=Path.home()/".roof_ai_studio"/"koty-gmail.txt"
                settings.parent.mkdir(parents=True,exist_ok=True)
                settings.write_text(account,encoding="utf-8")
                browser=open_export(lat,lon,account,log,session.stop)
                def check(paths):
                    nonlocal found
                    found=building(paths,lat,lon)
                    return found is not None
                files=wait_export(account,password,marker,stage/"prijem",check,log,session.stop)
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
                if not expanded:
                    raise ValueError("ZIP neobsahuje LAZ, LAS ani hotový model.json.")
                found=building(expanded,lat,lon)
            if not found:raise ValueError("Pri adrese nie je dosť bodov budovy triedy 6. Over GPS a rozsah výrezu.")
            if session.stop.is_set():raise ValueError("Zastavené.")
            log(f"Vybraných {len(found[0])} bodov. Počítam roviny, hrany a kóty…")
            out=stage/"vysledky"
            if flat:
                from plocha_strecha import export_flat
                export_flat(found,out,address,log)
            else:
                export_model(found,out,address,log)
            import numpy as np
            np.save(out/"body.npy", found[0].astype("float32"), allow_pickle=False)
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
        session.events.put(("finish",result))


if __name__=="__main__":
    from studio import main
    main()
