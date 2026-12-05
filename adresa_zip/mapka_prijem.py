"""Príjem výrezu z Mapky. Prihlásenie na portál prebieha v prehliadači."""
import email
import html
import imaplib
import re
import shutil
import time
import zipfile
from email import policy
from pathlib import Path
from urllib.parse import urlsplit, urljoin
from email.utils import parseaddr
import math

import requests


def official(url):
    p = urlsplit(url)
    return p.scheme == "https" and any(
        p.hostname == domain or (p.hostname or "").endswith("." + domain)
        for domain in ("skgeodesy.sk", "gku.sk", "geodesy.gov.sk")
    )


def export_links(raw):
    msg = email.message_from_bytes(raw, policy=policy.default)
    sender = parseaddr(str(msg.get("From", "")))[1].split("@")[-1]
    if not official("https://" + sender):
        return []
    if re.search(r"\bMB[ _-]?1\b",str(msg.get("Subject","")),re.I):
        return []
    urls = []
    for part in msg.walk():
        if part.get_content_type() in ("text/plain", "text/html"):
            for url in re.findall(r"""https://[^\s<>"')\]]+""", html.unescape(part.get_content())):
                path = urlsplit(url).path.lower()
                if official(url) and ("export/result" in path or path.endswith((".laz", ".zip"))):
                    urls.append(url)
    return list(dict.fromkeys(urls))


def download(url, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for _ in range(6):
        if not official(url):
            raise ValueError("Odkaz smeruje mimo serverov poskytovateľa.")
        with requests.get(url, stream=True, allow_redirects=False, timeout=(12,90)) as r:
            if r.is_redirect:
                url = urljoin(url, r.headers["Location"])
                continue
            r.raise_for_status()
            archive = folder / "prenos.bin"
            with archive.open("wb") as out:
                for chunk in r.iter_content(1024*1024):
                    out.write(chunk)
            break
    else:
        raise ValueError("Príliš veľa presmerovaní.")
    if zipfile.is_zipfile(archive):
        files = []
        with zipfile.ZipFile(archive) as z:
            for i, info in enumerate(z.infolist()):
                if Path(info.filename).suffix.lower() in (".las",".laz"):
                    dst = folder / f"{i}_{Path(info.filename).name}"
                    with z.open(info) as source, dst.open("wb") as out:
                        shutil.copyfileobj(source,out)
                    files.append(dst)
        archive.unlink()
        if not files:
            raise ValueError("Export neobsahuje LAS/LAZ.")
        return files
    with archive.open("rb") as src:
        if src.read(4) != b"LASF":
            raise OSError("Export ešte neobsahuje mračno bodov.")
    dst = folder / "export.laz"
    archive.replace(dst)
    return [dst]


def inbox(account,password):
    mail = imaplib.IMAP4_SSL("imap.gmail.com",timeout=20)
    try:
        mail.login(account,password)
        typ,_ = mail.select("INBOX",readonly=True)
        if typ!="OK":
            raise ValueError("Gmail nesprístupnil doručenú poštu.")
        return mail
    except Exception:
        mail.logout()
        raise


def checkpoint(account,password):
    with inbox(account,password) as m:
        nxt=m.response("UIDNEXT")[1][0]
        validity=m.response("UIDVALIDITY")[1][0]
        return int(validity),int(nxt)


def wait_export(account,password,marker,folder,has_building,log,stop):
    validity,first=marker
    seen=set()
    deadline=time.monotonic()+3600
    while time.monotonic()<deadline and not stop.is_set():
        try:
            with inbox(account,password) as mail:
                if int(mail.response("UIDVALIDITY")[1][0])!=validity:
                    raise ValueError("Gmail zmenil číslovanie správ. Spusť nový príjem.")
                typ,data=mail.uid("search",None,"UID",f"{first}:*")
                if typ!="OK":
                    raise OSError("Gmail dočasne nevrátil správy.")
                for uid in data[0].split():
                    if int(uid)<first or uid in seen:
                        continue
                    typ,header=mail.uid("fetch",uid,"(BODY.PEEK[HEADER.FIELDS (FROM)])")
                    if typ!="OK":continue
                    raw=next((p[1] for p in header if isinstance(p,tuple)),b"")
                    sender=parseaddr(str(email.message_from_bytes(raw).get("From","")))[1]
                    if not official("https://"+sender.split("@")[-1]):
                        seen.add(uid)
                        continue
                    typ,body=mail.uid("fetch",uid,"(BODY.PEEK[])")
                    if typ!="OK":continue
                    raw=next((p[1] for p in body if isinstance(p,tuple)),b"")
                    for i,url in enumerate(export_links(raw)):
                        files=download(url,folder/f"{int(uid)}_{i}")
                        years=[]
                        for file in files:
                            for stamp in re.findall(r"(?<!\d)(\d{8})(?!\d)",file.name):
                                year=int(stamp[:4]) if stamp.startswith("20") and int(stamp[:4])<2100 else int(stamp[-4:])
                                if 2000<=year<=2099:years.append(year)
                        if years and min(years)<2022:continue
                        if has_building(files): return files
                        log("Doručený výrez nepokrýva zadaný dom. Čakám ďalej.")
                    seen.add(uid)
        except (OSError,imaplib.IMAP4.abort,requests.RequestException,zipfile.BadZipFile) as exc:
            log("Dočasná chyba príjmu, zopakujem kontrolu: "+type(exc).__name__)
        stop.wait(20)
    raise ValueError("Čakanie sa skončilo. Neskôr môžeš načítať doručený LAZ zo súboru.")



MB2 = re.compile(r"(?:mračn[áo]|mracn[ao])\s+bodov\s*(?:2[.,]0|\(?(?:2\.|II\.)\s*cyklus)",re.I)
PURPOSE = re.compile(r"3\s*D\s+modelovanie\s+a\s+zobrazovanie",re.I)


def mark_area(page,lat):
    canvas=page.locator(".mapboxgl-canvas:visible,.maplibregl-canvas:visible,.ol-viewport:visible,.esri-view-surface:visible,canvas:visible").last
    canvas.wait_for(state="visible",timeout=20000)
    bounds=canvas.bounding_box()
    if not bounds or min(bounds["width"],bounds["height"])<200:
        raise ValueError("Mapové okno nemá dostatočnú veľkosť pre výrez.")
    x=bounds["x"]+bounds["width"]/2
    y=bounds["y"]+bounds["height"]/2
    radius=min(170,bounds["width"]*.2,bounds["height"]*.2,35/(156543.03392*math.cos(math.radians(lat))/2**19))
    tool=page.locator("[title*='obdĺžnik' i]:visible,[aria-label*='obdĺžnik' i]:visible,[mattooltip*='obdĺžnik' i]:visible")
    if tool.count():
        tool.first.click()
        page.mouse.move(x-radius,y-radius)
        page.mouse.down()
        page.mouse.move(x+radius,y+radius,steps=12)
        page.mouse.up()
    else:
        # The terrain export panel activates a polygon drawing tool.
        for dx,dy in ((-1,-1),(1,-1),(1,1)):
            page.mouse.click(x+dx*radius,y+dy*radius)
        page.mouse.dblclick(x-radius,y+radius)


def submit_order(page,lat,account):
    product=page.get_by_role("radio",name=MB2)
    if product.count():
        product.first.check()
    else:
        page.get_by_text(MB2).first.click(timeout=15000)
    page.locator("input[type=email]:visible").fill(account)
    purpose=page.locator("mat-select[name=dataUse]:visible,select[name=dataUse]:visible").first
    if purpose.evaluate("(e) => e.tagName")=="SELECT":
        opts=purpose.locator("option").all_text_contents()
        choice=next((o for o in opts if PURPOSE.search(o)),None)
        if not choice:raise ValueError("Formulár neponúka účel 3D modelovanie a zobrazovanie.")
        purpose.select_option(label=choice)
    else:
        purpose.click()
        page.get_by_role("option",name=PURPOSE).first.click()
    consent=page.get_by_role("checkbox",name=re.compile("licenč|podmienk",re.I))
    consent.first.check()
    mark_area(page,lat)
    button=page.get_by_role("button",name=re.compile(r"^(Export(?:ovať)?|Odoslať(?: požiadavku)?)$",re.I)).last
    # Playwright waits for enabled. A single click avoids duplicate requests.
    button.click(timeout=12000)


def open_export(lat,lon,account,log):
    from playwright.sync_api import sync_playwright
    url=f"https://zbgis.skgeodesy.sk/mapka/sk/teren/export?pos={lat:.7f},{lon:.7f},19"
    pw=sync_playwright().start()
    context=None
    try:
        profile=Path.home()/".roof_ai_studio"/"prehliadac-mapka"
        context=pw.chromium.launch_persistent_context(str(profile),channel="msedge",headless=False,viewport={"width":1440,"height":960})
        page=context.new_page()
        page.goto(url,wait_until="domcontentloaded",timeout=45000)
        proceed=page.get_by_role("button",name="Pokračovať")
        if proceed.count() and proceed.first.is_visible():proceed.first.click()
        log("Vyberám druhý cyklus. Ak Mapka vyžaduje prihlásenie, dokonči ho v otvorenom okne.")
        page.get_by_text(MB2).first.wait_for(timeout=120000)
        submit_order(page,lat,account)
        log("Kliknutie na odoslanie prebehlo. Čakám na e-mail s novým výrezom.")
        return pw,context
    except Exception as exc:
        if context:context.close()
        pw.stop()
        raise RuntimeError("Objednávku druhého cyklu sa nepodarilo dokončiť. Skontroluj dostupnosť produktu a formulár Mapky. "+str(exc).splitlines()[0]) from exc
