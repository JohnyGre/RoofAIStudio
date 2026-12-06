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
        try:
            # Google displays app passwords in groups when copied.
            mail.login(account.strip(), "".join(password.split()))
        except imaplib.IMAP4.error as exc:
            if "AUTHENTICATIONFAILED" not in str(exc).upper():
                raise
            raise ValueError("Gmail odmietol prihlásenie. Skontroluj adresu schránky a vlož do poľa Heslo aplikácie 16-znakové heslo aplikácie vytvorené pre tento účet Google.") from None
        typ,_ = mail.select("INBOX",readonly=True)
        if typ!="OK":
            raise ValueError("Gmail nesprístupnil doručenú poštu.")
        return mail
    except Exception:
        try:
            mail.logout()
        except (OSError, imaplib.IMAP4.error):
            pass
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
PURPOSE = re.compile(r"(?=.*\b3\s*[-–]?\s*d\b)(?=.*\bmodel(?:ov|y|ing))", re.I | re.S)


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


def visible(locator):
    for item in locator.all():
        if item.is_visible():
            return item
    return None


CYCLE = re.compile(r"^(?:2\.|II\.)\s*cyklus\b", re.I)
CLOUD = re.compile(r"mra[čc]n[áao]\s+bodov", re.I)


def second_cycle_product(page):
    item = visible(page.get_by_role("radio", name=MB2)) or visible(page.locator("label,mat-radio-button,mat-option,button,[role=option]").filter(has_text=MB2))
    if item is not None:
        return item
    # Some forms label both products alike, with the cycle only on the group.
    group = page.get_by_role("group", name=CYCLE)
    for section in group.all():
        item = visible(section.get_by_role("radio", name=CLOUD)) or visible(section.get_by_text(CLOUD))
        if item is not None:
            return item
    return None


def prepare_export(page, log, stop=None, timeout=120):
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    def try_click(control):
        try:
            control.click(timeout=1500)
            return True
        except PlaywrightTimeout:
            return False

    end = time.monotonic() + timeout
    menu_opened = False
    export_clicked = False
    expanded = False
    reported = False
    log("Otváram panel Export údajov v téme Terén.")
    while time.monotonic() < end:
        if stop is not None and stop.is_set():
            raise ValueError("Čakanie na Mapku bolo zastavené.")
        proceed = visible(page.get_by_role("button", name=re.compile(r"^Pokračovať$", re.I)))
        if proceed is not None:
            if try_click(proceed):
                page.wait_for_timeout(300)
                continue
        product = second_cycle_product(page)
        if product is not None:
            return product
        cycle = visible(page.get_by_role("button", name=CYCLE))
        if cycle is not None and not expanded and cycle.get_attribute("aria-expanded") != "true":
            expanded = try_click(cycle)
        else:
            action = visible(page.get_by_role("button", name=re.compile(r"^Export údajov$", re.I)))
            if action is None:
                action = visible(page.get_by_role("menuitem", name=re.compile("Export údajov", re.I))) or visible(page.get_by_role("link", name=re.compile("Export údajov", re.I)))
            if action is None and menu_opened:
                action = visible(page.get_by_text("Export údajov",exact=True))
            if action is not None and not export_clicked:
                export_clicked = try_click(action)
            elif not menu_opened and not export_clicked and not visible(page.get_by_text("Export údajov",exact=True)):
                menu = visible(page.get_by_role("button", name=re.compile(r"menu|ponuka",re.I))) or visible(page.locator("button").filter(has_text=re.compile(r"^\s*menu\s*$",re.I)))
                if menu is not None:
                    menu_opened = try_click(menu)
        if not reported and end-time.monotonic() < timeout-8:
            log("Hľadám Mračno bodov druhého cyklu. Ak Chrome zobrazuje prihlásenie, dokonči ho v okne Mapky.")
            reported = True
        page.wait_for_timeout(400)
    raise ValueError("V paneli Export údajov sa nezobrazilo mračno druhého cyklu. Skontroluj dostupnosť produktu v tejto lokalite.")


def select_purpose(page, step):
    from playwright.sync_api import TimeoutError as PlaywrightTimeout, expect

    selector = ", ".join(
        f"{tag}[{attr}=dataUse]:visible"
        for tag in ("select", "mat-select", "[role=combobox]")
        for attr in ("name", "formcontrolname")
    )
    field = page.locator(selector).or_(page.get_by_role("combobox", name=re.compile(r"účel", re.I))).first
    expect(field).to_be_visible(timeout=12000)
    if field.evaluate("e => e.tagName") == "SELECT":
        options = field.locator("option").filter(has_text=PURPOSE)
        expect(options.first).to_be_attached(timeout=5000)
        if options.count() != 1:
            raise ValueError("Formulár ponúka viac účelov pre 3D modelovanie.")
        field.select_option(index=options.first.evaluate("e => e.index"))
        expect(field.locator("option:checked")).to_have_text(PURPOSE)
        return
    if PURPOSE.search(field.inner_text()):
        return
    step("Otvorenie ponuky účelov")
    options = page.locator('mat-option:visible, [role="option"]:visible')
    if field.get_attribute("aria-expanded") != "true":
        # Material supports opening a focused select with Enter even when a
        # floating label or a transparent overlay intercepts pointer events.
        field.focus()
        field.press("Enter")
        try:
            options.first.wait_for(state="visible", timeout=2000)
        except PlaywrightTimeout:
            if field.get_attribute("aria-expanded") != "true":
                field.click(timeout=4000)
    options.first.wait_for(state="visible", timeout=8000)
    step("Vyhľadanie možnosti pre 3D modelovanie")
    choices = options.filter(has_text=PURPOSE)
    try:
        choices.first.wait_for(state="visible", timeout=3000)
    except PlaywrightTimeout:
        labels = " | ".join(" ".join(t.split()) for t in options.all_inner_texts())
        raise ValueError("Ponuka neobsahuje rozpoznaný účel 3D modelovania. Možnosti: " + labels[:500]) from None
    if choices.count() != 1:
        raise ValueError("Výber účelu nie je jednoznačný: " + " | ".join(choices.all_inner_texts())[:500])
    option = choices.first
    try:
        option.click(timeout=3000)
    except PlaywrightTimeout:
        if not PURPOSE.search(field.inner_text()):
            option.evaluate("e => e.click()")
    step("Overenie zvoleného účelu")
    expect(field).to_contain_text(PURPOSE, timeout=5000)


def licence_control(page):
    # Prefer an accessible name. Material can also render the legal link beside
    # an unnamed checkbox, inside a small shared form row.
    words = re.compile(r"licen[čcs]|podmien|podmín|licen[cs]e|terms of use", re.I)
    named = page.get_by_role("checkbox", name=words)
    if named.count() == 1:
        return named
    controls = page.locator("input[type=checkbox], [role=checkbox]:not(:has(input[type=checkbox]))")
    matches = []
    for control in controls.all():
        context = control.evaluate("""el => {
            const visible = e => e && e.getClientRects().length && getComputedStyle(e).visibility !== 'hidden';
            const host = el.closest('mat-checkbox,label') || el;
            if (!visible(host) && !visible(el.parentElement)) return '';
            const own = [el.getAttribute('aria-label'), el.name, el.id,
                el.getAttribute('formcontrolname'), host.getAttribute('formcontrolname'),
                ...(el.labels || [])].map(x => typeof x === 'string' ? x : x?.textContent || '').join(' ');
            const texts = [own];
            for (let row = host, n = 0; row && n < 4; row = row.parentElement, n++) {
                if (row.matches('body, html, form, main') ||
                    row.querySelectorAll('input[type=checkbox], [role=checkbox]:not(:has(input[type=checkbox]))').length > 1 ||
                    row.querySelector('input[type=email],select,mat-select')) break;
                const text = (row.innerText || '').trim();
                if (text.length > 400) break;
                texts.push(text);
            }
            return texts.join(' ');
        }""")
        if words.search(context):
            matches.append(control)
    return matches[0] if len(matches) == 1 else None


def confirm_licence(page, step, stop=None):
    from playwright.sync_api import Error as PlaywrightError

    end = time.monotonic() + 5
    control = licence_control(page)
    while control is None and time.monotonic() < end:
        page.wait_for_timeout(250)
        control = licence_control(page)
    if control is not None:
        if control.is_checked():
            return
        try:
            control.check(timeout=1800)
        except PlaywrightError:
            if page.is_closed():
                raise
            if control.is_enabled() and not control.is_checked():
                control.evaluate("e => e.click()")
        if control.is_checked():
            return

    # Leave the live form available when the portal changes its markup.
    step("V okne Mapky zaškrtni licenčné podmienky a potvrď voľbu v paneli RoofAI")
    page.evaluate("""() => {
        const panel = document.createElement('aside');
        panel.id = 'roofai-licence-help';
        Object.assign(panel.style,{position:'fixed',right:'16px',bottom:'16px',zIndex:'2147483647',
            background:'white',color:'#15352a',padding:'14px',maxWidth:'300px',boxShadow:'0 2px 15px #777'});
        panel.textContent = 'RoofAI: V exportnom formulári skontroluj a zaškrtni súhlas s licenčnými podmienkami. ';
        const done = document.createElement('button');
        done.type = 'button'; done.textContent = 'Potvrdzujem zaškrtnutie';
        done.onclick = () => { panel.dataset.done = 'yes'; };
        panel.append(done); document.body.append(panel);
    }""")
    panel = page.locator("#roofai-licence-help")
    try:
        end = time.monotonic() + 180
        while time.monotonic() < end:
            if stop is not None and stop.is_set():
                raise ValueError("Čakanie na potvrdenie licencie bolo zastavené.")
            if panel.get_attribute("data-done") == "yes":
                current = licence_control(page)
                if current is None or current.is_checked():
                    return
                panel.evaluate("el => delete el.dataset.done")
                step("Mapka stále zobrazuje prázdne políčko licencie")
            page.wait_for_timeout(300)
        raise ValueError("Uplynul čas na potvrdenie licenčných podmienok v Mapke.")
    finally:
        if not page.is_closed():
            panel.evaluate("el => el.remove()")


def submit_order(page,lat,account,product,step,stop=None):
    step("Výber mračna bodov 2. cyklu")
    from playwright.sync_api import expect
    if product.get_attribute("type") == "radio":
        expect(product).to_be_enabled(timeout=10000)
        control_id = product.get_attribute("id")
        label = page.locator(f'label[for="{control_id}"]:visible') if control_id else None
        if label is not None and label.count() == 1:
            label.click(timeout=5000)
        else:
            product.check(timeout=5000)
        expect(product).to_be_checked()
    else:
        product.click(timeout=10000)
    step("Vyplnenie e-mailu")
    page.locator("input[type=email]:visible").fill(account)
    step("Výber účelu použitia")
    select_purpose(page, step)
    step("Potvrdenie licenčných podmienok")
    confirm_licence(page,step,stop)
    step("Označenie oblasti na mape")
    mark_area(page,lat)
    step("Odoslanie vyznačenej oblasti")
    button=page.get_by_role("button",name=re.compile(r"^(Export(?:ovať)?|Odoslať(?: požiadavku)?)$",re.I)).last
    # Playwright waits for enabled. A single click avoids duplicate requests.
    button.click(timeout=12000)


def open_export(lat,lon,account,log,stop=None):
    from playwright.sync_api import sync_playwright
    url=f"https://zbgis.skgeodesy.sk/mapka/sk/teren/export?pos={lat:.7f},{lon:.7f},19"
    pw=sync_playwright().start()
    context=None
    stage="Spustenie Google Chrome"
    def step(label):
        nonlocal stage
        stage=label
        log(label+"…")
    try:
        step(stage)
        profile=Path.home()/".roof_ai_studio"/"chrome-mapka"
        context=pw.chromium.launch_persistent_context(str(profile),channel="chrome",headless=False,locale="sk-SK",viewport={"width":1440,"height":960})
        page=context.pages[0] if context.pages else context.new_page()
        page.set_default_timeout(12000)
        step("Načítanie stránky Mapky")
        page.goto(url,wait_until="domcontentloaded",timeout=45000)
        step("Otvorenie exportu a vyhľadanie produktu")
        product=prepare_export(page,log,stop)
        submit_order(page,lat,account,product,step,stop)
        log("Kliknutie na odoslanie prebehlo. Čakám na e-mail s novým výrezom.")
        return pw,context
    except Exception as exc:
        if context:context.close()
        pw.stop()
        raise RuntimeError(f"Mapka sa zastavila pri kroku «{stage}». {str(exc).splitlines()[0]}") from exc
