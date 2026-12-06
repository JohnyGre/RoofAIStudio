"""Loopback-only web workspace for the local Windows application."""
import json
import os
import queue
import secrets
import shutil
import tempfile
import threading
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote
import time

from drawing import Drawing
from roof_koty import process_job, DATA, default_account


class Studio:
    def __init__(self, folder):
        self.folder=Path(folder)
        self.events=queue.Queue()
        self.stop=threading.Event()
        self.files={}
        self.drawing=None
        self.busy=False
        self.log=[]
        self.version=0
        self.download=None
        self.lock=threading.RLock()

    def load(self,path):
        drawing=Drawing(path)
        self.drawing=drawing
        self.version+=1

    def start(self,params):
        if self.busy:raise ValueError("Spracovanie už beží.")
        paths=[self.files[k] for k in params.get("files",[])]
        if len(paths)==1 and zipfile.is_zipfile(paths[0]):
            with zipfile.ZipFile(paths[0]) as z:
                if "model.json" in z.namelist():
                    self.load(paths[0]);self.log=["Výkres je otvorený."];return
        addr=params["address"].strip()
        account = password = ""
        if not paths:
            if not addr:
                raise ValueError("Pre nový výrez z Mapky zadaj adresu domu.")
            account = params["email"].strip() or default_account()
            password = params["password"] or os.getenv("GMAIL_APP_PASSWORD", "")
            if not (account and password):
                raise ValueError("Pre doručenie nového výrezu vyplň Gmail a heslo aplikácie.")
        self.stop.clear();self.busy=True;self.log=["Začínam spracovanie…"]
        threading.Thread(target=process_job,args=(self,addr,params["gps"],account,password,paths,params["flat"]),daemon=True).start()

    def status(self):
        while not self.events.empty():
            kind,value=self.events.get()
            if kind=="finish":
                self.busy=False
                if value:self.load(value)
            else:self.log.append(value)
        return dict(busy=self.busy,log=self.log[-12:],version=self.version)

def main():
    token=secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory() as tmp:
        app=Studio(tmp)
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def send(self,body,kind="application/json",code=200):
                self.send_response(code);self.send_header("Content-Type",kind);self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff");self.end_headers();self.wfile.write(body)
            def valid(self):
                return self.headers.get("Host")==f"127.0.0.1:{self.server.server_port}" and self.headers.get("X-Studio-Key")==token
            def do_GET(self):
                if self.valid():self.server.last_seen=time.monotonic()
                if self.path=="/" and self.headers.get("Host")==f"127.0.0.1:{self.server.server_port}":
                    html=Path(__file__).with_name("studio.html").read_text(encoding="utf-8-sig")
                    return self.send(html.replace("__SESSION_KEY__",token).encode(),"text/html; charset=utf-8")
                if not self.valid():return self.send(b"{}",code=403)
                with app.lock:
                    if self.path=="/status":data=app.status()
                    elif self.path=="/drawing" and app.drawing:data=app.drawing.payload()
                    else:return self.send(b"{}",code=404)
                self.send(json.dumps(data).encode())
            def do_POST(self):
                if not self.valid():return self.send(b"{}",code=403)
                try:
                    size=int(self.headers.get("Content-Length",0))
                    if self.path.startswith("/file/"):
                        name=Path(unquote(self.path.rsplit("/",1)[1])).name
                        ext=Path(name).suffix.lower()[1:]
                        if ext not in ("zip","laz","las"):raise ValueError("Nepodporovaný súbor.")
                        key=uuid.uuid4().hex;path=app.folder/(key+"_"+name)
                        with path.open("wb") as f:
                            while size:
                                chunk=self.rfile.read(min(size,1024*1024))
                                if not chunk:raise ValueError("Neúplný súbor.")
                                f.write(chunk);size-=len(chunk)
                        app.files[key]=path;data=key
                    else:
                        if size>2000000:raise ValueError("Príliš veľká požiadavka.")
                        p=json.loads(self.rfile.read(size) or b"{}")
                        with app.lock:
                            data=True
                            if self.path=="/start":app.start(p)
                            elif self.path=="/stop":app.stop.set()
                            elif self.path=="/section":data=app.drawing.section(p["id"],p["t"])
                            elif self.path=="/export":
                                if p["version"]!=app.version:raise ValueError("Výkres sa zmenil. Otvor ho znova.")
                                DATA.mkdir(parents=True,exist_ok=True)
                                dest=DATA/("Kontrola_"+uuid.uuid4().hex[:8]+".zip");app.drawing.export(p["dims"],dest);data=str(dest);app.download=dest
                            elif self.path=="/show" and app.download:os.startfile(app.download.parent)
                            else:raise ValueError("Neznáma akcia.")
                    self.send(json.dumps(data).encode())
                except Exception as exc:self.send(json.dumps(str(exc)).encode(),code=400)
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        url=f"http://127.0.0.1:{server.server_port}/"
        import sys
        if len(sys.argv)>1:app.load(Path(sys.argv[1]))
        elif Path(__file__).with_name("Ukazka_Trnava.zip").exists():app.load(Path(__file__).with_name("Ukazka_Trnava.zip"))
        server.last_seen=time.monotonic()
        def close_idle():
            while True:
                time.sleep(10)
                if not app.busy and time.monotonic()-server.last_seen>120:
                    server.shutdown();return
        threading.Thread(target=close_idle,daemon=True).start()
        # App mode keeps the drawing in its own chromeless surface.
        chrome=next((p for p in [Path(os.getenv("PROGRAMFILES","."))/"Google/Chrome/Application/chrome.exe",Path(os.getenv("LOCALAPPDATA","."))/"Google/Chrome/Application/chrome.exe"] if p.is_file()),None)
        if chrome:
            import subprocess
            subprocess.Popen([str(chrome),"--app="+url,"--window-size=1440,920"])
        else:webbrowser.open(url)
        try:server.serve_forever()
        finally:server.server_close()

if __name__=="__main__":main()
