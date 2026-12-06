"""Offline regression for the delayed export menu and identical product names."""
import unittest
from playwright.sync_api import sync_playwright
from mapka_prijem import prepare_export,submit_order,select_purpose,confirm_licence

class ChromeExportTest(unittest.TestCase):
    def test_delayed_menu_and_cycle_selection(self):
        with sync_playwright() as runner:
            browser=runner.chromium.launch(channel="chrome",headless=True)
            try:
                page=browser.new_page()
                page.set_content("""
<button aria-label="Menu" onclick="setTimeout(()=>{document.querySelector('#exp').hidden=false;setTimeout(()=>document.querySelector('#exp').disabled=false,1900)},150)">Menu</button>
<button id="exp" hidden disabled onclick="document.querySelector('main').hidden=false">Export údajov</button>
<main hidden><label><input type="radio" name="q" id="old">Mračno bodov</label>
<fieldset><legend>2. cyklus (2022 – 2026)</legend><label><input type="radio" name="q" id="new">Mračno bodov</label></fieldset>
<input type="email"><select name="dataUse"><option>Iný účel</option><option>3D modelovanie a zobrazovanie</option></select>
<label><input type="checkbox">Súhlasím s licenčnými podmienkami</label>
<canvas width="650" height="400" onclick="window.vertices=(window.vertices||0)+1"></canvas>
<button onclick="window.sent=(window.sent||0)+1">Odoslať</button></main>""")
                steps=[]
                product=prepare_export(page,steps.append,timeout=8)
                submit_order(page,48.23,"test@example.org",product,steps.append)
                self.assertTrue(page.locator("#new").is_checked())
                self.assertFalse(page.locator("#old").is_checked())
                self.assertGreaterEqual(page.evaluate("window.vertices"),4)
                self.assertEqual(page.evaluate("window.sent"),1)
            finally:
                browser.close()

    def test_material_purpose_with_overlay_and_hidden_option(self):
        with sync_playwright() as runner:
            browser=runner.chromium.launch(channel="chrome",headless=True)
            try:
                page=browser.new_page()
                page.set_content("""
<mat-select formcontrolname="dataUse" tabindex="0" role="combobox" aria-label="Účel"
 onkeydown="if(event.key==='Enter'){this.setAttribute('aria-expanded','true');list.hidden=false}">
 Vyberte účel</mat-select>
<div style="position:fixed;inset:0;z-index:3"></div>
<mat-option hidden>3D modelovanie a zobrazovanie</mat-option>
<div id="list" hidden><mat-option>Iné</mat-option>
<mat-option onclick="document.querySelector('mat-select').textContent=this.textContent;list.hidden=true">Modelovanie a vizualizácia v 3D</mat-option></div>""")
                select_purpose(page,lambda _:None)
                self.assertEqual(page.get_by_role("combobox").inner_text(),"Modelovanie a vizualizácia v 3D")
            finally:
                browser.close()

    def test_licence_separate_text_and_overlay(self):
        with sync_playwright() as runner:
            browser=runner.chromium.launch(channel="chrome",headless=True)
            try:
                page=browser.new_page()
                page.set_content("""
<form><label><input id="other" type="checkbox">Zapnúť vrstvu</label>
<div><mat-checkbox><input id="lic" type="checkbox" onchange="window.changes=(window.changes||0)+1"></mat-checkbox>
<span>Súhlasím s <a href="#">podmienkami používania údajov</a></span></div></form>
<div style="position:fixed;inset:0"></div>""")
                for _ in range(2):
                    confirm_licence(page,lambda _:None)
                self.assertTrue(page.locator("#lic").is_checked())
                self.assertFalse(page.locator("#other").is_checked())
                self.assertEqual(page.evaluate("window.changes"),1)
            finally:
                browser.close()

    def test_unrecognised_form_waits_for_manual_confirmation(self):
        with sync_playwright() as runner:
            browser=runner.chromium.launch(channel="chrome",headless=True)
            try:
                page=browser.new_page()
                page.set_content('<input type="checkbox" id="a"><input type="checkbox" id="b">')
                page.evaluate("""() => {
                    const timer=setInterval(() => {
                        const help=document.querySelector('#roofai-licence-help button');
                        if(help){ clearInterval(timer); document.querySelector('#b').click(); help.click(); }
                    },100);
                }""")
                steps=[]
                confirm_licence(page,steps.append)
                self.assertTrue(steps)
                self.assertTrue(page.locator("#b").is_checked())
                self.assertFalse(page.locator("#a").is_checked())
            finally:
                browser.close()

if __name__=="__main__":
    unittest.main()
