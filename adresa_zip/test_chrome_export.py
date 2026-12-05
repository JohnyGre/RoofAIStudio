"""Offline regression for the delayed export menu and identical product names."""
import unittest
from playwright.sync_api import sync_playwright
from mapka_prijem import prepare_export,submit_order

class ChromeExportTest(unittest.TestCase):
    def test_delayed_menu_and_cycle_selection(self):
        with sync_playwright() as runner:
            browser=runner.chromium.launch(channel="chrome",headless=True)
            try:
                page=browser.new_page()
                page.set_content("""
<button aria-label="Menu" onclick="setTimeout(()=>document.querySelector('#exp').hidden=false,150)">Menu</button>
<button id="exp" hidden onclick="document.querySelector('main').hidden=false">Export údajov</button>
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

if __name__=="__main__":
    unittest.main()
