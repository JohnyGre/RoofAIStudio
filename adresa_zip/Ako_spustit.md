# RoofAIStudio • Adresa až po ZIP

Spustite **Spustit.cmd** na Windows s Pythonom 3.11 alebo novším a Google Chrome. Pri prvom spustení sa vytvorí vlastné prostredie. Internet je potrebný na získanie bodov a stiahnutie závislostí.

Zadajte celú slovenskú adresu a kliknite na **Otvoriť zákazku**, zvoľte **Nový výrez z Mapky** a potvrďte tlačidlom **Otvoriť**. Aplikácia v Mapke vyberá produkt Mračno bodov 2.0, nastaví účel 3D modelovanie a zobrazovanie, zaznačí okolie adresy, potvrdí licenčné podmienky a klikne na odoslanie. Spustením objednávky poverujete aplikáciu týmito krokmi. Pri vypršaní prihlásenia môže portál vyžadovať ručné prihlásenie v otvorenom Chrome. Ak formulár druhý cyklus neponúka, objednávka sa zastaví.

Gmail použije existujúce GMAIL_APP_PASSWORD. E-mail sa načíta z GMAIL_USER alebo GMAIL_EMAIL, naposledy použitej adresy alebo z pôvodného nastavenia tools/gmail_monitor.py v tomto repozitári. Pri úspešnom prihlásení sa lokálne uloží iba adresa schránky. Heslo aplikácie možno zadať aj priamo do maskovaného poľa pre jeden beh.

Program sleduje nové správy od okamihu pred objednávkou a sťahuje odkazy poskytovateľa. Overí pokrytie domu bodmi budov. Výsledkom je ZIP v priečinku RoofAI-zakazky v domovskom priečinku. Obsahuje kótovaný PDF výkres, Blender OBJ, výkaz hrán CSV, model JSON a pri online objednávke prijaté LAZ. Ak máte export z Mapky už stiahnutý, vyberte zdroj Vlastný LAZ alebo ZIP. Pri nejednoznačnej adrese pomôže GPS bod na streche.

Geometria a kótovanie sú vlastná implementácia založená na priesečniciach rovín. Údaje v PDF sú odhady z LiDAR. Ak model obsahuje viac výškových úrovní, v model.json skontrolujte prekryv pôdorysov pred použitím súčtu plôch na objednávku materiálu.

V pôdoryse kliknite na hranu pre zobrazenie rezu a na plochu pre jej výmeru. Na karte 3D potiahnutím model otočíte. Jedna kóta medzi rohmi pridá pôdorysnú vzdialenosť medzi dvoma rohmi rovnakého obrysu. Späť odstráni poslednú kontrolnú kótu. Exportovať ZIP uloží kontrola.pdf, koty_kontrola.csv a model s pridanými kótami. Automatický výkaz a výkres zostávajú v ZIP ako podklad. Nové zákazky ukladajú merané body pre interaktívne rezy.

Pri vlastnom LAZ, LAS alebo ZIP z Mapky stačí vybrať súbor a stlačiť Otvoriť. Bez adresy a GPS sa použije budova najbližšie k stredu výrezu. Pri viacerých budovách zadajte GPS bod na požadovanej streche alebo adresu. Gmail sa používa iba na objednávku nového výrezu.
