# D-091 – zber prírastkov RPI1/Modbus

**Iba na overenie prírastkov.** Konvertor zachováva poradie 28 stĺpcov podľa opisu dátového zdroja
a technické označenie všetkých sérií ako `load_kw` z PoC. Výkony sú vo W, SOC a teplota
nie sú spotreba. Fázy a súčty sa prekrývajú. Dataset nepoužívajte na plánovanie ani riadenie.

## Lokálny syntetický test

V koreňovom adresári repozitára s aktívnym venv a balíkmi pytest, pandas 2.x, pyarrow
a pydantic 2 spustite

```sh
ONEDATA_OUTPUT_BASE=local python -m pytest -q tests/test_umms_live.py tests/test_somes_long_reader.py
```

## Živé čítanie po kontrole kódu

Len v oprávnenom lokálnom prostredí s balíkmi fsspec, onedatafilerestclient a requests
podľa dependencies/requirements_0.txt. Nastavte ONEDATA_ONEZONE_HOST a bezpečne
sprístupnite ONEDATA_TOKEN s právom čítania v prostredí procesu. Zvoľte súkromný
lokálny adresár mimo repozitára a synchronizovaných priečinkov. Použite iba jeden
proces na adresár. Vyberte jeden z režimov.

```sh
python -m pieces.common_somes.umms_live --once --out "$HOME/.somes-d091"
python -m pieces.common_somes.umms_live --watch --poll-seconds 300 --out "$HOME/.somes-d091"
```

Prvý cyklus číta všetky dostupné denné súbory ModbusDataEHYYYY-MM-DD.txt z
`onedata:///UMMS/raw/RPI1/Modbus`. Ďalšie čítajú celé nové súbory a tie so zmenenou
veľkosťou. Režim watch čaká po každom pokuse, aj po chybe. Ukončíte ho cez Ctrl+C.
Režim once pri zlyhaní cyklu skončí s kódom 1. Do OneData nič nezapisuje.

Po prvých vzorkách použite adresár s `somes_long.parquet` a `manifest.json` ako
`load_csv` uzla 100. Pre lokálny Fetch nastavte `onedata_output_dir=local` a dodajte
ceny pre rovnaké obdobie v miestnom čase.

- Každý súbor predstavuje jeden miestny deň (Europe/Bratislava). Pri jesennom návrate
  hodín patrí prvý priechod 02:xx do CEST a druhý do CET. Ak sa nedá určiť jediný
  návrat alebo sa vyskytne neexistujúci jarný čas, deň sa preskočí (`dst`).
  Pri rovnakom okamihu v UTC vyhrá posledný riadok. Priemery za 15 minút majú čas začiatku intervalu v UTC.
  Aj neúplný interval sa zverejní a pri raste súboru nahradí podľa (series_id, datetime).
- `state.json` obsahuje najvyšší názov, veľkosti podľa názvu a najneskorší čas
  intervalu v UTC. Ukladá sa ako posledný. Pri nezmenenom vstupe sa súbory neprepisujú.
  `report.json` zachytáva posledný cyklus so zmenou vrátane vnútorných medzier
  medzi intervalmi. Medzery sa nedopĺňajú. Kontrolu výpadkov naďalej robí daily_check.
- Zmena pri rovnakej veľkosti sa nezistí. Zmazané intervaly sa automaticky neodstránia.
  Pri opravách histórie obnovte dataset v novom prázdnom adresári. Pri zmene sa lokálny
  Parquet načíta a prepíše celý. Pred nasadením overte objem histórie a úplnosť výpisu
  pri stránkovaní OneData.

## Diagnostika

Riadky s chybným miestnym časom alebo počtom stĺpcov sa vynechajú do 1 % vrátane.
Pri vyššom podiele alebo prázdnom súbore sa deň preskočí a ďalší cyklus ho skúsi znova.
V `report.json` má každý záznam `issues` meno súboru, kategóriu, počet chybných
riadkov a triedu chyby v `error` (`null` pri prijatom dni). Preskočený deň sám
osebe nezmení návratový kód úspešného cyklu.

`python -m pieces.common_somes.umms_live --diagnose` znovu prečíta všetky dni
bez zápisu. Pre problémové súbory vypíše aj počet riadkov, rozdelenie podľa počtu
stĺpcov a čísla riadkov s časom. Ak čas nemá rozpoznateľný tvar, uvedie `null`.

## Ako by jadro použil FetchEnergyDataPiece (podklad pre Stana)

Podľa DD-23 by `meter_format=umms_modbus` mohol pri každom behu Fetch zavolať
konverziu za posledných N dní bez stavu alebo použiť prírastkový zber so stavom
a datasetom v OneData. Pri výbere pomôžu čas cyklu a objem dát.

Návrh na overenie podľa DD 5.1 a OI-06 je previesť vybraný výkon meradla z W
na `meter_p_kw`, `SOC_aku` na `soc_pct` a `P_acu` z W na `bess_power_kw`.
Znamienka a výber meradla ostávajú otvorené. Teplota by zostala mimo týchto
sérií. Fetch by mohol porovnať vek poslednej platnej vzorky s `max_age_h`
a nahlásiť prekročenie spolu s medzerami.

## Jeden beh z príkazového riadka (PoC)

Jeden beh = zber prírastkov RPI1/Modbus (`umms_live --once`) a za ním `FetchEnergyDataPiece`, ako jeden plánovaný beh SoMES. Výstupy ostávajú lokálne, do OneData sa nič nezapisuje.

```sh
ONEDATA_OUTPUT_BASE=local PYTHONPATH=. python docs/d091/run_once.py --data "$HOME/.somes-d091-runs"
```

- `ONEDATA_TOKEN` (len čítanie) a `ONEDATA_ONEZONE_HOST` musia byť v prostredí procesu, nie v príkazovom riadku.
- V adresári `--data`: `live/` je dataset a stav, `runs/<run_id>/` sú výstupy Fetch a `run_summary.json`.
- Výpis obsahuje len počty a časy, nie namerané hodnoty.
