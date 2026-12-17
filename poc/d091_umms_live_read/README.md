# SOM.11 / D-091 — PoC: živé čítanie dát z UMMS cez FetchEnergyDataPiece

## Úloha a výsledok

**Úloha:** SOM.11 (vlastníci AT, SV — D-090), rozhodnutie **D-091**: *"Test čítania
priebežne aktualizovaných dát (3–5 min) aktuálnym SoMES z nového priestoru UMMS; pri
probléme návrh nového termínu SOM.11 s komentárom."* Termín 20. 12. 2026.

**Výsledok: D-091 dokázané (17. 12. 2026).** `FetchEnergyDataPiece` reálne číta živé,
priebežne pribúdajúce dáta z priestoru UMMS. Dva po sebe idúce behy (odstup 3 min)
ukázali reálny nárast dát:
- `modbus_rows`: 39 304 → 39 603 (+299 sekundových vzoriek)
- `somes_long_rows`: 1232 → 1260 (presne +1 nový 15-min interval)
- `period_local`: `2026-12-17 10:45` → `2026-12-17 11:00`

Podrobný postup, mapovanie dát a otvorené otázky sú nižšie.

## Účel a rozsah

Dokázať, že `FetchEnergyDataPiece` (tento repozitár, `somes_long` adaptér) vie
čítať živé, priebežne pribúdajúce dáta z priestoru UMMS (nie len statický historický
export).

**Toto NIE JE produkčný kód ani nový piece.** Je to PoC, ktorý dokazuje živé čítanie;
mapovanie stĺpcov je teraz doplnené podľa reálneho popisu od p. Kurcza (pozri nižšie),
ale ešte nie je potvrdené priamo so Stanom/p. Kurczom na dátach — pred produkčným
nasadením treba overiť.

## Čo robí

1. `modbus_to_somes_long.py` — konvertuje denný modbus log z UMMS
   (`raw/RPI1/Modbus/ModbusDataEH<dátum>.txt`, 28 stĺpcov, sekundová perióda, bez
   hlavičky, miestny čas) na formát `somes_long` (DD-23): prevzorkovanie na 15 min,
   prepočet na UTC.

2. `run_poc.py` — opakovane (každých `--interval-s` sekúnd) stiahne **všetky doteraz
   nespracované** `ModbusDataEH*.txt` súbory z OneData (nie len najnovší — pozri
   "Zistené obmedzenie" nižšie), zlúči ich, skonvertuje a zavolá
   `FetchEnergyDataPiece.piece_function()` (`onedata_output_dir=local` — nič sa
   nezapisuje do zdieľaného priestoru). Na konci porovná počty riadkov a posledný
   timestamp medzi behmi.

## Zistené obmedzenie (opravené 17. 12. 2026)

`ModbusDataEH<dátum>.txt` je **denný** súbor — na hranici dňa (alebo z iného dôvodu
zmeny mena súboru) vznikne **nový** súbor, ktorý začína od nuly. Pôvodná verzia
`run_poc.py` brala vždy len **najnovší** súbor v adresári (`entries[-1]`) — to by na
hranici dňa stratilo dáta: napr. beh o 2:58 prečíta starý súbor do 2:58, o 3:02 už
existuje nový súbor s dátami len od 3:00 — ak sa starý súbor vôbec znova neprečíta,
2 minúty medzi 3:00 a 3:02 by chýbali.

**Oprava:** `fetch_new_modbus_files()` teraz stiahne a uchováva **všetky** súbory
novšie (podľa mena) než posledný už spracovaný, nie len jeden najnovší. `run_once()`
pri každom behu znova prečíta a zlúči (`pd.concat`) všetky doteraz známe súbory (lacné,
keďže obsah na disku sa nemení) — žiadny riadok z predchádzajúceho, už "uzavretého"
súboru sa tak nestratí. Overené testom so simulovanou hranicou dňa (starý súbor do
02:58 + nový súbor od 00:00 nasledujúceho dňa) — beh 2 správne zahrnul oba súbory.

## Mapovanie 28 stĺpcov

Podľa mailu **J. Kurcza, 11. 12. 2026 13:12**, popisujúceho RPI1 modbus log (poradie
stĺpcov presne podľa jeho textu):

| # | názov | jednotka | popis |
|---|-------|----------|-------|
| 1 | `Pine` | W | celkový výkon iných nemeraných spotrebičov |
| 2–5 | `P_RH2_L1/L2/L3`, `P_RH2` | W | rozvádzač RH2 (fázy + celkový) |
| 6–9 | `P_TC_L1/L2/L3`, `P_TC` | W | tepelné hospodárstvo (fázy + celkový) |
| 10–13 | `P_Hybrid_L1/L2/L3`, `P_Hybrid` | W | dodávka hybridnej FVE (fázy + celkový) |
| 14–17 | `P_ThinFilm_L1/L2/L3`, `P_ThinFilm` | W | dodávka tenkovrstvovej FVE (fázy + celkový) |
| 18–21 | `P_Mono_L1/L2/L3`, `P_Mono` | W | dodávka monokryštalickej FVE (fázy + celkový) |
| 22–25 | `P_Poly1/2/3`, `P_Poly` | W | polykryštalická FVE (polia + celkový) |
| 26 | `P_acu` | W | výkon akumulátorov |
| 27 | `SOC_aku` | % | stav nabitia akumulátorov |
| 28 | `T_acu` | °C | teplota akumulátorov |

Hodnoty v stiahnutom vzorovom súbore (17. 12. 2026) sedia s touto sémantikou — napr.
`SOC_aku` sa pohybuje v rozsahu 0–100 a `T_acu` v rozumnom rozsahu °C — čo mapovanie
podporuje, ale **nie je to formálne potvrdené priamym porovnaním so Stanom/p.
Kurczom**, len odvodené z rozsahu hodnôt. Potvrdiť pred produkčným použitím.

**`quantity` pole** (čo DD-23/`load_frame_from_somes_long` očakáva) je pre všetky série
nastavené na `"load_kw"` — technicky nesprávne pre `SOC_aku` (%) a `T_acu` (°C), ktoré
nie sú výkon/spotreba. Toto je zámerný kompromis len preto, aby ich `FetchEnergyDataPiece`
prijal ako "consumer load" sériu pre tento watch-only PoC — **nepoužívať tento výstup na
nič iné než dôkaz živosti dát (D-091)**.

**Otvorené:** mail p. Kurcza hovorí o priestore `UMMS/raw/PRI1/Mono` (kam mal podľa
neho smerovať cron so zasielaním logu), zatiaľ čo PoC číta z
`UMMS/raw/RPI1/Modbus` — nejasné, či ide o preklep v maili, alebo o dva rôzne/zmenené
priestory. Keďže dáta reálne pritekajú a sémanticky sedia, predpokladáme, že
`RPI1/Modbus` je správna/aktuálna cesta, ale treba to overiť so Stanom/p. Kurczom.

## Výsledok (17. 12. 2026, lokálny beh)

Dva po sebe idúce behy (odstup 3 min) ukázali reálny nárast:
- `modbus_rows`: 39 304 → 39 603 (+299 sekundových vzoriek)
- `somes_long_rows`: 1232 → 1260 (presne +1 nový 15-min interval)
- `period_local`: `2026-12-17 10:45` → `2026-12-17 11:00`

**D-091 dokázané** — SoMES/`FetchEnergyDataPiece` reálne číta živé dáta z UMMS.
(Pôvodný beh použil ešte generické `col_01..col_28` mapovanie; po doplnení reálnych
mien polí bol prepočet overený smoke testom — rovnaký počet riadkov/sérií, adaptér
prešiel bez chyby.)

Beh bol spustený **lokálne** (mimo Domina/testbedu), priamym volaním
`piece_function()` s reálnym OneData pripojením na UMMS. Repozitár bol pred testom
fast-forwardnutý na `main` = `800f181` (0.4.4) — čítanie `somes_long` vo
`FetchEnergyDataPiece` je už v `main`, nič sa v ňom neupravovalo.

## Návrh produkčnej realizácie (periodické čítanie v Domine)

Tento PoC dokazuje len **schopnosť** čítať živé dáta — nerieši, ako by to vyzeralo
ako skutočná, trvalo bežiaca produkčná integrácia. Dve veci, ktoré to nasadenie
vyžaduje a PoC ich zámerne obchádza:

**1. Kde beží opakovanie (tá "slučka").** Domino/Airflow nie je dlho bežiaci proces
vo vnútri piece-u — `FetchEnergyDataPiece` ostáva bezstavová, jednorazová funkcia aj
v produkcii. Opakovanie čítania (každých pár minút/15–30 min, pozri
`notifikacie_analyza.md`) musí zariadiť **orchestrácia okolo neho**, nie kód v ňom:
- **Vzor A (odporúčané):** celý SoMES/UC3.3 Airflow DAG má `schedule_interval` (cron),
  pri každom naplánovanom behu `FetchEnergyDataPiece` jednoducho znova prečíta
  aktuálny stav dát z UMMS — rovnaký vzor ako existujúce `daily_check.py`/
  `umms_build_reference.py` v repozitári.
  <!-- NEOVERENE: nazvy tychto skriptov vychadzaju z poznamok, nie je overene ze su
       v tomto repozitari presne pod tymito nazvami/cestami -->
- **Vzor B:** samostatný periodický job (cron/systemd timer) mimo Domina, ktorý len
  sleduje/sťahuje nové dáta do zdieľaného OneData priestoru (`reference/`), odkiaľ ich
  Domino workflow číta pri svojom (menej častom) behu.

V oboch prípadoch je moje `run_poc.py`'s `for i in range(...)` v `main()` **len
umelá náhrada** za tento scheduler, použitá výlučne na účely tohto PoC — v produkcii
by ju nahradil Airflow/cron, nie kód vo vnútri piece-u.

**2. Perzistentný stav "čo už bolo spracované".** Môj `already_fetched: set()` v
`run_poc.py` žije len v pamäti jedného behu skriptu — po skončení procesu sa stratí.
Každý naplánovaný Airflow beh je nový, nezávislý proces, takže treba stav uchovávať
mimo neho. Netreba na to hneď databázu — možnosti od najjednoduchšej:

1. **Stavový súbor v OneData** (napr. `reference/som11_ingest_state.json` s
   `{"last_file": "...", "last_timestamp": "..."}`) — piece si ho pri štarte
   prečíta, na konci prepíše. Žiadna databáza, len malý JSON vedľa výstupov —
   rozšírenie vzoru, čo už robí `manifest.json` v tomto PoC (len sa zatiaľ nikam
   neuchováva medzi behmi).
2. **Watermark odvodený z existujúceho `somes_long` výstupu (odporúčané pre tento
   rozsah):** keďže `somes_long` dataset v `reference/` už má stĺpec `datetime`,
   piece sa môže spýtať "aký je najneskorší `datetime` už zapísaný vo výstupe" a
   čítať len novšie dáta odtiaľ — žiadny extra stavový súbor, stav je odvodený
   priamo z dát. Pre hodinové súbory (RH2/Mono/ThinFilm/TC/Hybrid, pozri
   `notifikacie_analyza.md`) analogicky: čítaj len súbory s menom/časom novším než
   watermark.
3. **Skutočná databáza** (napr. Postgres tabuľka ingest_log) — opodstatnené asi len
   pri výrazne väčšom počte zdrojov alebo potrebe zložitejších dotazov (napr. "ktoré
   súbory zlyhali a treba skúsiť znova"). Pre rozsah SOM.11 (5–6 zdrojov) pôsobí ako
   zbytočná réžia navyše.

Toto je návrh na diskusiu so Stanom/Valentom, nie rozhodnutie — nerieši ho samotné
D-091 (to vyžaduje len dôkaz živosti, nie produkčnú architektúru).

## Otvorené otázky pre Stana / p. Kurcza

- Potvrdiť mapovanie 28 stĺpcov vyššie (poradie/mená/znamienkové konvencie), najmä
  `P_acu`/`SOC_aku`/`T_acu`.
- Vyjasniť `UMMS/raw/PRI1/Mono` vs. `UMMS/raw/RPI1/Modbus` (pozri "Otvorené" vyššie).
- Má zmysel túto logiku (refetch + resample + `somes_long` konverzia) zapracovať do
  existujúceho Stanovho konvertora, alebo je to duplicitná práca?
- Návrh produkčnej realizácie vyššie (vzor A/B, watermark vs. stavový súbor) — ktorý
  smer dáva pre tento projekt najväčší zmysel?

## Spustenie

```bash
# jednorazová konverzia
python modbus_to_somes_long.py --file /cesta/ModbusDataEH2026-12-17.txt --out somes_long_poc

# opakovaný beh s refetchom z OneData (token v ~/.config/onedata/umms_read_token)
# -- stiahne a zlučuje VŠETKY nové súbory pri každom behu, nie len posledný
python run_poc.py \
  --refetch-token ~/.config/onedata/umms_read_token \
  --interval-s 180 --duration-min 10

# alebo manuálne nad už stiahnutým súborom (bez refetchu, rovnaký súbor pri každom behu)
python run_poc.py --file /tmp/modbus_latest.txt --interval-s 180 --duration-min 10
```
