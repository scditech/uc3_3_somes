Import tento jeden subor: UC3.3_SOMES.json

Pieces repo: https://github.com/scditech/uc3_3_somes
Image: ghcr.io/scditech/uc3_3_somes:0.4.2-group0
28 nodov, sekvencne, 2 GiB na pod.

Lokalne cesty (ako zeleny slim beh):
  /home/shared_storage/somes/slim/load.csv
  /home/shared_storage/somes/slim/prices.csv
  /home/shared_storage/somes/scenario.yaml
  /home/shared_storage/somes/connectors
  /home/shared_storage/somes/model_registry
  /home/shared_storage/somes/measured_last_day.csv

Od 0.4.0: uzol 200 plan_day_reference_csv = /home/shared_storage/somes/slim/load.csv
(planovaci den = den po poslednom merani); connectors/grid_constraints.json musi mat
import_limit_kw aj export_limit_kw (alebo scenario.yaml), inak G19.

OneData import ostava v GitLab uc3/workflows.

Pred Create: Storage Source = Local. Meno len pismena/cisla/_.

Od 0.4.1: historia z referencneho datasetu somes_long (DD-23) – load_csv uzlov 100, 103 a
plan_day_reference_csv uzla 200 mozu ukazovat na priecinok datasetu, napr.
  onedata:///SCDI/UC3.3_SOMES/reference/UMMS_SAV_ref_v1.0
Vystupy len lokalne (OneData len citat, staci read-only token): repository secret
  onedata_output_dir = local

Od 0.4.2: uzol 209 (ExplainablePredictionPiece) odstraneny (spec W27, DD OI-08) –
28 uzlov; zavislosti shap a lime odobrate. Stare workflow s uzlom 209 treba importovat znova.
