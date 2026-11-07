# Coorte esterna GSE90496: protocollo pre-specificato (scritto il 23/10/2026, prima di qualsiasi addestramento o risultato)

> Documento interno. Fissa le regole **prima** di vedere dati di validazione o di test. Ogni modifica successiva va datata qui sotto, con motivazione, e dichiarata nel paper.
> Codice (repo del paper `scripts/hal/`, copiati in `scripts/hal/` del benchmark su hal): `prepare_gse90496.py` (matrice), `external_cohort_prepare.py --cohort gse90496` (split e protocolli), `external_cohort_configs.py --cohort gse90496` (config e coda), `external_transfer_probe.py --cohort gse90496` (zero-shot).
> Scelta della coorte: ricerca del 23/10 (varianza media per CpG 0,0163 contro 0,0236 di TCGA e 0,00086 di GSE55763, sulle prime 2.000 sonde); la scelta è stata fatta solo su questa misura e su criteri di disegno, senza alcun risultato di modello.

## 1. Obiettivo
Replicare su una coorte indipendente il risultato principale del test TCGA: gli embedding sequence-to-function (S2F) e le annotazioni ENCODE misurate riducono l'errore di imputazione rispetto alle rappresentazioni di sola sequenza (ramo DNA di CpGPT, DeepCpG, NTv3-pre). Risponde alla lacuna n. 1 di `NC_READINESS.md`.

## 2. Dati
- **GSE90496** (Capper et al., Nature 2018), set di riferimento del classificatore dei tumori del SNC: 2.801 campioni, Illumina 450K, 91 classi di metilazione (82 tumorali, 9 di controllo), tessuto congelato o FFPE. Matrice beta normalizzata dagli autori (`GSE90496_beta.txt.gz`), p-value di rilevamento > 0,01 → NaN.
- **Unità**: il campione GEO. Assunzione dichiarata: un campione per caso, come indicato dagli autori per il set di riferimento; GEO non riporta identificativi di paziente.
- **Indipendenza**: nessun campione TCGA/TARGET (TARGET non contiene tumori del SNC; TCGA è usato da Capper solo come riferimento esterno). Possibile presenza nel corpus di CpGPT non verificabile: se presente, favorisce CpGPT (confronto conservativo).
- **Universo dei loci**: loci dei 408.399 del benchmark trovati alla stessa (chr, pos) e finiti in ≥ 90% dei campioni di **train** (solo train). NaN conservati; nessuna imputazione.

## 3. Split
80/10/10 per campione, **stratificato per classe di metilazione**, seed 20260925, stessa funzione `stratified_split` usata per GSE40279/GSE55763. Atteso: circa 2.241 train, 280 validazione, 280 test.

## 4. Pannello e addestramento
- 8 rappresentazioni, stessi store e hash del test TCGA: Enformer, Sei, AlphaGenome, NTv3-post, ENCODE chromatin, CpGPT, DeepCpG, NTv3-pre.
- Config = `resolved_config.yaml` del run TCGA congelato dello stesso arm e seed; cambiano solo i campi del dataset (verificato da `check`). Stessa rete, 120 epoche, batch 8, maschere 0,15–0,90, regola di scelta del checkpoint (MSE di validazione a 0,50).
- **Seed**: 17 per primo per tutti gli 8 arm, poi 42 e 97 (coda sequenziale unica, un run alla volta sotto il lock GPU, `nice -n 10`).
- Controlli (costante, casuale, lookup, PCA-128): non in questa fase.

## 5. Criterio di informatività (gate, fissato ora)
La coorte è considerata informativa se la MSE della media per CpG sui campioni di **validazione** (`validation_prior_mse` all'epoca 0) è almeno **un terzo** di quella di TCGA (≥ 0,0079). Se non lo è, la coorte si riporta come non informativa, come GSE55763, e non si interpretano i contrasti.

## 6. Analisi pre-specificate
- **Primaria**: MSE a maschera 0,50 sul test, valutato una sola volta.
- **Contrasti**: gli stessi 11 del test TCGA (P1: ciascuno dei 4 S2F contro CpGPT e DeepCpG; P2: NTv3-post contro NTv3-pre; P3: ENCODE contro CpGPT e DeepCpG); differenza relativa di MSE, bootstrap appaiato campioni × blocchi genomici da 1 Mb, 2.000 repliche, per seed e sulla media dei seed; Holm come sensibilità.
- **Replicazione** (regola come in TCGA):
  - (a) replicazione di classe se almeno **7 degli 8** contrasti P1 hanno IC al 95% che esclude zero nella direzione attesa in tutti e tre i seed;
  - (b) la skill media dei quattro S2F supera quella delle tre rappresentazioni di sola sequenza in ogni seed;
  - P2 e P3 riportati separatamente; 4–6 contrasti P1 su 8 = replicazione parziale; meno di 4 = non replicato. Tutti gli esiti si riportano.
- **Descrittive**: anatomia dell'errore (calibrazione, correlazione intra-CpG, skill per decile di variabilità) e skill per famiglia di classi di metilazione.
- **Esplorativa**: trasferimento zero-shot dei checkpoint TCGA (media per CpG ricalcolata sul train esterno), solo validazione.

## 7. Disciplina del test
Config di sola validazione. Il test si sblocca solo dopo: (1) completamento dei 24 run, (2) manifest di freeze con sha256 di checkpoint, config, split, prior, store e dati, (3) politica di autorizzazione `external_gse90496_v1` nel codice del benchmark (modulo analogo a `experiments/test_confirmation_v2.py` + dispatch in `eval_layout.py`), (4) una sola valutazione per checkpoint.

## 8. Registro delle modifiche
- 23/10/2026: versione iniziale.
- 23/10/2026, 11:30 (fatti della preparazione, nessuna regola cambiata): la matrice pubblicata da Capper contiene 428.799 sonde (già filtrate dagli autori), nessun valore con p di rilevamento > 0,01; universo tenuto **380.987** loci su 408.399 (27.403 assenti o con copertura < 90% nel train, 9 non sull'array). Split 2.241 / 280 / 280, 91 strati (minimo 8); FFPE/congelati 194/86 in validazione e test.
- **Gate superato**: MSE della media per CpG sulla validazione **0,0191** (TCGA 0,0236; soglia 0,0079); FFPE 0,0187, congelati 0,0200. Varianza per CpG nel train: mediana 0,0130, decili 10/90 0,0005/0,0484.
- 23/10/2026, 11:34: coda dei 24 run avviata su hal (`outputs/external_gse90496_v1/run_queue.sh`, log in `queue.log` e `logs/`), seed 17 per primo.

## 9. Emendamento 1 (23/10/2026, ~13:00, PRIMA di qualsiasi lettura del test) — decisione dell'utente
**Motivo.** Costo: 24 run riaddestrati richiederebbero circa 3 giorni di GPU su hal. Lo zero-shot è la forma classica di validazione esterna (modelli congelati, coorte mai vista) e usa i checkpoint TCGA già congelati e pre-specificati.
**Trasparenza.** I risultati zero-shot sulla **validazione** (5 rappresentazioni su 8, seed 17) erano già stati visti al momento della decisione: AlphaGenome 0,208, Enformer 0,205, ENCODE 0,195, CpGPT 0,179, DeepCpG 0,128. Per questo l'analisi primaria usa il **test**, mai letto.

**Analisi primaria (sostituisce la sez. 6 per la parte confermativa).**
- Checkpoint: i 24 `best.pt` del test TCGA congelato (8 rappresentazioni × seed 17/42/97, `configs/experiments/test_confirmation_v2/freeze_manifest.yaml`), nessun riaddestramento, nessuna selezione su GSE90496.
- Configurazione: `resolved_config.yaml` del run TCGA; cambiano solo il blocco `dataset` e il protocollo dei loci (GSE90496). Media per CpG (prior) = media sui 2.241 campioni di **train** di GSE90496 (`prior_logit.npy` prodotto dal run `regulatory_raw2492__seed17`, dipende solo dal protocollo).
- Dati: i 280 campioni di **test** di GSE90496, valutati **una sola volta** per checkpoint, maschere 0,15–0,90 con i pannelli fissi del motore; predizioni salvate.
- Metrica primaria: MSE a maschera 0,50.
- Contrasti: gli stessi 11 (P1: AlphaGenome, Enformer, NTv3-post, Sei contro CpGPT e DeepCpG; P2: NTv3-post contro NTv3-pre; P3: ENCODE contro CpGPT e DeepCpG), differenza relativa di MSE, bootstrap incrociato campioni × blocchi da 1 Mb (`encode_atlas.statistics.paired_bootstrap`, 2.000 repliche, seed 17), per ciascun seed e sulle predizioni mediate sui seed; Holm sugli 11 come sensibilità.
- **Regola di replicazione** (invariata): (a) ≥ 7 degli 8 contrasti P1 con IC al 95% che esclude zero nella direzione attesa in tutti e tre i seed; (b) skill media dei 4 S2F > skill media delle 3 rappresentazioni di sola sequenza in ogni seed. 4–6 su 8 = parziale; < 4 = non replicato. P2 e P3 riportati separatamente.
- Descrittive: skill per decile di variabilità (train GSE90496), calibrazione e correlazione intra-CpG, skill per FFPE/congelato.

**Analisi secondaria.** I run riaddestrati si limitano al **seed 17** (8 run; seed 42/97 tolti dalla coda, elenco completo in `queue_full_24runs.txt`). Valutazione sul test una sola volta dopo il loro completamento; riportati come replica del disegno, descrittivi (un seed).

**Autorizzazione del test.** Politica `external_gse90496_zeroshot_v1`: manifest con sha256 dei 24 `best.pt` (uguali al freeze TCGA), delle 24 config di valutazione, di matrice, protocollo pazienti e loci, prior, codice coinvolto e di questo protocollo; stato `final` e `test_set_authorized: true`. Il controllo di git pulito delle politiche precedenti non è applicabile (il repo del benchmark ha modifiche non committate): sostituito dagli sha256 dei file di codice usati.

- 23/10/2026, 13:05: primo freeze dello zero-shot scartato **senza alcuna lettura del test**: il motore ha rifiutato le config al controllo `enforce_patient_view` (campo `require_patient_view: test` non ammesso), prima dell'autorizzazione e di qualsiasi accesso ai dati. Cartella spostata in `zeroshot_test_attempt1_rejected_config/`; config corrette (campo rimosso, nient'altro cambiato) e nuovo freeze.
