# BOZZA - Freeze confermativo per il test one-shot (NON approvato, NON eseguito)

Stato: bozza del 2026-10-10 preparata dall'agente di analisi. Nessuna valutazione e' stata eseguita sullo split di test TCGA ne' sullo split esterno
(GSE40279). Tutto quanto sotto e' una proposta; le voci in "Decisioni richieste all'utente" (sezione 9) vanno approvate prima di committare il freeze.
Il test one-shot parte solo dopo un freeze approvato esplicitamente e committato.

## 1. Domanda e linguaggio

Domanda: le rappresentazioni CpG apprese con supervisione funzionale sono piu' utili per modellare la metilazione di quelle solo-sequenza?
Formulazione ammessa: "i modelli addestrati a predire misure funzionali tendono a dare rappresentazioni piu' rilevanti per la metilazione".
Non ammesse: "la supervisione funzionale e' necessaria", "X batte il candidato regolatorio". L'obiettivo non e' battere Histone+DNase.
Nessuna PCA/SVD nel progetto: baseline di riferimento = Histone+DNase RAW (`regulatory_raw2492`, 2.492 tracce binarie). SVD-256 resta solo come variante
compatta congelata dietro i risultati esistenti (e' un controllo, non il riferimento).

## 2. Panel di modelli (classi proposte)

| Classe | Modello | Arm (variante primaria) | Dim. nativa | Layer / tensore | Supervisione di pretraining |
|---|---|---|---|---|---|
| sequence-derived | DeepCpG-DNA | `deepcpg_dna_locus` | 128 | attivazione "stem" del modulo DNA (checkpoint HCC, CnnL2h128), pre-testa di output | metilazione single-cell (NB: supervisionato sulla METILAZIONE) |
| sequence-derived | CpGPT-large | `cpgpt_large_locus` | 512 | embedding del DNA-sequence-encoder, large | pretraining su metilazione (esterno) |
| sequence-derived | NTv3-pre (650M) | `ntv3_pre_latent_native` | 1536 | embedding finale deconv-tower, pre-testa, citosina a 1 bp, finestra 65.536 bp | self-supervised solo sequenza |
| sequence-to-function | Sei | `sei_latent_native` (primaria); `sei_functional_native` secondaria | 15.360 (latent, pre-classificatore spline_tr 960x16); 21.907 (profili previsti) | tensore pre-classificatore, finestra 4096 bp centrata sulla citosina | profili cromatinici sperimentali |
| sequence-to-function | Enformer | `enformer_latent_native` (primaria); `enformer_functional_native` | 3072 (trunk pre-testa); 5313 (tracce previste) | bin di output da 128 bp contenente la citosina, finestra 196.608 bp | tracce di genomica funzionale |
| sequence-to-function | AlphaGenome | `alphagenome_locus` | 1536 | trunk `embedding_1bp` alla citosina, tile da 1 Mb | tracce funzionali multimodali |
| sequence-to-function | NTv3-post (650M) | `ntv3_post_latent_native` (primaria); `ntv3_post_functional_native` | 1536; 7362 | embedding finale deconv-tower pre-testa, 1 bp, finestra 65.536 bp | tracce funzionali umane (bigWig) |
| measured functional | Histone+DNase | `regulatory_raw2492` (RIFERIMENTO); `regulatory_histone_dnase` (SVD-256 congelato, controllo) | 2492 binarie; 256 | overlap binario con 1959 istoni + 533 DNase ENCODE | nessuna (annotazioni misurate, label-free) |

Note: (i) "sequence-derived" include modelli che hanno visto metilazione in pretraining (DeepCpG, CpGPT): la classe NON e' "senza metilazione", e' "input = solo sequenza".
Questo rende il contrasto piu' conservativo rispetto alla tesi, ma va dichiarato. (ii) Le dimensioni native differiscono (128 - 21.907): l'adapter appreso porta tutto a latent 256 ma
capacita'/dimensionalita' non sono matched (confondente dichiarato, non corretto).

## 3. Preprocessing

Nessuno: embedding come estratto dal checkpoint pubblicato (float16 su disco, store HDF5 canonico `/cpg_idx` + `/embedding`), senza PCA/SVD/standardizzazione/ri-addestramento
(track `native_frozen`). Unica trasformazione e' l'adapter appreso, identico per tutti gli arm. Percorsi store: `data/cache/representations/*.h5`; sha256 nei config `configs/representations/`.
Da completare al freeze: sha256 di ogni store e di ogni checkpoint registrati nel documento committato (alcuni arm, es. DeepCpG/CpGPT/AlphaGenome, non hanno sha256 nel config attuale).

## 4. Disegno fisso (identico per tutti gli arm)

Dataset TCGA array (`tcga_array_official_full.h5`), split pazienti `patient_split_seed 20260925` (validazione e test definiti dal dataset, non dalla rappresentazione), loci genome-wide seen-only
(`heldout_fraction 0`), prior da pazienti di train x loci di train, stesso modello (DeepSets + decoder residuo), stessa ottimizzazione, mask fractions 0.15/0.30/0.50/0.70/0.90, seed di training 17/42/97
(seed di maschera `seed*1000+1`). Tutti i confronti usano gli stessi pazienti/loci per costruzione (verificato: n_pairs identici fra arm a pari seed/mask).

## 5. Metriche

Primaria: MSE a mask 0.50 sui pazienti del test. Secondarie: MAE, MAS-PCC, MAC-PCC, skill vs prior (1 - MSE/MSE_prior), sweep completo delle mask fractions.

## 6. Confronti primari prespecificati (proposta)

Tutti come delta MSE appaiato (arm - riferimento) a mask 0.50, stesso seed, bootstrap incrociato paziente x blocco 1 Mb (2000 rep, seed 17, `encode_atlas/statistics.py`), IC95 riportato; nessun p-value composito tra seed.
- P1: ogni arm sequence-to-function (Sei, Enformer, AlphaGenome, NTv3-post) vs ogni arm sequence-derived di riferimento (CpGPT-large, DeepCpG-DNA).
- P2: NTv3-post vs NTv3-pre (contrasto entro la stessa famiglia/architettura: il piu' pulito per l'effetto della supervisione funzionale).
- P3: Histone+DNase raw2492 vs CpGPT-large e DeepCpG-DNA (ancora misurata).
- Descrittivo (non confermativo): ogni arm vs Histone+DNase raw2492; confronto con SVD-256.
Direzione attesa dichiarata a priori: delta < 0 (arm funzionale migliore) per P1-P3, con linguaggio "tendono a". Nessun test di classe con i modelli come repliche (classi di 1-4 modelli).
Molteplicita': i confronti P1-P3 sono ~10; riportare IC non corretti ma dichiarare il numero totale di confronti (o Holm sull'insieme P1-P3: scelta dell'utente).

## 7. Robustezza (non primaria)

(a) sweep delle mask fractions; (b) varianti `functional` (tracce previste) vs `latent` per Sei/Enformer/NTv3-post; (c) consistenza per seed (3 seed, stesso segno); (d) raw2492 vs SVD-256 per effetto della compressione;
(e) analisi con la sola classe-modello come unita' (media per modello, descrittiva); (f) leave-one-model-out sulle statistiche di classe; (g) riferimento a EWAS v3, bioval v2 e genomic-context decodability gia' disponibili (post-hoc, non nel freeze).

## 8. Stato degli esiti: discovery / validation / post-hoc / test

- Discovery: scelta delle feature ENCODE (Histone+DNase) e della rappresentazione `functional_annotations_pca` (cromosomi 1-19, chr20-22 esclusi dal fit).
- Validation (usata ora): metriche sui pazienti di validazione, TCGA genome-wide. Non e' un test confermativo: su questi dati e' possibile ogni ispezione.
- Post-hoc: AlphaGenome, Sei, Enformer, NTv3, raw2492 (aggiunti dopo i 3 arm congelati: Histone+DNase SVD-256, CpGPT-large, DeepCpG-DNA), EWAS v3, bioval v2, genomic context decodability.
- Test TCGA: mai valutato. Il freeze deve fissare panel, config, hash dei config, seed, analisi, PRIMA di leggerlo.
- GSE40279 esterno (66 soggetti): GIA' CONSUMATO one-shot dai vecchi arm (HD, CpGPT, DeepCpG, + AlphaGenome post-hoc). I nuovi arm li' richiedono un NUOVO freeze committato e andrebbero dichiarati esplorativi, perche' lo stesso split e' gia' stato visto (nessun uso per selezione del panel).

## 9. Decisioni richieste all'utente (da approvare prima del freeze)

1. Panel finale: quali modelli entrano (DeepCpG, CpGPT, NTv3-pre; Sei, Enformer, AlphaGenome, NTv3-post; Histone+DNase raw) e se aggiungerne/toglierne altri (es. MethylGPT, Evo2).
2. Variante primaria per modello: `latent` (proposta) vs `functional` per Sei/Enformer/NTv3-post; `functional` come robustezza.
3. Riferimento: raw2492 come baseline (proposto) con SVD-256 solo controllo; raw2492 richiede 3 seed completi prima del freeze (ora solo seed 17).
4. Numero di seed (3: 17/42/97) e se ogni arm deve averli tutti per essere incluso.
5. Confronti primari P1-P3 e direzione attesa; correzione per molteplicita' (nessuna/Holm); soglia di interpretazione ("tendono a" solo se IC95 esclude 0 in tutti e 3 i seed?).
6. Classificazione delle classi (in particolare se DeepCpG/CpGPT, supervisionati su metilazione, restano "sequence-derived"; se AlphaGenome conta come sequence-to-function).
7. Permesso di leggere il test TCGA una sola volta con la procedura appiattita, e commit del freeze (config hash, sha256 degli store, commit git) prima dell'esecuzione.
8. GSE40279: nuovo freeze separato come analisi esplorativa, oppure escluso.
9. Come trattare Histone+DNase SVD-256 nel testo finale (riportato come variante compatta, Fig. 4 senza raw reconstruction per policy 2026-10-07: decidere se la Fig. 4 passa a raw).
10. Dichiarazione dei confondenti (dimensionalita', scala/architettura/dati di pretraining dei modelli, supervisione su metilazione di DeepCpG/CpGPT) come limiti nel testo.

## 10. Rischi statistici noti (vedi `outputs/reconstruction_phase1_analysis/REPORT_it.md`)

Seed non indipendenti (stesso dataset e split pazienti): l'IC bootstrap copre pazienti/loci, non l'inizializzazione. Piu' varianti dello stesso modello non vanno contate come repliche.
Arm con meno di 3 seed vanno marcati. Classi con 1-4 modelli: solo statistiche descrittive.
