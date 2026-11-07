# Correzioni sperimentali – "Functional genomic information distinguishes CpG locus representations"

Documento di lavoro per gli autori. Le voci sono divise in due livelli:

- **Livello A – Interventi minori**: completano o rendono coerenti analisi già esistenti. Sono a basso costo computazionale e necessari per qualsiasi submission.
- **Livello B – Esperimenti ad alto impatto**: nuove analisi che cambiano la forza delle conclusioni e il livello di rivista raggiungibile (es. *Genome Biology* / *Genome Research*).

Ogni voce indica il problema, cosa fare e perché conta. Le priorità vanno da ★ (utile) a ★★★ (indispensabile).

---

## Livello A – Interventi minori (completamento e coerenza)

### A1. Intervalli di confidenza appaiati sul test primario ★★★
- **Problema:** la Tab. 1 e la Fig. 1 riportano solo medie su 3 seed. Nel tier alto le differenze sono minime: AlphaGenome 0,01335 vs Histone+DNase 0,01336, Enformer −4,2%.
- **Da fare:**
  - Estendere al test il bootstrap appaiato su pazienti × blocchi genomici da 1 Mb, già implementato per la validation.
  - Riportare le differenze appaiate con IC 95% per tutte le coppie rilevanti, con correzione per molteplicità (Holm), dichiarando la famiglia di confronti.
  - Aggiungere le barre d'errore in Fig. 1.
- **Perché:** senza questi dati nessuna affermazione di ranking, superiorità o equivalenza è difendibile.

### A2. Uniformare il baseline misurato su raw2492 in tutte le figure ★★★
- **Problema:** le Fig. 3, 4 e 6 usano Histone+DNase-SVD256 (legacy), mentre l'analisi primaria usa il raw2492. Nel testo si citano valori raw2492 per l'EWAS (0,696) che non compaiono in figura.
- **Da fare:** rieseguire FANTOM5, Micro-C, replication timing, EWAS (13 task) e genomic context con il raw2492. Il SVD-256 può restare solo come braccio aggiuntivo di ablazione.
- **Perché:** al momento il lettore confronta due atlanti diversi tra analisi primaria e analisi biologiche.

### A3. Coorte esterna GSE40279 con tutti gli 8 bracci ★★★
- **Problema:** la coorte esterna copre solo AlphaGenome, CpGPT-large e DeepCpG-DNA.
- **Da fare:**
  - Aggiungere Enformer, Sei, NTv3-pre, NTv3-post e raw2492 con lo stesso protocollo (split 524/66/66), riportando gli IC.
  - Verificare e documentare il matching dei loci e le esclusioni.
- **Perché:** il costo è basso (gli embedding sono già estratti) e permette di parlare di replicazione del ranking, non solo di transfer parziale.

### A4. Spiegare le anomalie della coorte esterna ★★
- **Problema:**
  - L'MSE su GSE40279 (~0,0013) è circa 10 volte più basso che su TCGA (~0,013).
  - La curva non è monotona rispetto al masking: l'errore al 70% è più basso che al 30–50%, e al 90% resta sotto il 30%.
- **Da fare:**
  - Riportare la varianza dei beta per coorte e un MSE normalizzato (es. MSE / varianza, o R²).
  - Controllare se le maschere ai diversi livelli sono annidate e se la selezione del checkpoint al 50% induce l'artefatto.
- **Perché:** un revisore lo segnalerà come possibile bug.

### A5. Completare le analisi latent vs output con 3 seed ★★
- **Problema:** i bracci "output" hanno solo 1–2 seed e sono valutati in validation.
- **Da fare:** portare a 3 seed tutti i bracci output (Enformer, AlphaGenome, NTv3-post e, se possibile, Sei) e valutarli sul test con IC.
- **Perché:** è uno dei risultati più originali del paper, ma oggi è aneddotico.

### A6. Uniformare la copertura dei bracci nelle analisi biologiche ★★
- **Problema:** alcune analisi includono bracci aggiunti post-hoc, fuori dalla "famiglia inferenziale originale a 3 bracci".
- **Da fare:**
  - Rieseguire tutte le analisi biologiche sugli stessi 8 (+1) bracci con lo stesso protocollo.
  - Definire a priori la famiglia di test e applicare un'unica correzione.
  - Dichiarare nei Metodi la cronologia dell'aggiunta dei bracci.
- **Perché:** riduce l'impressione di un'analisi costruita a posteriori.

### A7. Riproducibilità dell'estrazione degli embedding ★★
- **Da fare:**
  - Documentare per ogni modello checkpoint, layer o tensore estratto, finestra di sequenza, orientamento (forward/RC), pooling e posizione del CpG nella finestra.
  - Per Sei, motivare l'attivazione non canonica a 15.360 dimensioni e testare l'estrazione canonica e quella con media forward/reverse-complement.
- **Perché:** il ranking potrebbe dipendere da queste scelte. Il caso di Sei va verificato.

### A8. Seed come sensitività: riportare la variabilità ★
- **Da fare:** riportare la deviazione standard tra seed per ogni braccio in Tab. 1, oltre alla media.

### A9. Controllo del leakage dai target di training ★★
- **Da fare:**
  - Verificare e dichiarare se tra i target di Enformer, Sei, AlphaGenome o NTv3-post compaiono tracce di metilazione (WGBS, RRBS) o derivati.
  - Verificare se i biosample ENCODE dell'atlante includono linee tumorali o tessuti sovrapposti alle coorti TCGA. In caso positivo, eseguire un'analisi di sensitività escludendoli.
- **Perché:** se un modello ha visto metilazione nel training, la tesi della "supervisione funzionale" diventa ambigua.

### A10. Metriche complementari all'MSE ★
- **Da fare:**
  - Riportare MAE e correlazione per-campione e per-locus.
  - Stratificare l'errore per contesto (isola, shore, open sea), per variabilità del locus e per tipo tumorale TCGA.
- **Perché:** mostra dove le rappresentazioni funzionali fanno la differenza, ad esempio sui loci variabili rispetto a quelli costitutivamente metilati.

---

## Livello B – Esperimenti che alzano di netto il livello del paper

### B1. Baseline per-locus apprendibile e baseline banali ★★★
- **Problema:** l'universo dei CpG è fisso. Il riferimento naturale è quindi un embedding per-locus libero (una lookup table addestrata), che potrebbe pareggiare o battere tutti i bracci congelati. Non c'è inoltre un pavimento interpretabile.
- **Da fare:**
  1. Embedding apprendibile per locus, con la stessa dimensione interna e lo stesso training.
  2. Predittore "media per locus" (η_ℓ da solo, senza residuo paziente-specifico).
  3. Annotazioni one-hot: isola CpG, regione genica, distanza dal TSS, contenuto GC.
  4. Embedding k-mer o di sola composizione di sequenza.
  5. Un metodo di imputazione standard della metilazione (es. KNN/methyLImp o equivalente).
- **Chiarire:** se η_ℓ è già un parametro libero per locus. In quel caso l'embedding informa solo il residuo, e va detto nei Metodi.
- **Perché:** dà un'ancora assoluta all'interpretazione del guadagno tra 0,0193 e 0,0128, e anticipa la prima obiezione di qualsiasi revisore.

### B2. Controlli di capacità e dimensionalità ★★★
- **Problema:** la dimensionalità va da 128 (DeepCpG) a 15.360 (Sei), e gli adapter hanno capacità diverse. I bracci peggiori sono anche tra i più piccoli.
- **Da fare:**
  1. Proiettare tutti gli embedding a una dimensione comune (es. 128, 512, 1.536) con proiezione casuale fissa e con PCA fittata solo sui loci di training, e rieseguire il benchmark.
  2. Baseline di vettori gaussiani casuali per ogni dimensionalità usata, per misurare il contributo della sola capacità dell'adapter.
  3. Adapter con lo stesso numero di parametri per tutti i bracci.
  4. Riportare il ranking in funzione della dimensione (curva MSE vs d).
- **Perché:** se il ranking regge a parità di capacità, l'argomento "conta il contenuto, non la dimensione" diventa solido.

### B3. Generalizzazione a CpG non visti (locus held-out) ★★★
- **Problema:** il paper dimostra la generalizzazione a nuovi pazienti, non a nuovi loci. Per un lavoro sulle rappresentazioni dei loci, questo è il test più rilevante.
- **Da fare:**
  1. Split per cromosoma o per blocchi genomici: addestrare su un sottoinsieme di loci e valutare su loci mai visti né come input né come target.
  2. Scenario pratico: addestrare sui siti del 450K e imputare i siti specifici dell'EPIC/EPICv2 (o di WGBS), dove esistono dati.
  3. In questo setting la baseline apprendibile di B1 non è applicabile, il che mette in luce il vantaggio delle rappresentazioni congelate.
- **Perché:** è l'esperimento che più di ogni altro trasforma il paper da benchmark a contributo metodologico con utilità pratica.

### B4. Ablazione controllata dell'obiettivo di training ★★
- **Problema:** il contrasto NTv3 pre/post confonde target funzionali, durata del training, mix di specie e obiettivi supplementari.
- **Da fare (in ordine di costo):**
  1. **Probe funzionali su NTv3-pre:** addestrare una testa leggera sui target funzionali sopra NTv3-pre congelato e confrontare.
  2. **Fine-tuning controllato:** partire da NTv3-pre (o da un modello più piccolo) e continuare il training (a) su target funzionali, (b) sul solo obiettivo di sequenza, (c) su target funzionali permutati o shufflati. Usare lo stesso numero di step e gli stessi dati di sequenza.
  3. **Sottoinsiemi di target:** fine-tuning solo su istoni, solo su DNase o solo su TF, per collegarlo all'ablazione dell'atlante (Fig. 2).
- **Perché:** è l'unico modo per passare da "associato a" a "causato da" la supervisione funzionale. Questo eleverebbe il paper verso riviste di primo livello.

### B5. Latent vs output a capacità controllata ★★
- **Problema:** il risultato "il latente è migliore dell'output predetto" è confuso da dimensionalità, risoluzione e trasformazioni della testa.
- **Da fare:**
  - Proiettare latenti e output alla stessa dimensione.
  - Usare sottoinsiemi di output abbinati per assay.
  - Fare un probing layer-by-layer del modello (MSE vs profondità del layer).
- **Perché:** trasforma un'osservazione aneddotica in un risultato meccanicistico sull'informazione persa nel collo di bottiglia di output.

### B6. Analisi della complementarità tra rappresentazioni ★★
- **Da fare:**
  - Concatenare l'atlante raw2492 con il miglior latente (Enformer), e il latente funzionale con CpGPT.
  - Misurare il guadagno incrementale.
  - Analizzare la similarità tra spazi (CKA o RSA) tra i bracci.
- **Perché:** risponde alla domanda pratica "cosa conviene usare" e chiarisce se le rappresentazioni funzionali e quelle basate sulla metilazione codificano informazione ridondante o complementare.

### B7. Valutazione cross-tessuto e tessuto-specifica ★★
- **Problema:** TCGA mescola 33 tipi tumorali. L'atlante e i modelli funzionali aggregano informazione su molti biosample.
- **Da fare:**
  - Stratificare l'MSE per tipo tumorale.
  - Testare un atlante tessuto-specifico, costruito solo da biosample ENCODE del tessuto corrispondente, rispetto a quello globale.
  - Training su alcuni tipi tumorali con test su altri (leave-cancer-type-out).
- **Perché:** collega la tesi a un meccanismo biologico plausibile (lo stato regolatorio tessuto-specifico) e mostra la robustezza del ranking.

### B8. Task a valle con utilità applicativa ★
- **Da fare:** almeno un task applicativo con i profili imputati, in cui la qualità della rappresentazione si traduca in un beneficio misurabile. Esempi: accuratezza di un orologio epigenetico (rilevante su GSE40279, coorte di età) con il 50–90% dei CpG mancanti, oppure classificazione del tipo tumorale da profili parziali.
- **Perché:** sposta il contributo da "MSE più basso" a "risultati downstream migliori", argomento che pesa molto per gli editor.

---

## Priorità consigliata

| Ordine | Voci | Effetto |
|---|---|---|
| 1 | A1, A2, A3, A9 | Rende il paper inviabile e difendibile |
| 2 | B1, B2 | Neutralizza le due obiezioni più prevedibili dei revisori |
| 3 | B3 | Salto di livello: utilità pratica e vera tesi sulle rappresentazioni |
| 4 | A4–A8, A10 | Robustezza e riproducibilità |
| 5 | B4–B8 | Da benchmark a contributo meccanicistico; abilita target di primo livello |

**Target indicativo:**
- Con solo il livello A: *Bioinformatics*, *NAR Genomics and Bioinformatics*, *PLOS Computational Biology*.
- Con A + B1–B3: *Genome Biology*, *Genome Research*.
- Con anche B4 (e B8): realistico tentare riviste di primo livello.