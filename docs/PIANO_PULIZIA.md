# Prompt per la pulizia del progetto HLT

Copia il testo da **Incarico** fino alla fine e invialo a Codex dalla root del progetto.

## Incarico

Esegui la pulizia di consegna sul branch `cleaning-branch`, in un unico intervento. Applica le modifiche, verifica il risultato, crea un solo commit di pulizia e pubblicalo su `origin/cleaning-branch`. Il merge su `main` resta al gruppo. Limita la pulizia ai percorsi e agli interventi elencati sotto.

Il report finale è stato scritto e costituisce il riferimento per la descrizione del progetto, gli esperimenti, i risultati e le conclusioni. Rimuovi dalla repository le copie dei dati dei risultati, i grafici intermedi e i resoconti che ripetono questi contenuti. Conserva gli approfondimenti tecnici utili a capire l’implementazione e a riprodurre gli esperimenti, anche quando includono piccoli esempi numerici o verifiche. La presenza di numeri in una nota tecnica, da sola, non ne giustifica la rimozione.

Le directory locali `data/`, `features/`, `results/` e `checkpoints/` contengono anche input necessari alla pipeline e alla demo. Escludile dalla consegna Git e mantieni disponibili le copie locali e le istruzioni per recuperarle. La pulizia deve preservare il funzionamento del codice con i suoi dati esterni e il funzionamento dei test sintetici in un clone privo di artefatti sperimentali.

### 1. Verifica il punto di partenza e individua il report

- Il piano è stato preparato sul commit `da99902`. Controlla `git status --short --branch`, `git diff`, `git diff --cached` e `git ls-files`. Lavora su `cleaning-branch`. Riesamina i candidati se il branch è avanzato o i file hanno contenuti nuovi. Conserva e segnala eventuali dipendenze aggiuntive effettive.
- Individua il report finale, il poster e i relativi sorgenti e asset. Nel checkout esaminato i quattro Markdown sotto `docs/report/` sono vuoti. Sul branch locale `r1-probing-report` sono invece presenti contenuti di probing, il poster A1, sorgenti Typst, bibliografia e SVG. Puoi controllarli con `git diff --name-status HEAD r1-probing-report -- docs/report docs/results/figures/ws1`, se il riferimento è disponibile. Registra i percorsi effettivi del materiale finale. Riporta nel resoconto se il report completo deve ancora essere integrato dal progetto condiviso o da un altro branch. Usa riferimenti verificati per aggiornare i collegamenti.
- Cerca i consumatori dei candidati con `git grep`, includendo notebook, Markdown, sorgenti del report e configurazioni. Controlla anche i percorsi costruiti a runtime in `scripts/`, `src/` e `app/`. Distingui input letti dal codice, output rigenerabili, citazioni testuali e immagini richieste dal report. Escludi questo piano dalla ricerca.
- Nel checkout esaminato erano già modificati `docs/results/figures/ws3/delta_cog.png` e `docs/results/figures/ws3/selectivity_pairs.png`. La loro rimozione dall’indice è prevista, ma deve preservare i byte locali correnti. Conserva anche gli altri lavori locali. Usa staging per percorso. Evita `git clean`, ripristini globali, riscritture della cronologia e push forzati.

### 2. Aggiungi queste regole al `.gitignore` della root

Aggiungi solo le righe mancanti. I percorsi sono relativi alla root.

```gitignore
/.cache/huggingface/
/.pytest_cache/
/.ruff_cache/
/.vscode/settings.json
/scratch/
/interpretazione_risultati/analisi_risultati_con_referenze.md
/docs/results/figures/
/docs/results/ws1_probing.md
/docs/results/ws2_compression.md
/docs/results/ws3_crossling.md
/docs/results/ws4_lens.md
```

Mantieni anche le regole esistenti, comprese `/data/`, `/features/`, `/results/` e `/checkpoints/`. Verifica con `git ls-files` se qualche loro contenuto è già tracciato e, in quel caso, toglilo dall’indice conservandolo sul disco. Nel commit esaminato queste quattro directory non contengono file tracciati.

Usa le regole specifiche per i quattro resoconti. `docs/results/ws3_italian_notes.md` deve restare tracciabile. Anche `interpretazione_risultati/analisi_jacobian_lens.md` deve restare tracciabile. PDF finali, sorgenti Typst e LaTeX, bibliografie e immagini necessarie a compilare i materiali di consegna devono poter essere versionati.

### 3. Togli dal branch questi file mantenendoli sul disco

Usa `git rm --cached -- <percorso>` per i file ancora tracciati e `git rm -r --cached -- <directory>` per le directory elencate. Esegui prima gli interventi di preservazione e aggiornamento dei riferimenti descritti al punto 5. Per i file con modifiche locali, controlla il diff e conserva una copia locale prima di intervenire sull’indice.

| Percorso | Motivo e contenuti da preservare |
| --- | --- |
| `.vscode/settings.json` | Preferenze dell’estensione Python di VS Code per Conda. |
| `scratch/append_sections_nb.py` | Script una tantum che riscrive sezioni del notebook di overlay. |
| `scratch/update_nb_layers.py` | Script che modifica celle dello stesso notebook. |
| `scratch/build_run_lenses_nb.py` | Generatore di un notebook già tracciato, con un percorso assoluto personale. |
| `interpretazione_risultati/analisi_risultati_con_referenze.md` | Resoconto generale di risultati e interpretazioni ora trattati nel report. Salva eventuali dettagli tecnici esclusivi secondo il punto 5. |
| `docs/results/ws1_probing.md` | Resoconto intermedio di probing. Conserva comandi, filtri delle configurazioni e dettagli di riproducibilità che mancano nella documentazione tecnica. |
| `docs/results/ws2_compression.md` | Resoconto della compressione con tabelle e commenti ai risultati. Lo script 21 può continuare a rigenerarlo localmente. |
| `docs/results/ws3_crossling.md` | Resoconto dei risultati EN/IT. Conserva i dettagli tecnici sui seed, sui campioni e sulla rigenerazione dei riepiloghi. |
| `docs/results/ws4_lens.md` | Resoconto delle lenses con tabelle e interpretazioni ora presenti nel report. Conserva eventuali istruzioni di riproducibilità esclusive. |
| `docs/results/figures/` | Tutte le copie di grafici sperimentali sotto questa directory, in qualunque formato. Trasferisci prima gli asset realmente usati da report e poster secondo il punto 5. |

La rimozione di `docs/results/figures/` comprende le copie in `ws1/`, `ws3/` e `ws4/`, inclusi i quattro HTML Plotly, i PNG, `p5_gpt2_upos_next.png` ed eventuali SVG aggiunti successivamente. Gli artefatti necessari a compilare report e poster vanno salvati nel percorso di consegna prima di togliere queste copie dall’indice.

### 4. Elimina dal branch e dal working tree i seguenti residui

Usa `git rm -- <percorso>` sui soli candidati che superano il controllo indicato.

- `src/ws2_compression/.gitkeep`. Il package contiene già `__init__.py`, moduli CKA e documentazione.
- `docs/report/ws2_compression.md`, `docs/report/ws3_crossling.md`, `docs/report/ws4_lens.md`. Eliminali se sono ancora file di zero byte, privi di modifiche locali e senza un ruolo nell’assemblaggio del report. Se contengono sezioni del report o materiale ancora utile alla consegna, conservali.

Proteggi `docs/report/ws1_probing.md` e i sorgenti del report presenti su altri branch. In `r1-probing-report` quel file contiene testo, mentre nel checkout esaminato è vuoto. La verifica del contenuto corrente e della sua provenienza precede qualsiasi rimozione.

### 5. Conserva gli approfondimenti e correggi i riferimenti

#### Documentazione tecnica

Mantieni i seguenti percorsi e i loro contenuti tecnici.

| Percorso | Utilità |
| --- | --- |
| `docs/CONTRACTS.md` | Formati, allineamento, firme pubbliche, convenzioni e definizioni delle metriche. |
| `docs/EXTRACTION.md` | Preparazione dei dati ed estrazione delle rappresentazioni. |
| `docs/REMOTE_FEATURES.md` | Accesso alle features remote, revisioni e recupero dei dati. |
| `docs/results/ws3_italian_notes.md` | Multiword tokens, elisioni, clitici, comportamento dei tokenizer e verifiche dell’allineamento. |
| `interpretazione_risultati/analisi_jacobian_lens.md` | Confronto fra implementazione e paper, gestione della normalizzazione finale, Jacobiano medio e diagnosi matematica dei checkpoint. |
| `src/ws1_probing/BASELINES.md` e `src/ws1_probing/EVIDENCE.md` | Configurazioni, provenienza, controlli, limiti delle misure e confronto tecnico con la letteratura. |
| `src/ws2_compression/BASELINES.md` e `src/ws2_compression/EVIDENCE.md` | Provenienza CKA, mapping dei layer, controlli di correttezza, iperparametri e limiti del confronto. |
| `app/PAGES.md` | Struttura della demo e responsabilità di pagine e helper. |
| `tests/TESTING_SCRIPTS.md` | Comandi per eseguire suite e benchmark manuali. |

Nei file misti conserva spiegazioni dell’implementazione, formule, verifiche e riferimenti bibliografici pertinenti. Riduci solo passaggi che duplicano la narrazione generale del report, come i suggerimenti per presentare i risultati. Mantieni hash, seed, configurazioni, identificativi dei dati e piccoli esempi numerici necessari a documentare una verifica. Limita la revisione alle parti coinvolte nella pulizia.

Prima di rimuovere i quattro resoconti, verifica che i loro dettagli tecnici esclusivi siano già coperti dai file sopra. Se mancano comandi o prerequisiti necessari, aggiungili alla documentazione tecnica pertinente. Per le istruzioni comuni di riproducibilità e recupero dei dati della demo usa `README.md`. Evita di ricreare un altro resoconto dei risultati.

#### Asset di report e poster

Conserva i PDF finali e i sorgenti con le rispettive dipendenze. Se report o poster usano immagini dentro `docs/results/figures/`, salva solo quelle immagini in `docs/report/images/`, mantenendo le sottodirectory per workstream e i nomi dei file. Aggiorna i percorsi nei sorgenti e versiona le copie sotto `docs/report/images/`. Gli originali sperimentali possono restare locali e ignorati. Mantieni il formato richiesto dai sorgenti esistenti, comprese eventuali versioni SVG.

Controlla anche i riferimenti ai percorsi `probing/images/` e ai sorgenti presenti in `docs/report/probing_typ_files/` o in altre directory effettive del report. Se i materiali completi sono sul progetto condiviso o su un altro branch, segnala i percorsi ancora da integrare e preserva le copie locali degli asset.

#### Collegamenti e spiegazioni nella demo

Aggiorna i seguenti file per eliminare i riferimenti ai resoconti rimossi e indicare il report finale o la nota tecnica pertinente.

- `app/tabs/ui.py`. Il campo `source` dei sei elementi di `FINDINGS` rimanda ai quattro Markdown da rimuovere. Aggiorna questi riferimenti e il commento che li descrive.
- `app/pages/05_Linear_vs_MLP.py`. Aggiorna la caption che cita le sezioni 5–6 di `docs/results/ws1_probing.md`.
- `app/PAGES.md`. Aggiorna la frase che descrive le fonti dei risultati come file sotto `docs/results/`.
- `src/ws1_probing/BASELINES.md`, `src/ws1_probing/EVIDENCE.md`, `src/ws2_compression/BASELINES.md`, `src/ws2_compression/EVIDENCE.md`. Correggi i collegamenti ai resoconti tolti dal branch. Quando un percorso identifica un output ancora generabile, descrivilo come artefatto locale e riportalo in codice.
- `docs/TODO.md`. Aggiorna le sole indicazioni che presentano i quattro resoconti come documenti ancora distribuiti. Mantieni i riferimenti organizzativi già usati da `AGENTS.md`, `README.md` e `app/PAGES.md`.
- `README.md`. Indica il percorso verificato del report e spiega come ottenere i dati esterni prima di avviare la demo. Conserva le istruzioni di setup e lancio.

I riferimenti testuali alle fonti vanno corretti senza cambiare calcoli o risultati mostrati. Cerca anche gli altri riferimenti effettivi ai candidati rimossi. Se il report completo manca dal branch, cita dove possibile una nota tecnica disponibile e segnala il materiale da integrare. Evita link a file assenti.

Gli script che rigenerano i materiali devono continuare a funzionare. In particolare, `scripts/21_compression_report.py` scrive `docs/results/ws2_compression.md` e `scripts/40_crossling_report.py` copia figure in `docs/results/figures/ws3/`. Quegli output saranno ignorati da Git. Conserva le directory create con `mkdir` dagli script e le convenzioni di percorso esistenti.

#### Risultati salvati nei notebook

Rimuovi gli output delle celle di codice e imposta `execution_count` a `null` nei cinque notebook distribuiti, mantenendo codice, ordine delle celle e spiegazioni tecniche.

- `notebooks/matteo_jacobian_lens.ipynb`
- `notebooks/matteo_logit_lens.ipynb`
- `notebooks/matteo_overlay_curves.ipynb`
- `notebooks/matteo_run_lenses.ipynb`
- `notebooks/matteo_upos_bridge.ipynb`

Rimuovi anche gli eventuali stati dei widget salvati associati agli output. Usa una trasformazione del JSON che preservi gli altri campi e verifica che i notebook restino validi. Conserva gli allegati effettivamente usati nelle celle Markdown. Nel diff devono comparire solo la rimozione dei risultati salvati e i metadati associati.

### 6. Mantieni il codice e il recupero dei dati funzionanti

- Conserva `app/`, `.streamlit/config.toml`, `configs/`, `scripts/`, i moduli in `src/`, i test, i cinque notebook in `notebooks/`, i requisiti Python, la configurazione pytest/Ruff e `.github/`. Includi gli script di trasferimento dati e i test richiamati manualmente, come `tests/tests_probing_fit_benchmark.py`.
- Conserva `README.md`, `AGENTS.md`, `PROPOSAL.md`, `docs/TODO.md` e `docs/report/template/`, compresi `.tex`, `.sty` e `.bib`. Il proposal contiene specifiche e formule richiamate dai moduli tecnici.
- Verifica e documenta nel README i comandi esistenti di recupero dei dati della demo. Includi `scripts/14_pull_probing_results.py`, `scripts/15_pull_ws4_lens.py`, il recupero del Parquet CKA e la rigenerazione con `scripts/11_summarize_probing.py` e `scripts/40_crossling_report.py`. Controlla repository, revisioni e flag effettivi, consultando anche `src/ws2_compression/BASELINES.md`. Riporta il requisito di accesso ai dataset privati Hugging Face.
- I dati sperimentali possono essere recuperati da storage esterno o rigenerati. Una loro copia versionata dentro `docs/` deve essere rimossa o, se indispensabile al report come immagine, trasferita secondo il punto 5. Una copia locale richiesta in input da demo o script deve restare disponibile. Mantieni i test sintetici autonomi.

### 7. Verifica il contenuto che arriverà su GitHub e pubblica il branch

1. Controlla `git diff --cached --name-status` e `git diff --cached --check`. Confronta la lista con i percorsi del piano. Verifica con `git check-ignore -v` i file locali ora ignorati e con `git ls-files` che siano usciti dall’indice. Controlla che la nota italiana, l’analisi tecnica della Jacobian Lens e gli asset di consegna siano ancora tracciati. Lascia questo prompt fuori dal commit di consegna.
2. Esporta il **contenuto dell’indice** in una directory temporanea vuota con `git checkout-index --all --prefix="$verifica_dir/"`, dove `verifica_dir` è il percorso assoluto restituito da `mktemp -d`. Esegui i controlli dalla copia temporanea con l’ambiente Python 3.11 del progetto. La verifica deve usare il contenuto effettivamente destinato al commit.
3. Esegui `ruff check src tests scripts app` e `PYTHONPATH=src python -m pytest -q -m "not slow"` dalla copia esportata. Verifica i link della documentazione rimasta e, se i sorgenti completi sono disponibili, compila il report con il tool pertinente. Se un controllo fallisce, confrontalo con lo stesso controllo su una copia pulita del commit iniziale. Correggi le regressioni causate dalla pulizia e riporta gli eventuali errori preesistenti. Nel checkout con i dati già presenti, esegui anche `PYTHONPATH=src python -m pytest -q` e indica test saltati o prerequisiti mancanti.
4. Verifica la demo con i dati locali già scaricati. Per provare la copia esportata puoi collegarvi temporaneamente le sole directory dati richieste, con accesso in sola lettura ove possibile. Usa Streamlit AppTest o avvia `PYTHONPATH=src streamlit run app/app.py` e prova Probing, Linear vs MLP, Compression, Crossling, Lens Heatmap e mGPT. Per Crossling seleziona BERT/BERT italiano su Own Test e verifica curva IT e tabella ΔCoG. Per Lens Heatmap esegui una frase di prova. Registra eventuali limitazioni di accesso ai dati. Verifica anche le nuove fonti mostrate dalla demo.
5. Se le verifiche escludono regressioni introdotte dalla pulizia, crea un commit con i soli cambi previsti e fai `git push -u origin cleaning-branch`. Riporta hash, esito del push e dei test, documenti rimossi, approfondimenti mantenuti, asset spostati, dati esterni necessari e materiali finali ancora da integrare. Segnala eventuali modifiche locali pregresse rimaste aperte. Le rimozioni diventano visibili nel contenuto di `cleaning-branch`; la cronologia precedente e gli altri branch restano disponibili.
