# Prompt per la pulizia del progetto HLT

Copia il testo da **Incarico** fino alla fine e invialo a Codex dalla root del progetto.

## Incarico

Esegui la pulizia di consegna sul branch `cleaning-branch`, in un unico intervento. Applica le modifiche, verifica il risultato, crea un solo commit di pulizia e pubblicalo su `origin/cleaning-branch`. Il merge su `main` resta al gruppo. Limita la pulizia ai percorsi e agli interventi elencati sotto.

**La consegna deve includere su GitHub i risultati degli esperimenti**, compresi Parquet delle metriche e delle predizioni, riepiloghi, grafici di ogni formato, schede dei risultati e notebook con tutte le celle e gli output salvati. Il report finale è il riferimento principale per leggere il progetto. I risultati e gli approfondimenti tecnici lo accompagnano.

I dati usati per addestrare i probes, le word table e le features estratte restano disponibili su Hugging Face e nelle copie locali, esclusi da Git. Anche i checkpoint dei modelli e le cache continuano a essere recuperati tramite i meccanismi esistenti. La distinzione dipende dal contenuto e dall’uso del file. I Parquet sotto `results/` descrivono gli esiti degli esperimenti e devono essere pubblicati.

Le rimozioni riguardano il TODO di sviluppo, gli strumenti una tantum e le impostazioni personali elencati sotto. Questa versione sostituisce le precedenti indicazioni di rimuovere i risultati, ignorare `docs/results/` o svuotare gli output dei notebook.

### 1. Verifica lo stato iniziale

- Il piano è stato aggiornato sul commit `79b1e1a`. Controlla `git status --short --branch`, `git diff`, `git diff --cached` e `git ls-files`. Lavora su `cleaning-branch` e riesamina i candidati se il branch è avanzato.
- Individua report, poster e relativi sorgenti. Nel checkout esaminato i quattro Markdown sotto `docs/report/` sono vuoti. Sul branch locale `r1-probing-report` esistono contenuti di probing, il poster A1, sorgenti Typst, bibliografia e SVG. Verifica con `git diff --name-status HEAD r1-probing-report -- docs/report docs/results/figures/ws1`, se il riferimento è disponibile. Proteggi questi materiali e segnala quelli finali ancora da integrare dal progetto condiviso o da un altro branch.
- Cerca i consumatori dei candidati con `git grep`, includendo notebook, documentazione, sorgenti del report e configurazioni. Controlla anche i percorsi costruiti a runtime in `scripts/`, `src/` e `app/`. Escludi questo piano dalla ricerca.
- Conserva le modifiche locali preesistenti. Usa staging per percorso. Le modifiche ai risultati rientrano nella consegna dopo averne verificato contenuto e provenienza. Evita `git clean`, ripristini globali, riscritture della cronologia e push forzati.

### 2. Aggiorna il `.gitignore`

**Rimuovi la regola `/results/`**. Rimuovi anche le seguenti regole se sono state introdotte eseguendo una versione precedente del piano.

- `/docs/results/figures/`, incluse eventuali regole sui singoli HTML o altri formati.
- `/docs/results/ws1_probing.md`, `/docs/results/ws2_compression.md`, `/docs/results/ws3_crossling.md`, `/docs/results/ws4_lens.md`.
- `/interpretazione_risultati/` e `/interpretazione_risultati/analisi_risultati_con_referenze.md`.

Aggiungi solo le righe mancanti del blocco seguente.

```gitignore
/.cache/huggingface/
/.pytest_cache/
/.ruff_cache/
/.vscode/settings.json
/scratch/
/docs/TODO.md
```

Mantieni le regole esistenti per `/data/`, `/features/`, `/checkpoints/`, cache Python, ambienti virtuali, checkpoint automatici Jupyter e `.DS_Store`. Conserva tracciabili tutti i formati dei risultati, inclusi `.parquet`, `.html`, `.png`, `.svg`, `.pdf` e `.ipynb`.

Le word table si trovano normalmente in `data/processed/{treebank}_{split}.parquet`, mentre le rappresentazioni estratte sono sotto `features/`, anche in formati diversi da Parquet. Verifica il contenuto e i lettori effettivi se incontri dati di training fuori da questi percorsi. In quel caso aggiungi un’esclusione mirata al percorso dell’input e documenta come recuperarlo da HF. Evita esclusioni generiche come `*.parquet`, che nasconderebbero anche i risultati.

### 3. Aggiungi e conserva i risultati su GitHub

Il controllo locale ha trovato circa **25 MiB** sotto `results/`, comprendenti 32 Parquet e due PNG. Circa 24,4 MiB sono predizioni delle lenses per posizione, in `results/lens/tokens/`. Questi file contengono risultati da includere. Nel commit esaminato i dati di training e le features non risultano tracciati.

| Percorso da includere | Contenuto verificato |
| --- | --- |
| `results/probing/` | 20 Parquet con accuracy, task, configurazioni, layer, seed e iperparametri dei probes. |
| `results/summary/` | `cog.parquet`, `delta_cog.parquet` e `delta_cog_by_seed.parquet`. |
| `results/cka/` | `bert__vs__distilbert__ewt.parquet`, con la matrice di similarità dei layer. |
| `results/lens/` | Cinque Parquet delle metriche aggregate delle lenses. |
| `results/lens/tokens/` | Tre Parquet con predizioni e metriche per posizione, token e layer. |
| `results/figures/` | Tutte le figure presenti, comprese le copie in `ws3/` e gli eventuali altri workstream. |
| `docs/results/` | Tutti i resoconti, le note e le figure già distribuiti con il progetto. |
| `interpretazione_risultati/` | Entrambe le analisi esistenti, con risultati, riferimenti e approfondimenti. |
| `notebooks/` | Tutti i notebook completi di codice, testo, grafici, tabelle, output salvati e metadati associati. |

I conteggi descrivono il checkout esaminato. Includi anche altri risultati validi presenti al momento dell’esecuzione, dopo averne verificato il contenuto. Conserva gli HTML self-contained di Plotly, `docs/results/figures/ws1/p5_gpt2_upos_next.png`, le figure intermedie e tutte le versioni PNG, SVG o PDF disponibili. Mantieni le copie nei percorsi esistenti quando sono usate da script, documenti o report.

Dopo l’inventario, aggiungi le directory dei risultati con `git add -- results docs/results interpretazione_risultati notebooks`. Controlla l’elenco nell’indice per escludere cache, file di sistema e input di training fuori posto. Verifica con `git check-ignore -v` che i risultati attesi siano effettivamente tracciabili. Se i risultati erano stati tolti dall’indice in un tentativo precedente, riaggiungi le copie locali. Se gli output dei notebook erano già stati svuotati, recuperali dalla versione Git precedente alla pulizia, preservando eventuali modifiche successive al codice e al testo delle celle.

Verifica la leggibilità dei Parquet e la coerenza di task, seed e configurazioni con la documentazione. In particolare, il Parquet di BERT italiano deve contenere `upos` e `control` per ISDT e PUD IT, oltre agli eventuali task next-word, e il riepilogo ΔCoG deve includere la coppia BERT/BERT italiano. Conserva tutti i seed disponibili. Evita di sovrascrivere risultati validi con download o rigenerazioni superflui.

### 4. Rimuovi il TODO e i residui di sviluppo

Togli dal branch i seguenti file mantenendo una copia locale con `git rm --cached -- <percorso>`. Le regole del punto 2 impediranno di aggiungerli di nuovo accidentalmente.

| Percorso | Motivo |
| --- | --- |
| `docs/TODO.md` | Pianificazione dell’implementazione, assegnazioni, scadenze e checklist di sviluppo superate dalla consegna. |
| `.vscode/settings.json` | Preferenze personali dell’estensione Python di VS Code. |
| `scratch/append_sections_nb.py` | Script una tantum per riscrivere sezioni del notebook di overlay. |
| `scratch/update_nb_layers.py` | Script una tantum per modificare celle dello stesso notebook. |
| `scratch/build_run_lenses_nb.py` | Generatore di un notebook già tracciato, con un percorso assoluto personale. |

Prima di togliere `docs/TODO.md`, verifica le sezioni tecniche, in particolare quelle sulle interfacce e sulla struttura della demo. Trasferisci in `app/PAGES.md` le indicazioni architetturali ancora valide e assenti lì. Trasferisci eventuali comandi di avvio o prerequisiti esclusivi nel README. Conserva le informazioni tecniche utili, eliminando dalla consegna le scadenze e le assegnazioni passate.

Aggiorna i tre riferimenti effettivi al TODO.

- In `AGENTS.md`, rimuovi il punto “Read first” dedicato a `docs/TODO.md`.
- In `README.md`, rimuovi il collegamento “Who does what and when” e il richiamo al TODO nella sezione Workflow.
- In `app/PAGES.md`, sostituisci il richiamo a `docs/TODO.md#74-interfaces-and-conflict-avoidance` con le istruzioni tecniche direttamente mantenute in quella pagina.

Verifica gli altri riferimenti con `git grep`. Il controllo iniziale ha individuato un solo file TODO tracciato, `docs/TODO.md`. I commenti TODO nel codice richiedono una valutazione individuale e restano fuori dalle rimozioni automatiche.

Elimina invece con `git rm -- <percorso>` i seguenti residui, dopo i controlli indicati.

- `src/ws2_compression/.gitkeep`, perché la directory contiene già moduli e documentazione.
- `docs/report/ws2_compression.md`, `docs/report/ws3_crossling.md`, `docs/report/ws4_lens.md`, solo se ancora vuoti, privi di modifiche locali e senza un ruolo nell’assemblaggio del report. Conserva qualsiasi contenuto utile alla consegna.
- Proteggi `docs/report/ws1_probing.md`, per cui esiste una versione contenente testo in `r1-probing-report`.

### 5. Allinea le istruzioni di consegna e conserva gli approfondimenti

La richiesta dell’utente autorizza esplicitamente il caricamento dei risultati su GitHub. Aggiorna le precedenti indicazioni di progetto che li vietavano, limitando la revisione alle frasi coinvolte.

- `AGENTS.md`. Modifica la regola che vieta di committare tutto ciò che è sotto `results/`. Indica che risultati degli esperimenti e grafici sono versionati, mentre `data/`, `features/` e `checkpoints/` restano su storage esterno.
- `docs/CONTRACTS.md`. Aggiorna solo la frase iniziale che elenca le directory ignorate, per riflettere la pubblicazione di `results/`. Questo allineamento documentale fa parte dell’intervento richiesto dall’utente. Mantieni schemi, firme, percorsi e definizioni delle metriche.
- `README.md`. Correggi la descrizione del layout e spiega che i risultati sono inclusi nel clone. Documenta il recupero dei dati di training e dei checkpoint da HF quando serve rieseguire esperimenti o usare le lenses dal vivo. Mantieni i comandi di setup e lancio. Indica il percorso verificato del report finale.
- `docs/results/ws1_probing.md`. Correggi il paragrafo che dichiara `results/` ignorato e vieta di committare le figure. Verifica i link ai grafici. Se una figura esiste solo sotto `docs/results/figures/ws1/`, usa il percorso relativo `figures/ws1/...` nel Markdown. Conserva i collegamenti ai Parquet quando puntano ai risultati effettivamente aggiunti al branch.
- Cerca frasi analoghe negli altri documenti e correggi solo quelle incompatibili con la nuova consegna. I percorsi di output degli script restano quelli previsti dalle API.

Conserva `docs/CONTRACTS.md`, `docs/EXTRACTION.md`, `docs/REMOTE_FEATURES.md`, `docs/results/ws3_italian_notes.md`, `interpretazione_risultati/analisi_jacobian_lens.md`, i file `BASELINES.md` ed `EVIDENCE.md` in `src/ws1_probing/` e `src/ws2_compression/`, `app/PAGES.md` e `tests/TESTING_SCRIPTS.md`. Questi documenti spiegano formati, allineamento, controlli, provenienza, riproducibilità e limiti delle implementazioni.

Mantieni anche le schede in `docs/results/`, le analisi e gli output dei notebook come archivio degli esperimenti. Il report può essere collegato come lettura principale. Limita la riduzione del testo a indicazioni organizzative obsolete e spiegazioni generali duplicate, preservando risultati, formule, verifiche, configurazioni e dettagli tecnici. I riferimenti della demo ai resoconti dei risultati continuano ad avere una destinazione disponibile.

Conserva `app/`, `.streamlit/config.toml`, `configs/`, `scripts/`, `src/`, i test, i requisiti Python, la configurazione pytest/Ruff, `.github/`, `PROPOSAL.md` e `docs/report/template/`. Conserva report e poster con bibliografie, sorgenti e asset. Mantieni gli script di trasferimento dati per poter aggiornare o recuperare gli artefatti da HF.

### 6. Verifica il contenuto destinato a GitHub e pubblica il branch

1. Controlla `git diff --cached --name-status` e `git diff --cached --check`. Confronta la lista con questo piano. Verifica che `results/` sia nell’indice, che `docs/results/` e i notebook siano completi e che `data/`, `features/`, `checkpoints/`, cache e TODO siano esclusi. Controlla dimensioni e contenuto dei nuovi file. Per i notebook verifica anche che celle e output corrispondano alla versione iniziale, salvo recuperi esplicitamente necessari.
2. Esporta il **contenuto dell’indice** in una directory temporanea vuota con `git checkout-index --all --prefix="$verifica_dir/"`, dove `verifica_dir` è il percorso assoluto restituito da `mktemp -d`. Usa questa copia per verificare ciò che sarà effettivamente consegnato.
3. Dalla copia esportata esegui `ruff check src tests scripts app` e `PYTHONPATH=src python -m pytest -q -m "not slow"` nell’ambiente Python 3.11 del progetto. Verifica link, percorsi dei grafici e leggibilità dei Parquet. Se i sorgenti completi sono disponibili, compila il report con il tool pertinente. Confronta eventuali fallimenti con il commit iniziale e correggi le regressioni causate dalla pulizia. Nel checkout completo esegui anche `PYTHONPATH=src python -m pytest -q`, riportando i test saltati e i prerequisiti mancanti.
4. Verifica le pagine Probing, Linear vs MLP, Compression, Crossling e mGPT usando direttamente i risultati inclusi nella copia esportata. Per Crossling controlla la curva italiana e la tabella ΔCoG della coppia BERT/BERT italiano su Own Test. Per Lens Heatmap usa i checkpoint locali o recuperati con gli script esistenti e prova una frase. Verifica che il README descriva i prerequisiti effettivi di questa pagina. I dati di training possono restare su HF durante la consultazione dei risultati.
5. Crea un commit con i soli cambi previsti e fai `git push -u origin cleaning-branch`. Verifica che il commit sia presente sul branch remoto. Riporta hash, esito del push e dei test, risultati aggiunti, file tolti, approfondimenti mantenuti, dati lasciati su HF ed eventuali materiali finali ancora da integrare. Segnala le modifiche locali pregresse rimaste aperte.
