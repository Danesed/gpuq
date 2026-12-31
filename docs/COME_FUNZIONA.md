# Come funziona gpuq

> **gpuq decide solo quando e dove; il tuo comando gira esattamente come l'hai scritto.**
> ("gpuq only decides when and where; your command runs exactly as you typed it.")
> Quando: l'ordine della coda. Dove: le GPU e i core CPU. Tutto il resto (argomenti, ambiente,
> cartella, umask, limiti) è quello che gli darebbe la tua shell: vedi
> [Cosa cambia gpuq in un job](#cosa-cambia-gpuq-in-un-job).

Metti `gpuq` davanti al comando che usi già:

```sh
nohup python3 train.py --lr 1e-4 > train.log 2>&1 &        # prima
gpuq nohup python3 train.py --lr 1e-4 > train.log 2>&1 &   # dopo
```

Il comando si comporta allo stesso modo: stesso output in `train.log`, stesso codice d'uscita,
e Ctrl-C o `kill $!` lo fermano. L'unica differenza: aspetta in coda e poi parte su una GPU
che ha posto.

gpuq lancia i tuoi esperimenti su un server con più GPU appena c'è posto. Tu gli dai un
comando; lui sceglie GPU e core CPU, lo avvia, lo controlla e ne tiene il log. Tu pensi agli
esperimenti, non alla coda.

- Niente limiti né quote: conta la priorità, poi l'ordine di arrivo.
- Legge la memoria GPU libera reale, quindi rispetta anche i processi lanciati fuori da gpuq.
- Mette più job sulla stessa GPU in base alla memoria, e impara quanta memoria serve a ogni comando.
- Concatena gli esperimenti: train → eval → summary, oppure "parti quando compare questo file".
- Viste live: `gq top` nel terminale e `gq ui` nel browser.
- Leggero: da 23 a 30 MB di memoria e quasi zero CPU.

La versione completa (in inglese) è nel [README](../README.md); la sicurezza è in [SECURITY.md](SECURITY.md).

## Partire subito

Una volta sola:

```sh
gq init          # 1 minuto: ti mostra le GPU, ti fa due domande, lancia un job demo di 20 s
```

Poi, ogni giorno:

```sh
gpuq python train.py --lr 1e-4      # passa dalla coda; si comporta come il comando
gq run python train.py --lr 1e-4    # oppure: mettilo in coda e torna subito (stampa l'id)
gq top                              # vista live (oppure gq ui per la pagina web)
gq                                  # le GPU e i job a colpo d'occhio
gq logs 12   /  gq show 12          # il log del job 12, e tutto quello che lo riguarda
gq help                             # i comandi, per compito (gq help agents: guida per agenti AI)
```

`gq run` non vuole opzioni. Il resto lo ricava gpuq:

| Cosa | Da dove arriva |
|---|---|
| Memoria GPU | Il picco misurato nei tuoi run precedenti dello stesso script (+10 %). Al primo run vedi [Apprendimento](#apprendimento-della-memoria). |
| Core CPU | I tuoi run precedenti, altrimenti 4. |
| Durata | I tuoi run precedenti (mediana), solo per la previsione. |
| Nome | Script e argomenti: `train --lr 1e-4`. Gli altri utenti vedono solo `train.py` (gli argomenti possono contenere un token); `--name` dà un nome visibile a tutti. |
| Log | `~/.gpuq/<id>/logs/<job>-<nome>.log`. Lo stampi con `gq logs ID`. |
| GPU | Qualsiasi GPU permessa, oppure il tuo default scelto in `gq init`. |

Le opzioni servono solo a cambiare i default: `gq run --mem 40G --cores 8 --gpus 2 python train.py`.
Lo scheduler parte da solo: non devi mai avviare o fermare un demone a mano.

## Il prefisso gpuq

`gpuq CMD …` mette in coda `CMD` e poi fa le sue veci finché finisce. I comandi di gestione
stanno sotto `gq` (`gq ls`, `gq top`, …). Un comando di gq scritto dopo `gpuq` non finisce mai in
coda: `gpuq top` risponde "did you mean: gq top". Per accodare un programma che si chiama così,
metti `--` prima: `gpuq -- ls -l`. `gq CMD …` con una parola che non è un comando di gq mette in
coda `CMD`. Un programma che non esiste è rifiutato subito, prima della coda:

- **Output.** stdout e stderr del job vengono copiati, byte per byte, su stdout e stderr di
  `gpuq`: `> log 2>&1`, `| tee`, `| grep` funzionano come prima. Le righe di gpuq
  (`gpuq: queued as #42 …`, `gpuq: #42 running on GPU 2`) vanno solo su stderr;
  `GPUQ_QUIET=1` le spegne.
- **Codice d'uscita.** Quello del job, oppure 128 + N se il segnale N l'ha fermato.
- **Segnali.** Ctrl-C, SIGTERM, SIGQUIT, SIGUSR1, SIGUSR2 e SIGHUP (tranne con `nohup`)
  arrivano al job, dove li manderebbe bash: `kill -USR1 $!` arriva solo al processo del
  comando (i suoi figli non vengono toccati, quindi un segnale di checkpoint non uccide i
  worker); Ctrl-C o la chiusura del terminale arrivano a tutto il gruppo di processi del job,
  come per un job in primo piano. Se il job è ancora in coda, un segnale lo cancella. Se chi
  legge la pipe se ne va (`| head`), il job riceve SIGPIPE.
- **Quando ritorna.** `gpuq` ritorna quando finisce il processo del comando, come `wait $!`. I
  processi lasciati dal comando (`sh -c 'server & exit 0'`) continuano; il job (con GPU e core)
  finisce quando finiscono loro, o con `gq cancel`.
- **Prefissi.** `nohup`, `setsid` ed `env K=V` iniziali li toglie e li fa lui; `stdbuf`,
  `nice`, `taskset`, `numactl` restano nel comando. `env` vale come in GNU env: prima le sue
  opzioni (`-i`, `-u NOME`, `-C DIR`, fino a `--`), poi i `NOME=VALORE` in ordine; dopo il
  primo `NOME=VALORE`, una parola che inizia con `-` è il comando, come nella shell.
- **Le tue impostazioni restano:** cartella, ambiente, umask, limiti. `CUDA_VISIBLE_DEVICES=2,3`
  vuol dire "solo GPU 2 e 3"; `taskset` o `numactl` vuol dire "i core li scelgo io".
- **Se `gpuq` muore** (chiudi il terminale, `kill -9`), il job continua; l'output resta nei suoi
  file: `gq logs ID`.
- **Una pipe piena** (chi legge non legge più) non blocca `gpuq`: Ctrl-C e `kill` arrivano
  comunque al job.
- **`nohup`** si comporta come GNU nohup, messaggi compresi: l'output verso un terminale va in
  `./nohup.out`, altrimenti in `$HOME/nohup.out`; se nessuno dei due si apre, `gpuq` esce con
  125 prima di mettere il job in coda.
- Il prefisso non ha `--shell`: la riga l'ha già letta la tua shell.

Conosce torchrun, accelerate, deepspeed, vLLM, SGLang e TGI: ne legge il numero di GPU, la
frazione di memoria e la porta (aggiunge una porta libera se manca). Un server di inferenza è
un **servizio**: nel Gantt è una barra senza fine. Fonti e dettagli:
[ADAPTERS.md](ADAPTERS.md). `gq init` può aggiungere `gq` e `gpuq` al tuo `~/.bashrc` (ti
mostra la modifica e chiede prima).

## Ricette

`gq examples` te le stampa pronte da copiare.

**Una catena.** Ogni passo parte solo se il precedente è andato bene:

```sh
T=$(gq run -q python train.py --epochs 50)
E=$(gq run -q --after $T --expect metrics.json python eval.py)
gq run --after $E python summary.py
```

**La stessa catena come piano** ([examples/chain.toml](../examples/chain.toml)): `gq plan examples/chain.toml`.
Un piano può essere TOML (Python 3.11 o più recente, oppure `tomli`), YAML (con PyYAML) o un
file di testo con un comando per riga;
`gq plan --chain FILE` li esegue uno dopo l'altro. Un piano entra in coda tutto insieme o per
niente: se ti porterebbe oltre il limite di 1000 job in attesa, non entra niente e `gq plan` lo
dice.

**Uno sweep, o gli shard di una valutazione:** `{i}` è l'elemento, `{n}` quanti sono. I job
entrano in coda tutti o nessuno, e viene stampato l'intervallo dei loro id:

```sh
gq run --array 1e-3,3e-4,1e-4 --name lr_{i} python train.py --lr {i}
J=$(gq run -q --array 0-3 python eval.py --shard {i} --nshards {n})   # per esempio 14-17
gq run --after $J python merge.py                                     # quando sono riusciti tutti e quattro
```

**Aspettare in uno script:** `gq wait 14-17 && ./publish.sh`. Stampa una riga per ogni job che
finisce; esce con 0 se sono riusciti tutti, 1 altrimenti, 124 dopo `--timeout 2h`. `--any` esce al
primo che finisce. Continua anche se lo scheduler viene riavviato o aggiornato.

**Quanto hanno usato davvero i miei job?** `gq stats`: ore di GPU, attese, fallimenti e, per ogni
tipo di job, memoria e durata chieste e reali, con il `--mem` da dare la prossima volta.

**Una misura di tempi**, da sola sulla GPU: `gq run --mode reserved --require-idle python bench.py`

**Parti quando compare un file:** `gq run --when-file /data/ready.flag python train.py`,
o quando nel log compare una riga: `gq run --when-log logs/status.log:^ALL_DONE$ python report.py`

**Cambi idea dopo** (solo job in coda; i job che girano non vengono mai spostati):

```sh
gq set 14 --gpu 2 --prio 5      # sulla GPU 2, e prima (anche --mem, --cores, --mode, --est)
gq set 14 --gpu any             # di nuovo su qualsiasi GPU
gq move 14 --first              # davanti agli altri tuoi job (o --last, --before 11, --after 11)
gq set 14-18 --mem auto         # la memoria usata dai run precedenti simili
gq hold 14 / gq release 14 / gq cancel 14 / gq retry 14
gq requeue 14                   # fermalo (o prendi uno finito) e rimettilo in coda: stesso id
```

`gq requeue` fa ripartire il job da zero con il suo id: uno script che lo aspetta, e i job messi
`--after`, aspettano solo più a lungo. `gq retry` invece crea una copia con un id nuovo.

**Lasciare una GPU a qualcuno:** `gq free 0`. I tuoi job in coda e quelli nuovi usano le altre GPU,
anche quelli con `--gpu-ids any` o legati solo alla GPU 0. Chiede se i tuoi job che girano lì devono
fermarsi e ripartire da zero altrove (`--yes`; `--wait` li lascia finire). `gq free 0 --undo` rimette
tutto com'era: ciò che ogni job aveva chiesto non viene modificato. Gli altri utenti non cambiano.

Ognuno accetta più job: id (`14 15`), un intervallo (`14-18`) o un nome (`'lr_*'`). Un
intervallo o un nome indica solo job tuoi; `gq cancel` con un nome li elenca e chiede conferma
(`--yes` negli script). `gq set` e `gq move` stampano che cosa è cambiato e il nuovo inizio
previsto. Un job spostato accanto a un altro ne prende la priorità, perché la priorità viene
prima della posizione. Le stesse modifiche si fanno in `gq top` (Invio su un job) e in `gq ui`
(nella riga del job).

**Avvisami a fine job:** `gq notify --cmd 'notify-send "gpuq $GPUQ_JOB_ID $GPUQ_JOB_STATE"'`
oppure `gq notify --url https://...` (POST JSON). In modalità sistema il comando gira come te,
in un breve servizio transitorio suo nella tua slice (`gpuq-TAG-notify-UID.service`, al
massimo 90 s, uno alla volta): quello che avvia in background viene fermato quando finisce.

## Le viste

- **`gq`** e **`gq ls`**: le GPU e i job. Tre o più job in coda vicini che differiscono solo nel
  nome (uno sweep) stanno su una riga: `14-17  ◌ 4 queued  ev_s*of4`; `gq ls -a` li mostra uno per
  uno. In `gq top` e `gq ui` un tasto o un controllo su quella riga vale per tutti; `x`, o un clic
  su "4 jobs", la apre.
- **`gq top`**: vista live nel terminale. Dall'alto: ogni GPU con quello che ci gira, con nome, memoria
  e fine (due job per riga se la finestra è bassa); poche righe della coda, che scorrono, con la partenza
  prevista e cosa aspetta ogni job; la timeline, da 2 ore fa a 10 ore avanti, con una barra per job; il job
  sotto il cursore, con il comando o l'ultima riga del suo log. La barra di quel job è accesa. `+3` accanto
  a una GPU della timeline conta i job senza posto: `t` li mostra tutti. La memoria oltre quella chiesta è
  rossa, con `!`. La timeline vuole circa 28 righe e 80 colonne.
  Ogni utente ha un colore solo in tutta la schermata (tu: blu), e nella timeline il nome degli altri
  sta davanti a quello del loro job (con più di 5 altri utenti i colori si ripetono). Se nella timeline
  non c'è posto per tutti, vengono prima i job in corso, poi i tuoi.
  Frecce, PagSu, PagGiù, Inizio e Fine muovono il cursore; in basso ci sono i tasti che valgono per
  quel job (su due righe se la finestra è stretta). **Invio** apre la scheda di un job in coda: GPU, priorità, memoria, modo e posizione, con le
  frecce o scrivendo il valore; Invio salva, Esc chiude. **Spazio** seleziona più job: la scheda e i
  tasti valgono per tutti. `l` log dal vivo (scorri in su per fermarlo, Fine per seguirlo di nuovo),
  `h` hold/release, `c` cancel (chiede conferma), `R` requeue (stesso id), `r` retry (una copia), `F`
  chiude una GPU ai tuoi job o la riapre (`gq free`), `+`/`-` priorità, `[` `]` sposta, `p` fissa le
  GPU, `g` insieme di GPU condiviso, `/` cerca, `u` solo i miei, `f` i job finiti, `t` la
  timeline intera, `q` esci.
  **`m`** apre il setup, come in htop: ogni utente sceglie il proprio aspetto e vede subito ogni modifica.
  ↑ ↓ scelgono il campo, ← → lo cambiano, Tab cambia pagina, Invio salva, Esc rimette com'era. Le pagine:
  `theme` (20 temi, `classic` all'inizio, anche chiari e per daltonici, e lo sfondo), `bars` (barra della memoria in 14 stili,
  lunghezza, carico, barre della timeline), `marks` (titoli, rami, cursore, righe delle ore), `layout`
  (timeline sotto, sopra o niente, le sue ore, righe della coda, spazio tra le GPU, aggiornamento),
  `colours` (ogni colore del tema, dalla tavolozza o scritto, es. `ff6220`). La scelta sta in
  `~/.config/gpuq/prefs.json` dell'utente, sotto `top`; il demone non la legge.
- **`gq ui`**: la dashboard web. Gira solo finché il comando gira, come te. Ascolta su un
  socket Unix in una cartella privata nuova (permessi 0700): solo tu puoi collegarti. Il kernel
  dice chi si collega (`SO_PEERCRED`) e la connessione di un altro utente è chiusa subito.
  Ti stampa il comando esatto da lanciare sul tuo portatile, per esempio
  `ssh -N -L 8765:/run/user/1000/gpuq-ui-k2x9/ui.sock alice@server` (OpenSSH 6.7 o più
  recente), e l'URL con il token, `http://localhost:8765/?t=...`. `--port N` cambia la porta
  del portatile. `gq ui --tcp` ascolta invece su TCP 127.0.0.1 (anche `--open`, che apre un
  browser su questa macchina): lì ogni utente locale può collegarsi e lo tiene fuori solo il
  token. Ogni richiesta ha una scadenza unica di 5 s.
  Mostra una scheda per GPU, la timeline, la tabella dei job con ricerca e filtro "i miei job",
  e per ogni job dettagli, log live, storia e azioni. Trascini un job in coda per riordinarlo.
  I job degli altri sono in sola lettura (bottoni grigi, il tooltip spiega perché). Tema chiaro
  e scuro. Al primo avvio c'è un breve tour di 4 passi; il bottone `?` lo riapre.
- **`gq gantt`**: la timeline nel terminale (o `--png`, `--pdf`, `--html`). I job finiti e in
  corso usano i tempi veri; quelli in coda una previsione.

![dashboard](img/ui-light.png)

## Come funziona dentro

### I pezzi

- **Lo scheduler** decide quale job parte e dove. In modalità sistema è un solo demone per
  tutti. In modalità privata è un tuo piccolo processo.
- **Lo stato** è un file SQLite: job, impostazioni, registro eventi.
- **Il wrapper** è un programmino che esegue ogni job come il suo utente: apre il log, fissa i
  core, lancia il comando e scrive il codice d'uscita in un file. Così il job continua anche se
  lo scheduler si ferma, e lo scheduler lo ritrova quando riparte.

### Stati di un job

`PENDING` (in attesa) → `ADMITTED` (GPU scelta) → `RUNNING` → `DONE` oppure `FAILED`.
In più `HELD` (l'hai messo in pausa) e `CANCELLED`. `gq ls` ti dice perché un job aspetta:
`wait: GPU memory`, `wait: CPU cores`, `wait: after 12`, `trigger: file`, ecc.

### Modi GPU

- `shareable` (default): il job divide la GPU con altri job condivisibili, impacchettati per memoria.
- `reserved`: il job è da solo sulla sua GPU (misure di tempo). Aspetta che non ci siano altri
  job gpuq su quella GPU, e finché gira non ne arrivano altri. I processi esterni a gpuq sono
  ammessi, a meno che aggiungi `--require-idle`. `--exclusive` equivale a `--mode reserved`.

### Come un job ottiene una GPU

Per ogni GPU permessa, gpuq calcola quanta memoria può ancora dare:

```
disponibile = memoria libera (letta ora dal driver)
            − margine che vuoi lasciare libero (opzionale)
            − riserve dei job gpuq in corso
riserva di un job in corso = picco dichiarato − quanto usa adesso (mai sotto 0)
```

La riserva serve perché i job crescono dopo la partenza. Senza, un nuovo job prenderebbe
memoria che un job in crescita userà un minuto dopo, e uno dei due finirebbe in OOM.

Poi gpuq scorre la coda: prima la priorità più alta, poi il più vecchio. Un job parte quando è
pronto (dipendenze e trigger) e ci sta. Se chiede N GPU, devono starci tutte e N insieme. Tra
le GPU dove ci sta, gpuq sceglie quella con **meno** spazio residuo (best fit), così le altre
restano libere per i job grandi.

**Esempio.** La GPU 2 ha 94 GB. Il job A (picco dichiarato 40 GB) è partito un minuto fa e usa
10 GB. Un altro programma, fuori da gpuq, usa 24 GB. Tieni 2 GB di margine.

```
memoria libera (driver) = 94 − 10 − 24 = 60 GB
riserva di A            = 40 − 10       = 30 GB
disponibile su GPU 2    = 60 − 2 − 30   = 28 GB
```

Il job B chiede 32 GB: sulla GPU 2 non ci sta. Il job C chiede 20 GB: ci sta. Anche se la GPU 3
avesse 50 GB disponibili, C va sulla GPU 2 (28 GB è il posto più stretto che basta), e la GPU 3
resta pronta per un job più grande.

Un job che aspetta memoria da più di 30 minuti impedisce ai job dietro di lui di passargli davanti
sulle GPU che può usare, così i job grandi non restano fermi per sempre. Sulle altre GPU i job
continuano a partire, e anche sulle sue se sono così piccoli da non ritardarlo di sicuro: qualunque
job in corso finisca prima, quello grande entra lo stesso. Gli altri mostrano il motivo
`wait: behind starving job N`. Tre regole:

- vale solo se il job entrerebbe una volta finiti i job di gpuq; un server (vLLM, SGLang, TGI)
  non conta mai come "in chiusura", perché non finisce da solo;
- dura al massimo 4 ore (`GPUQ_BARRIER_MAX`); poi la coda riparte e il log degli eventi
  scrive `BARRIER_RELEASED`. Le 4 ore contano una volta per utente: un `gq retry`, un nuovo
  invio o un altro comando dello stesso utente non le fa ripartire (per un giorno,
  `GPUQ_BARRIER_COOLDOWN`);
- una priorità sopra 100 (`gq caps --max-user-prio`) richiede un operatore.

### Cosa cambia gpuq in un job

gpuq decide quando parte il job, e su quali GPU e core. Non cambia altro. Il job riceve:
gli argomenti come li hai scritti; il tuo ambiente com'era al momento dell'invio (anche `LD_*`,
`PYTHON*`, conda, venv, e le variabili che hai tolto); la tua cartella e la tua umask; i tuoi
limiti come li permetterebbe `ulimit` (il limite hard è quello di `/etc/security/limits.conf` e
il job può solo abbassarlo; il soft è il tuo, fino all'hard); stdin da `/dev/null`, come un
comando lanciato con `&` da uno script; il tuo valore nice e la `priority` di `limits.conf`
quando vale, come a un login; uno script senza `#!` gira con `/bin/sh`, come fa bash; il tuo
utente e i tuoi gruppi.

gpuq aggiunge solo:

- `CUDA_VISIBLE_DEVICES` (le GPU scelte) e `CUDA_DEVICE_ORDER=PCI_BUS_ID`, così i numeri sono
  quelli di `nvidia-smi`. Se hai impostato tu un altro ordine, gpuq lo lascia e indica le GPU con
  il loro UUID; se non riesce a leggere l'UUID, il job fallisce prima di partire e dice perché;
- l'affinità CPU (i core scelti; `--cores 0` = nessun vincolo);
- `GPUQ_JOB_ID`, solo informativa;
- `OMP_NUM_THREADS` e `MKL_NUM_THREADS` solo con `--threads`, e mai sopra un valore tuo;
- una porta libera (`--master_port` e simili) solo per i launcher a cui non hai dato una porta,
  e solo con la grafia che hanno tutte le versioni supportate (docs/ADAPTERS.md); per TGI
  invece niente in argv: le variabili d'ambiente `MASTER_PORT`, `PROMETHEUS_PORT` e
  `SHARD_UDS_PATH` (un TGI più vecchio della 3.3 ignora `PROMETHEUS_PORT`); il messaggio
  d'invio e il log del job lo dicono; `--keep-argv` evita l'aggiunta in argv.

Differenze che vengono dal girare sotto uno scheduler: il job ha una sessione sua, senza
terminale di controllo. In modalità sistema ogni job è un servizio systemd transitorio,
`gpuq-TAG-ID-TENTATIVO.service` (TAG: un'etichetta casuale dell'installazione), in
`gpuq-uUID.slice`: non nella slice delle tue sessioni, così chiuderle (`loginctl kill-user`) non
ferma i job. Lo avvia il service manager, non
il demone, quindi non eredita il sandbox del demone, `NoNewPrivileges` o il suo limite di
processi (`sudo` e gli altri programmi setuid funzionano come nella tua shell). In modalità
privata il job è figlio del tuo scheduler, in una sessione sua. Il comando è capo del suo
gruppo di processi, come un job lanciato da una shell interattiva. Un job è tutto ciò che ha
avviato: se il comando finisce ma lascia processi (`sh -c 'server & exit 0'`), il job resta in
corso, con le sue GPU e i suoi core, finché quelli finiscono, e `gq cancel` li ferma tutti. In
modalità sistema questo è il cgroup della unit, che segue anche chi si crea un gruppo o una
sessione sua (`timeout`, `setsid`); in modalità privata è la sessione del job, e un processo che
si crea una sessione sua ne esce. Un job in modalità sistema è un servizio, non un login: ha un
session keyring nuovo e privato (non quello del login: le credenziali Kerberos `KEYRING:`
mancano, usa una cache `FILE:`), nessuna sessione logind (non compare in `loginctl`,
`/proc/self/loginuid` non è impostato), e i limiti partono da quelli del service manager più
`limits.conf`. `XDG_RUNTIME_DIR` e `XDG_SESSION_ID` sono quelli della tua shell e possono
indicare una sessione già chiusa. Con `RemoveIPC=yes` in `/etc/systemd/logind.conf` (il
default), quando chiudi l'ultima sessione di login logind toglie la tua memoria condivisa
(`/dev/shm`, usata dal DataLoader di PyTorch): un job che gira dopo il logout può perderla,
proprio come un job `nohup` della tua shell. Un admin può impostare `RemoveIPC=no`.

### Apprendimento della memoria

Il primo run di un comando non ha storia. gpuq gli dà una GPU senza altri job gpuq e gli tiene
riservata tutta la memoria libera, misurandone il picco reale ogni pochi secondi. Il run
successivo dello stesso script (stesso utente) chiede quel picco + 10 % + 512 MB, e quindi si
impacchetta bene. La stessa storia dà anche i core e la durata.

Lo stesso script con un altro modello può usare dieci volte la memoria. Perciò gpuq confronta le
parole del comando con gli ultimi 100 run dello script, e decidono i 5 più simili. Se un'opzione con
un nome è nuova per lo script (`--model big`) ma altri tuoi script l'hanno usata, contano anche i loro
picchi. Su 1400 job veri ha sforato il 6-12 % (il 19-22 % quando contavano solo gli ultimi 5 run).
`--mem auto` la chiede per nome, anche in `gq set`. Un job che supera di oltre il 2 % la memoria
chiesta viene segnalato una volta (notifica, evento `OVER_MEMORY`, nota in `gq`), non fermato.

### Docker

Un job può far girare il programma in un container. Dai un nome al container:

```sh
gpuq --shell 'docker run --rm --name train --gpus device=$CUDA_VISIBLE_DEVICES IMAGE python train.py'
```

Con il nome gpuq sa di chi è il container: memoria, picco e tempo CPU vanno al job, e
`gq cancel` ferma anche il container (`docker kill`, se gira ancora dopo il tempo di grazia).
Senza, la memoria del container conta come esterna, in più rispetto a quella riservata al job, e
dopo un cancel il container può continuare. È un helper che gira come te a chiedere a Docker, mai
il demone. Un container lanciato con `docker run -d` resta fuori: il job finisce con il comando.

### Core CPU

gpuq divide i core così che i job non se li contendano:

- `gq cores 48-191 --reserve 48-49` fissa il pool comune e i core lasciati al sistema.
- Ogni job chiede `--cores N` (default: imparato, altrimenti 4) e riceve un insieme tutto suo.
- gpuq preferisce i core del nodo NUMA della GPU del job (letto da `nvidia-smi topo -m` e da
  `/sys/devices/system/node`). Senza queste informazioni divide comunque, senza preferenza.
- I core tenuti occupati da altri programmi (oltre 50 % nell'ultimo intervallo) vengono saltati.
- Core liberi insufficienti: il job aspetta. Con `--cores-flex` parte con quelli che ci sono.
- Con `--threads`, `OMP_NUM_THREADS` e `MKL_NUM_THREADS` del job valgono il numero di core, a
  meno che li imposti tu. Senza `--threads` gpuq non li tocca.

**Esempio.** La GPU 2 sta sul nodo NUMA 1, che ha i core dispari. Un job sulla GPU 2 con
`--cores 8` riceve 8 core dispari liberi, per esempio `51,53,…,65` (e, con `--threads`,
`OMP_NUM_THREADS=8`).

### Dipendenze e trigger

- `--after ID`: parti quando questi job sono finiti bene. Se uno fallisce o viene cancellato,
  anche questo fallisce, con il motivo `dependency N failed`. Solo job tuoi, al massimo 64
  (gli operatori: qualunque job).
- `--after-any ID`: parti quando questi job sono finiti, in qualunque modo.
- `--when-file PATH`: parti quando il file esiste.
- `--when-log PATH:REGEX`: parti quando una riga del file corrisponde.

I trigger vengono controllati con i tuoi permessi.

### Occupare davvero la memoria: `--fill-mem`

    gq run --exclusive --fill-mem python train.py               # tutta la GPU
    gq run --exclusive --mem 40G --fill-mem python train.py     # 40 GB

`--fill-mem` funziona solo insieme a `--exclusive` (o `--mode reserved`); altrimenti gpuq lo rifiuta.
`--exclusive` da solo funziona come prima.

gpuq riserva la memoria di un job solo nei suoi conti. Un programma lanciato fuori da gpuq non li
legge: se il tuo job sta tra un modello e l'altro vede memoria libera, la prende, e il tuo job cade
quando torna a crescere. Con `--fill-mem` il job occupa davvero quello che dice `--mem`, dall'inizio
alla fine. Senza `--mem` occupa tutta la GPU, meno 1 GB, e aspetta una GPU che nessun altro programma
usa:

- Prima che il job usi la GPU, e tra due comandi di uno script, un piccolo processo del job tiene la
  memoria.
- Quando un processo Python del job avvia CUDA, la memoria passa nella riserva di PyTorch, a pezzi di
  240 MB. Lo script la trova lì come sempre e non va cambiato. `torch.cuda.empty_cache()` non la
  regala più agli altri.
- Quando quel processo finisce, il piccolo processo riprende la memoria.

Da sapere prima di usarlo:

- Vale per job con una GPU, dove **un processo alla volta** usa la GPU. Conta anche un processo padre
  che chiede solo il nome della GPU con `torch.cuda.get_device_name()`: riceve tutta la memoria, e i
  suoi processi figli non ne trovano. gpuq rifiuta l'opzione per più GPU,
  per i server come vLLM e per `docker run`. Non usarlo per uno script che avvia un container: i suoi
  processi non risultano parte del job.
- La memoria è per PyTorch. Se lo stesso script usa la GPU anche con un'altra libreria (XGBoost, FAISS,
  CuPy), quella libreria non trova quasi niente quando il job occupa tutta la GPU, e fallisce. Dai
  `--mem` solo per la parte di PyTorch: il resto della GPU rimane libero per la libreria, ma non protetto.
- Se dai `--mem`, dichiara il picco vero più 3 GB: nelle prove da 1,5 a 2,3 GB su 40 sono andati all'avvio di CUDA.
- Serve PyTorch 2.1 o più recente. Se un processo del job non partecipa, il piccolo processo libera
  tutta la memoria finché quello non finisce. Ci mette fino a circa un secondo: un programma che chiede
  molta memoria appena parte può fallire. Vale per i programmi senza PyTorch (JAX, C++), per
  `python -I` e per gli script che cambiano `PYTHONPATH` e buttano il valore di prima: scrivi
  `PYTHONPATH=.:$PYTHONPATH`.
- Ogni processo Python parte da 0,5 a 1,6 s più tardi (misurato con 40 GB). `nvidia-smi` mostra tutto
  quello che il job occupa, e anche `torch.cuda.memory_reserved()`: uno script che da lì sceglie il
  batch può sceglierne un altro. `torch.cuda.mem_get_info()` conta come libera la parte libera della
  riserva.
- Le opzioni di PyTorch `expandable_segments` e `max_split_size_mb` servono alla riserva: i tuoi valori
  non contano. `set_per_process_memory_fraction` non limita la riserva.
- gpuq non impara la memoria di questi job, a meno che il picco superi `--mem`.

La memoria **non** è protetta in questi casi:

- Dopo che PyTorch ha restituito la sua riserva alla GPU: per un errore di memoria che lo script
  cattura, oppure, quando la riserva ha già tutta la GPU, per un secondo stream CUDA, per un grafo CUDA
  o per moltissimi tensori sotto 1 MB (1,6 GB in tutto nella nostra prova; meno se anche le librerie CUDA
  prendono memoria). Il log del job lo dice alla fine. `torch.cuda.empty_cache()` riprende la memoria.
- Se un processo viene ucciso con `kill -9` mentre un altro programma chiede memoria di continuo.
- Contro un programma che prende ogni megabyte libero molte volte al secondo.

Se il piccolo processo non parte, il job gira come senza l'opzione, e il suo log lo dice.

### Errori e nuovi tentativi

- **Memoria GPU esaurita** è un fallimento, come ogni altro errore. Con `--retry-oom` (da
  chiedere esplicitamente), se il log mostra un OOM CUDA, gpuq rilancia il comando una volta
  cambiando una sola cosa: un'altra GPU se è permessa, altrimenti il 25 % di memoria riservata
  in più. Un secondo OOM è un fallimento. Usalo solo per comandi che possono girare due volte.
  Il nuovo tentativo conta tra i tuoi 1000 job in attesa: con la coda piena il job fallisce.
- **Qualsiasi altra uscita non zero** è un fallimento, senza nuovi tentativi.
- **Ucciso dall'esterno.** Un job finito per un SIGTERM, SIGKILL o SIGHUP che non viene da gpuq appare
  come `killed`, non `failed` (nel JSON: `state` FAILED con `killed` 1). Se tutti i tuoi job in corso,
  almeno due, vengono uccisi entro 15 secondi (un riavvio, `kill -1`), gpuq li rimette in coda una
  volta sola, con lo stesso id. Se ne muore solo qualcuno non fa niente: riparte con `gq requeue ID`.
- **Uno script che fallisce sempre.** Dopo 3 fallimenti di fila, ognuno entro un minuto, i job in coda
  dello stesso script vanno in hold e ricevi un avviso. Correggi, poi `gq release`. Per `sh -c` e
  `python -c` conta il primo file `.py` o `.sh` che nominano; se non c'è, nessuna pausa. `gq wait`
  termina per un job messo in hold così, con codice di uscita 1.
- **Successo silenzioso.** Con `--expect FILE`, uscita 0 senza quel file è un fallimento.
- **Cancel** ferma tutto il job e nient'altro: la sua unit systemd in modalità sistema
  (`systemctl kill`), ogni gruppo di processi della sua sessione in modalità privata. SIGTERM,
  poi SIGKILL dopo 10 s. gpuq non uccide mai per nome. Un job in corso diventa CANCELLED solo dopo che il
  segnale è partito; se non può partire, `gq cancel` lo dice e non cambia niente.
- **Sistema senza processi o memoria liberi.** Se il demone non riesce ad avviare un job (fork
  fallisce con EAGAIN, ENOMEM, EMFILE, ENFILE), il job torna in coda e riprova dopo una pausa
  crescente (0,5 s, 1 s, 2 s … al massimo 60 s), per tutto il tempo necessario: una carenza non
  fa mai fallire un job. In modalità sistema un errore di `systemd-run` che non è una carenza
  (una proprietà rifiutata, un'installazione rotta) si riprova 3 volte, poi il job fallisce
  con il suo messaggio. Un job già finito non fallisce mai
  perché il demone non riesce ad avviare l'helper che legge il suo codice d'uscita: lo legge dopo.
- **Riavvio del demone.** Un job che stava partendo viene adottato se gira (in modalità sistema
  dal nome della unit, in modalità privata dal wrapper);
  altrimenti gpuq legge prima il suo file d'uscita (il job può essere già girato e finito) e lo
  rimette in coda solo se non c'è, con un nuovo numero di tentativo.
- **I job in corso non vengono mai spostati né uccisi** se non lo chiedi tu.

### La previsione

`gq gantt`, `gq top` e `gq ui` mostrano quando probabilmente partiranno i job in coda. gpuq
rigioca le sue stesse regole (priorità, ordine, memoria, riserve, modi, core, GPU fissate,
dipendenze) sullo stato attuale, usando la durata di ogni job: la mediana dei tuoi 5 run
precedenti più simili, se sono d'accordo (entro un fattore 4), altrimenti `--est`. La storia viene
prima perché di solito si chiede molto più del necessario: su 250 job veri in cui si sapevano entrambe,
`--est` era giusta entro un fattore 2 nel 29 % dei casi, la storia nel 79 %. Se non si sa, gpuq scrive `?`. I job in
attesa di un trigger o in hold non si possono prevedere e sono mostrati a parte. Si simulano
solo i primi 200 job in coda (il costo cresce col quadrato della coda); gli altri sono indicati
"not in the forecast".

### Leggero per costruzione

- Lo scheduler non importa torch e non crea contesti CUDA. Legge le GPU con NVML
  (`libnvidia-ml`, la libreria del driver), altrimenti con `nvidia-smi`.
- Dorme finché succede qualcosa: un nuovo job o una modifica lo svegliano subito, e così l'uscita
  di un job (pidfd). Altrimenti guarda ogni 3 s se ci sono job in attesa, ogni 10 s se ci sono job
  in corso, ogni 30 s quando è fermo; da fermo non interroga nemmeno il driver.
- Usa circa lo 0,4 % di un core sotto carico, quindi gira a priorità normale su tutti i core con
  cui è partito: un ciclo con nice 19 o fissato a un core poteva restare fermo dietro un solo
  processo occupato.
- I job finiti da più di 30 giorni vengono cancellati (restano gli ultimi 10 per comando, per
  l'apprendimento, e i job finiti da cui dipende un job in coda). Ogni utente tiene al massimo
  5000 righe (`gq caps --max-rows`); oltre, vanno via per prime le più vecchie già finite. Il
  registro eventi tiene gli ultimi 10 000 eventi di ogni utente (`gq caps --max-events`): gli
  eventi di un utente non cancellano mai quelli di un altro, e i cambi di impostazione degli
  operatori restano.

Misure del 22 dicembre 2026 (script `scripts/footprint.py`, GPU finte, 60 s per fase; la modalità
sistema senza root e con un systemd finto, il cui costo vero non è compreso). "+ figli" aggiunge i
processi figli (`nvidia-smi`, helper):

| Fase | Privata: CPU | + figli | Memoria | Sistema: CPU | + figli | Memoria |
|---|---|---|---|---|---|---|
| Fermo | sotto 0,01 % | sotto 0,01 % | 23,1 MB | 0,02 % | 0,05 % | 23,3 MB |
| 8 job in corso + 50 in coda | 0,40 % | 2,28 % | 24,2 MB | 0,37 % | 2,08 % | 27,1 MB |
| Fermo di nuovo, dopo averli cancellati | 0,02 % | 0,02 % | 24,3 MB | sotto 0,01 % | sotto 0,01 % | 29,9 MB |

## Installazione (modalità sistema)

È la configurazione consigliata: un demone systemd per tutti.

**Debian e Ubuntu: il pacchetto** (provato su Ubuntu 22.04 e 24.04 e su Debian 12):

```sh
curl -fLO https://github.com/Danesed/gpuq/releases/latest/download/gpuq_all.deb
sudo apt install ./gpuq_all.deb
sudo usermod -aG gpuq alice     # facoltativo: alice può cambiare GPU e core condivisi
```

Gli stessi due comandi servono poi per aggiornare. `sudo apt remove gpuq` lo toglie: i job in
corso continuano, quelli in coda si perdono, la storia resta fino a `sudo apt purge gpuq`. Il
pacchetto subentra anche a un'installazione fatta con `install.sh`, coda compresa.

**Ogni distribuzione con systemd 248 o più recente: `install.sh`.** L'admin lancia una volta:

```sh
sudo ./install.sh --dry-run     # mostra ogni passo, non cambia niente
sudo ./install.sh
sudo usermod -aG gpuq alice     # facoltativo: alice può cambiare GPU e core condivisi
```

Poi si aggiorna con `sudo gq upgrade` (`--dry-run` mostra solo che cosa cambierebbe); con il
pacchetto `gq upgrade` rifiuta e dice che cosa fare.

**Un aggiornamento non perde job.** Si ferma e riparte solo il demone, per pochi secondi. I job
in corso sono unit systemd a parte: continuano, e il nuovo demone li ritrova. Quelli in coda e
in hold tengono ordine, priorità e dipendenze.

**A cosa serve root, e a nient'altro:** ad avviare ogni job come l'utente che l'ha inviato (un
wrapper fisso, avviato con un ambiente fisso, applica i limiti di `limits.conf` dell'utente e
cambia gruppi, gruppo e utente prima di leggere o eseguire qualcosa dell'utente), e a
fermare un job quando il proprietario (o un operatore) lo chiede. Root non apre mai file nella
tua home: file d'uscita, trigger e preferenze li legge un piccolo helper che gira come te, in un
servizio transitorio suo nella tua slice (in `gpuq.service` non gira mai niente di un utente,
e fermarlo ferma tutto il suo cgroup). Il demone sa chi lo chiama dal kernel (`SO_PEERCRED`),
mai da un nome scritto nella richiesta. I job non girano mai come root. Tutti i file del job
(log, file d'uscita, output) li scrive il job stesso, come te. Dettagli in [SECURITY.md](SECURITY.md).

`install.sh` scrive anche `/etc/gpuq/system`: finché esiste, se il demone non risponde `gq`
lo dice e non ripiega mai su una coda privata. Installa da una copia dei sorgenti che solo root
può cambiare: `install.sh` controlla ogni file, cartella e link dei sorgenti e ogni cartella
superiore, e rifiuta (anche con `--dry-run`) se qualcosa non è di root o è scrivibile da altri.

`/proc` con `hidepid`: il demone deve vedere i processi di ogni job. Su un host con
`hidepid=1` o `2` usa `hidepid=2,gid=GRUPPO` e aggiungi `SupplementaryGroups=GRUPPO` alla unit;
altrimenti il demone scrive un avviso all'avvio (non si rifiuta mai di partire per questo
controllo) e `gq doctor` spiega perché.

In modalità sistema ogni job parte come servizio systemd transitorio (`systemd-run`) nella
`gpuq-uUID.slice` del proprietario; la modalità privata non usa systemd. `uninstall.sh` toglie
sempre i file privati dei job (comandi, ambienti); `--purge` toglie anche il resto dello stato.

Limiti che proteggono il demone (operatori: `gq caps`): al massimo 256 KiB di comando e
ambiente per richiesta di invio (64 KiB per ogni altra richiesta), 4 KiB per campo di testo
(cartella, log, nome, trigger), 64 id per lista `--after`; per utente 1000 job in attesa di
partire (in coda, in hold, in attesa di un trigger o ancora in avvio; i job in corso non
contano), 5000 righe, 10 000 eventi e 64 MiB di file dei job, priorità sopra 100 solo per gli
operatori. Ogni colonna salvata ha un limite che il database stesso impone (per esempio 255
byte per il nome del comando). Ogni testo che arriva da un utente (richieste, file di uscita,
risposte degli helper) deve essere UTF-8 valido, senza surrogati isolati e senza NUL: un file
di uscita non valido chiude il job come FAILED "bad exit record". Fanno eccezione gli argomenti
del comando, i valori dell'ambiente e la cartella: gpuq accetta tutti i byte che accetta la
shell (tranne NUL), li porta al job senza cambiarli e nelle viste mostra come U+FFFD i byte che
non sono UTF-8. In una cartella il cui nome non è UTF-8, `--log`, `--when-file` e `--when-log`
relativi vanno dati come percorso assoluto. Un piano è controllato tutto
prima del lock di scrittura. Un piano rifiutato (per qualunque motivo) costa i suoi job da un
budget di 2000 per utente (10 al secondo in più). Se il
disco dello stato ha meno di 1 GiB libero (`GPUQ_MIN_FREE_MB`), nuovi job sono rifiutati solo
agli utenti che occupano stato (8 MiB o più); gli altri continuano. I file dei job finiti (tenuti 7 giorni per `gq retry`) lasciano posto ai
nuovi, dai più vecchi.

Gli utenti non devono fare altro: `gpuq CMD`, oppure `gq run …`. `gq doctor` dice quale
modalità è attiva.

## Modalità privata (un solo utente, senza root)

Senza installazione di sistema, `gq` e `gpuq` funzionano per **un solo utente**: la tua coda in
`~/.gpuq` (deve essere tua, permessi 0700) e un tuo piccolo scheduler, che `gq run` e `gpuq`
avviano da soli. I processi GPU degli altri li vede come memoria esterna, ma non si coordina con
le loro code. **Più utenti richiedono la modalità sistema (install.sh).** Non esiste più una
cartella condivisa: una cartella scrivibile da più utenti non si può rendere sicura.

Cosa può fare ognuno in modalità sistema:

| | I tuoi job | Job degli altri | GPU e core condivisi |
|---|---|---|---|
| Vedere | tutto | proprietario, nome, stato, priorità, GPU, memoria, core e orari (niente comando, cartella o log) | sì |
| Cancel, hold, release | sì | solo operatori | — |
| Set, move (rispetto ai tuoi job), retry, segnali | sì | no | — |
| Cambiare | — | — | root e gruppo `gpuq` (ogni modifica è registrata col nome) |

Un operatore può mostrare a tutti i dettagli completi: `gq details all`.

Le tue preferenze stanno in `~/.config/gpuq/prefs.json`: GPU di default, modo di default,
notifiche, tema della UI, e se hai già visto il tour. La storia appresa è per utente e per comando.

## Limiti

- Una sola macchina.
- gpuq non impone limiti di memoria sulla GPU: un job che usa più del dichiarato può togliere
  memoria agli altri. Riserva e apprendimento lo rendono raro; `--retry-oom` copre il resto per i
  comandi che possono girare due volte.
- La previsione è una stima: si fida delle durate e suppone che i processi esterni restino come sono.
- Niente quote né fair share (scelta voluta); solo i limiti che proteggono il demone (sopra).
- Le preferenze stanno sempre in `~/.config/gpuq/prefs.json` (non in `$XDG_CONFIG_HOME`).
- La modalità privata è per un solo utente. Lì un processo che si crea una sessione sua
  (`setsid`, un demone) esce dal job e `gq cancel` non lo ferma; la modalità sistema lo segue.
- Una porta libera data a un launcher è scelta a caso sopra 20000, fuori dall'intervallo
  effimero del kernel, e provata su tutti gli indirizzi.
- Testato con un `nvidia-smi` finto. Il cambio di utente verso un altro uid si può provare davvero
  solo con root (i test simulano un secondo utente per tutto il resto del percorso).
- Solo job GPU: un launcher solo CPU (`torchrun --nproc-per-node cpu`, `accelerate --cpu`) è
  rifiutato.
- Un job che non potrà mai entrare (più memoria per GPU di quanta ne abbia la GPU più grande
  ammessa, meno l'headroom) è rifiutato all'invio.
- Niente terminale (pty): il job scrive su file, quindi colori e barre di avanzamento possono
  mancare. stdin è `/dev/null` e non c'è controllo dei job della shell: Ctrl-Z (SIGTSTP),
  `fg` e `bg` non lo raggiungono.
- Un job finito senza processi vivi non resta mai RUNNING: `gq cancel` (proprietario o
  operatore) lo segna CANCELLED se non c'è più niente da segnalare, anche dopo un riavvio.
- Porte e picchi di memoria: controlli "al meglio" (vedi il README, Limits).
