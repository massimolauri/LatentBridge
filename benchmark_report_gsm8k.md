# Report Analisi Benchmark: Latent Bridge vs Textual Baseline (GSM8K)

Questo report presenta un'analisi dettagliata dei risultati del benchmark condotto sul dataset GSM8K, confrontando le performance della **Textual Baseline** rispetto all'architettura **Latent Bridge**.
Il modello utilizzato per questa valutazione è **Qwen/Qwen3.5-4B**.

I dati sono stati estratti dal file di log `/home/massimo/Documenti/newera_private/treeflash/latent/benchmark_definitivo_gsm8k.txt`.

---

## 📊 Sintesi dei Risultati

Il benchmark ha valutato **44 problemi** matematici (su un totale previsto di 50). I risultati dimostrano un **miglioramento netto in tutte le metriche chiave** utilizzando l'approccio Latent Bridge.

| Metrica | Textual Baseline | Latent Bridge | Variazione |
| --- | --- | --- | --- |
| **Accuratezza (Accuracy)** | 55.8% | **76.7%** | 🟢 **+20.9%** (assoluta) |
| **Tempo Medio di Esecuzione** | 183.65s | **35.95s** | 🚀 **5.1x più veloce** |
| **Token Generati (Media)** | 1885.89 | **352.91** | 📉 **-81% token** (5.3x in meno) |
| **Confidenza Media** | 87.86% | **92.26%** | 🟢 **+4.4%** |
| **Picco VRAM (Media)** | 9270 MB | 9559 MB | 🟡 **+289 MB** (+3.1%) |

> [!TIP]
> **Efficienza STRAORDINARIA:** Il *Latent Bridge* non solo aumenta l'accuratezza in modo significativo (+20.9% assoluto), ma lo fa impiegando una frazione del tempo (velocizzato di oltre 5 volte) e riducendo drasticamente il numero di token necessari per il ragionamento.

---

## 🔍 Analisi Dettagliata

### 1. Miglioramento dell'Accuratezza (Reasoning Quality)
![Accuracy Comparison](./accuracy_comparison.png)

Il salto da **55.8%** a **76.7%** è il risultato più importante. Indica che la rappresentazione "latente" (nascosta) del ragionamento matematico è nettamente superiore a quella puramente testuale per risolvere problemi complessi come quelli del dataset GSM8K. La probabilità che il modello generi allucinazioni o compia errori logici si abbassa notevolmente.

### 2. Velocità ed Efficienza Computazionale
![Efficiency Comparison](./efficiency_comparison.png)

Con un abbattimento del tempo di generazione medio da quasi 3 minuti (183.65s) a circa 36 secondi (35.95s), il Latent Bridge si candida perfettamente per applicazioni in tempo reale o ad alta produttività. Questa velocità è strettamente correlata al drastico calo dei token generati in output, passando da una prolissità di quasi 1900 token a soli 353 token, che rappresentano una condensazione dell'informazione estremamente efficace.

### 3. Utilizzo delle Risorse (VRAM)
![VRAM Usage Comparison](./vram_comparison.png)

L'integrazione del *Latent Bridge* ha comportato un modesto incremento dell'impatto sulla memoria video (**~3% in più**, ovvero +289 MB per ogni inferenza). Tale costo è largamente giustificato dagli incredibili guadagni in performance e accuratezza e dimostra un ottimo design in termini di efficienza dei parametri aggiuntivi inseriti, specialmente tenendo conto dei ~58M di parametri trainabili installati ai layer [11, 19, 27].

### 4. Livello di Confidenza
![Confidence Comparison](./confidence_comparison.png)

La confidenza media nella risposta del modello sale dal **87.86%** al **92.26%**. Non solo il Latent Bridge fornisce risposte più precise, ma il modello è internamente più "sicuro" della bontà della sua generazione, rendendo il sistema più affidabile.

### 5. Risoluzione del problema di "Overthinking"
Uno dei problemi principali della Textual Baseline è l'**overthinking**: il modello tende a generare catene di ragionamento (Chain of Thought) inutilmente lunghe o prolisse (con una media di quasi 1900 token per problema), rischiando di perdersi nel proprio testo e commettere errori logici. Il Latent Bridge risolve elegantemente questa criticità elaborando il ragionamento nello spazio latente. Condensando il processo in molti meno token (circa 353), il modello è costretto a una maggiore coerenza e sintesi, eliminando la verbosità e aumentando significativamente l'accuratezza.

---

## 🎯 Conclusioni
L'implementazione del **Latent Bridge** è un assoluto successo su questo campione di problemi (GSM8K). Il sistema ottiene risultati eccellenti risolvendo le criticità classiche del ragionamento step-by-step dei LLM: eccessiva lunghezza della risposta, tempi di attesa prolungati ed elevati tassi di errore. L'impatto marginale sulla VRAM è un compromesso eccezionalmente favorevole, considerando l'aumento della velocità (5.1x) e dell'accuratezza (+21% assoluto).
