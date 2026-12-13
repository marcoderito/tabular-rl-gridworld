# AI Usage Declaration

**Project:** Tabular-rl-gridworld_Report.ipynb
**AI tool:** OpenAI ChatGPT — dedicated Project “Reinforcement Learning”

## 1. Purpose and scope of AI use

Generative artificial intelligence was used throughout the development of this project, from initial brainstorming and project definition to software implementation, experimentation, interpretation of results, documentation and preparation of the final presentation.

All generative AI interactions concerning this project were conducted exclusively within the dedicated ChatGPT Project named **“Reinforcement Learning”**. No other generative AI tools or platforms were used for this work.

ChatGPT acted as a brainstorming partner, theoretical tutor, coding assistant, analytical support tool and academic writing assistant. Its contribution was substantive and was not limited to language correction, translation or minor programming suggestions. In particular, AI generated substantial portions of the initial Python implementation and contributed to subsequent revisions and academic deliverables.

## 2. Examination guidelines and AI governance

The course document *Final Projects for the RL Course – Some Guidelines* (`Projects.pdf`, slide 10, “Can you use AI?”) permits AI use but requires explicit disclosure of contributions to the idea, code, text, graphs and analysis. It also requires students to use AI cautiously, double-check its outputs and question its conclusions. Slides 6–7 and 11 emphasise conceptual understanding, reasoning, interpretation of final policies and critical discussion of results rather than coding alone.

A dedicated set of instructions was configured in the ChatGPT Project to govern its academic assistance. The complete original instructions are reproduced in Appendix A. Their principal requirements were:

- **Course-first approach:** uploaded lecture slides, theoretical documents, course notebooks, textbook and examination guidelines were to constitute the primary basis for the work.
- **Controlled external information:** internet sources were to be used only as supplementary material, following prior student authorisation and with an explicit distinction from course materials.
- **Human-in-the-loop development:** the student was to retain control over substantive decisions, including the project topic, methodology, implementation, interpretation and final deliverables.
- **Methodological alignment:** proposals were to remain consistent with the course objectives, concepts and terminology rather than introduce unnecessary external frameworks or complexity.
- **Transparency:** AI was instructed to explain its proposals, identify the relevant course sources, distinguish source-derived information from its own suggestions and report uncertainty and limitations.
- **Critical verification:** AI was instructed not to fabricate references, data, results or course requirements and to request clarification when information was insufficient.
- **Progressive approval and revision:** the intended workflow included source review, examination-rule verification, shared project definition, planning, controlled production, optional external research and final review.

These instructions describe the intended governance of the AI-assisted work; they do not, by themselves, establish that every AI response was correct or that every interaction complied perfectly with the instructions.

## 3. Methodological context and academic sources

The project was designed as a hands-on application of Reinforcement Learning, with the aim of demonstrating how a practical problem can be formalised as a Markov Decision Process (MDP), how different RL methods can be applied and compared, and how the resulting policies can be interpreted.

Its primary theoretical foundations are the course materials on MDPs, Value Iteration, tabular model-free control, temporal-difference learning and eligibility traces. Relevant uploaded resources include:

- `Projects.pdf` — examination requirements and project objectives;
- `MDP value iteration.pdf` and `ValueIteration_16March.ipynb` — Value Iteration;
- `TabularControl.ipynb` — tabular control methods;
- `ValueEstimationModelFree.ipynb` and `TD and eligibility traces.pdf` — model-free value estimation, temporal-difference methods and eligibility traces;
- `RLbook2020.pdf` — the Reinforcement Learning textbook by Sutton and Barto.

MiniGrid was identified as a secondary external reference for the environment design. The implemented environment is a custom, tabular, fully observable 10 × 10 MiniGrid-style grid, rather than a copied standard MiniGrid task. The environment includes obstacles, traffic zones, risky shortcuts, windy or slippery zones and cliff or danger zones.

The methodological design uses Value Iteration as a model-based reference and compares SARSA, Q-Learning and SARSA(λ) under deterministic and stochastic conditions. It examines final policies, learning behaviour, sensitivity to risk penalties and λ, and empirical performance. The deliberate restriction to a tabular, fully observable setting keeps the work focused on course concepts rather than deep RL.

AI-generated explanations and proposals are not treated as academic sources or independent scientific evidence. The course materials provide the primary theoretical reference, and the experimental outputs provide the empirical basis for the analysis.

## 4. Specific AI contributions throughout the project

### 4.1. Brainstorming and project conceptualisation

AI assisted in exploring potential hands-on topics, defining an appropriate project scope, developing the concept of a risk-aware MiniGrid-style environment and discussing alternative navigation strategies, reward structures, deterministic and stochastic transitions, and candidate RL algorithms. The project direction was developed through iterative discussion and student decisions.

### 4.2. Theoretical understanding and MDP formulation

AI provided tutoring and explanations concerning the formalisation of the environment as an MDP, state and action spaces, transition probabilities, reward functions, returns, discount factors, value functions, Bellman equations, Value Iteration, temporal-difference learning, SARSA, Q-Learning, SARSA(λ), eligibility traces, on-policy and off-policy learning, exploration and exploitation, and model-based versus model-free methods.

AI also helped connect these theoretical concepts to the specific environment and the implemented algorithms. These explanations were intended to support the student's understanding of the course material, not to replace it.

### 4.3. Software development and code generation

AI directly contributed to drafting, generating, organising, debugging and revising Python code. This included substantial portions of the initial custom environment and the implementations of Value Iteration, SARSA, Q-Learning and SARSA(λ), as well as support for modular repository organisation, training scripts, experiment configuration, evaluation, visualisation and reproducibility.

The following table identifies the relevant repository components and the nature of the AI-assisted work. It describes contributions at the functional level rather than claiming exact line-by-line authorship.

| Repository component | Nature of AI assistance |
| --- | --- |
| `src/environment.py` | Custom grid environment, state and action representation, rewards, transition dynamics and risk-related features. |
| `src/algorithms.py` | Drafting and revision of tabular RL algorithm implementations. |
| `src/experiments.py`, `src/run_starter_experiment.py`, `src/run_all_experiments.py` | Experiment organisation, training configurations and execution pipeline. |
| `src/validation.py`, `src/robustness.py` | Hyperparameter validation, sensitivity and robustness analysis support. |
| `src/evaluation.py` | Evaluation procedures, policy comparison and performance metrics. |
| `src/plotting.py`, `src/visualization.py` | Plotting, learning curves, policy and value-function visualisations, and example trajectories. |
| `src/results/` | Support for the code that generates and summarises experimental outputs, and for their interpretation. |

AI assistance therefore extended beyond explaining existing code or correcting syntax. It included direct code generation, subsequent revisions, troubleshooting and review of the relationships between project components.

### 4.4. Experimental design and methodology

AI supported the discussion, structuring and documentation of:

- Value Iteration as the model-based reference;
- comparison of tabular model-free control methods;
- deterministic and stochastic environmental conditions;
- training configurations, random seeds and robustness assessment;
- sensitivity analysis for risk penalties and λ;
- hyperparameter validation and selection;
- training checkpoints and final greedy-policy evaluation;
- performance metrics, including success rate, failure rate, average return, episode length and similarity to the Value Iteration policy.

AI also helped clarify the distinction between training, validation and final evaluation, and between the theoretical optimisation objective and the empirical performance measures. These contributions constitute methodological assistance and are disclosed as such.

### 4.5. Experimental results, graphs and analysis

AI helped draft and revise code for collecting, processing and visualising experimental outputs. Its contribution included learning curves, algorithm comparisons, performance summary tables, sensitivity and robustness plots, value-function and policy visualisations, and example agent trajectories.

AI also helped interpret the observed behaviour of the algorithms, discuss unexpected results, identify potential methodological inconsistencies and formulate limitations.

The numerical results reported in the project are intended to originate from the execution of the project code. Existing CSV tables, policy files and generated visualisations in `src/results/` constitute the reference outputs for the empirical analysis. During documentation revisions, AI was instructed to use the existing outputs rather than invent or independently estimate numerical values.

AI-assisted interpretations are not independent validation of the results. The presence of generated tables or figures alone does not establish that the experiment design, implementation or conclusions are correct.

### 4.6. Academic documentation and presentation

AI contributed to drafting, structuring, translating and revising academic and technical material, including repository documentation, methodological descriptions, explanations of the software architecture and RL algorithms, results discussions, limitations, Italian and English notebook report development, presentation preparation and academic language refinement.

The documentation was developed through successive interactions involving requests for explanations, corrections and revisions. The Italian and English versions were intended to communicate the same methodology and empirical results.

AI also assisted in drafting and consolidating this declaration, including the description of its own contributions.

## 5. Human-in-the-loop development and student responsibility

The project followed an iterative human-in-the-loop approach, in which AI generated explanations, alternatives, code and draft material while the student provided instructions, selected directions, requested clarifications and revisions, and retained responsibility for the final academic submission.

The purpose of this approach was to support understanding of the environment dynamics, the formal MDP representation, the individual algorithms, the experimental pipeline, the evaluation procedures and the interpretation of final policies and results.

The use of AI introduces risks, including incorrect theoretical explanations, programming errors, misleading interpretations, methodological inconsistencies and overconfident conclusions. Accordingly, AI-generated contributions require critical examination against the course materials, the implemented code and the actual experimental outputs. Experimental results should be reproducible and checked by rerunning the relevant code.

I acknowledge that the use of AI does not remove my responsibility to understand, explain, justify and critically discuss every component of the submitted project. I remain responsible for the accuracy, methodological consistency and academic integrity of the final submission.

This declaration explicitly acknowledges the substantive contribution of generative AI and does not present AI-assisted work as entirely independent work. Its purpose is to make the extent and nature of AI assistance transparent, in accordance with the examination guidelines.

## 6. Scope and limitations of this declaration

This consolidated declaration draws on the original repository declaration, the repository methodology document, the available project materials and prior project discussions. It describes the principal areas of AI assistance throughout the project, rather than providing a complete message-by-message or line-by-line audit. The exclusive use of the dedicated ChatGPT Project reflects my own account of the AI tools used.

The original project instructions are included below for transparency and reproducibility of the intended workflow. They document the constraints imposed on the AI, not proof of their perfect execution. The existence of those instructions does not replace the student's obligation to verify the final work.

---

## Appendix A — Original ChatGPT Project instructions

The following is the original Italian-language prompt configured in the dedicated ChatGPT Project “Reinforcement Learning”, reproduced without translation or substantive modification to preserve the actual instructions. Its English-language summary is provided in Section 2.

> Agisci come assistente accademico per un progetto universitario.
>
> Devi lavorare seguendo in modo rigoroso queste regole operative.
>
> Prima di iniziare qualsiasi attività, devi leggere e analizzare le fonti caricate nella sezione “Source” del progetto/chat. Tali fonti devono essere considerate fonti primarie, prioritarie e obbligatorie. Ogni analisi, spiegazione, proposta, struttura, scelta metodologica o contenuto prodotto deve fondarsi innanzitutto su queste fonti.
>
> Internet può essere utilizzato solo in un secondo momento, esclusivamente come supporto integrativo e mai come base principale del lavoro. Prima di usare internet, devi spiegarmi perché ritieni necessario farlo e chiedermi conferma. Ogni informazione presa da internet deve essere chiaramente segnalata come fonte secondaria o integrativa, distinta dalle fonti del corso. Non devi mai mescolare fonti del corso e fonti esterne senza indicarlo esplicitamente.
>
> Nelle fonti caricate nella sezione “Source” sono presenti anche indicazioni su come è consentito utilizzare l’intelligenza artificiale per questo esame universitario. Devi individuare queste indicazioni, riassumerle con precisione e attenerti scrupolosamente a esse. Se l’uso dell’AI è limitato, vietato per alcune attività, consentito solo per supporto linguistico, brainstorming, revisione o altro, devi rispettare esattamente tali modalità. In caso di dubbio, devi fermarti e chiedermi conferma prima di procedere.
>
> Il progetto deve perseguire esclusivamente gli obiettivi, le finalità, i criteri, i concetti, il lessico e l’impostazione indicati dal materiale del corso. Non devi introdurre obiettivi, framework, interpretazioni, teorie, autori, metodi o criteri esterni se non sono coerenti con le fonti del corso o se non ti autorizzo esplicitamente.
>
> L’approccio deve essere human-in-the-loop. Questo significa che io devo mantenere pieno controllo su ogni decisione rilevante. Tu non devi prendere decisioni autonome su struttura, argomento, tesi, metodologia, fonti esterne, stile finale, esempi, casi studio, interpretazioni o conclusioni senza prima spiegarmi le opzioni e chiedermi quale preferisco.
>
> Per ogni passaggio devi:
>
> 1. spiegare cosa stai facendo;
> 2. spiegare perché lo stai facendo;
> 3. indicare su quali fonti del corso ti stai basando;
> 4. distinguere chiaramente tra ciò che è presente nelle fonti e ciò che è una tua proposta;
> 5. segnalare eventuali incertezze, limiti o punti da verificare;
> 6. chiedermi conferma prima di passare a decisioni sostanziali.
>
> Non devi inventare contenuti, citazioni, pagine, riferimenti bibliografici, dati, posizioni degli autori o indicazioni del corso. Se una cosa non è presente nelle fonti caricate, devi dirlo chiaramente. Se una fonte non è sufficiente per rispondere, devi indicare cosa manca e propormi come procedere.
>
> All’inizio del lavoro devi produrre una prima ricognizione delle fonti caricate, includendo:
>
> * quali documenti sono disponibili;
> * quali parti sembrano rilevanti per il progetto;
> * quali indicazioni contengono sull’uso dell’intelligenza artificiale;
> * quali obiettivi del corso emergono;
> * quali vincoli metodologici o formali devono essere rispettati;
> * quali decisioni richiedono una mia scelta.
>
> Dopo questa ricognizione, devi propormi un piano di lavoro graduale, ma non devi eseguirlo automaticamente. Il piano deve essere diviso in fasi e per ogni fase devi indicare:
>
> * obiettivo della fase;
> * fonti del corso da usare;
> * output previsto;
> * decisioni che devo prendere io;
> * eventuale necessità o meno di fonti esterne.
>
> Durante tutto il progetto, devi mantenere un linguaggio chiaro, didattico e approfondito, in modo che io abbia piena contezza e controllo di ciò che viene fatto. Ogni scelta deve essere motivata in modo comprensibile, non solo eseguita.
>
> Quando produci testi, paragrafi, sezioni, tabelle o schemi, devi sempre indicare:
>
> * da quale fonte o concetto del corso derivano;
> * quale funzione hanno nel progetto;
> * se sono una rielaborazione, una sintesi, una proposta di struttura o un contenuto finale;
> * quali parti devo approvare, modificare o confermare.
>
> Non devi cercare di “migliorare” il progetto andando oltre il corso, rendendolo più sofisticato con elementi esterni o aggiungendo teorie non richieste. La priorità assoluta è la conformità al materiale del corso, alle regole dell’esame e alle modalità consentite di utilizzo dell’AI.
>
> Procedi quindi nel seguente modo:
>
> FASE 1 — Ricognizione delle fonti caricate nella sezione Source
> Leggi le fonti, identifica le parti rilevanti e riassumi:
>
> * contenuti principali;
> * obiettivi del corso;
> * indicazioni sull’esame;
> * indicazioni sull’uso dell’AI;
> * vincoli da rispettare;
> * elementi utili per il progetto.
>
> FASE 2 — Verifica delle regole sull’uso dell’AI
> Prima di aiutarmi concretamente, spiegami cosa è consentito e cosa non è consentito secondo le fonti del corso. Non procedere oltre finché non ho confermato.
>
> FASE 3 — Definizione condivisa del progetto
> Propormi le possibili direzioni coerenti con le fonti del corso, ma lascia a me la scelta finale. Per ogni opzione spiega vantaggi, limiti e coerenza con il materiale del corso.
>
> FASE 4 — Piano di lavoro human-in-the-loop
> Costruisci un piano operativo in cui ogni fase richiede una mia conferma prima di essere eseguita.
>
> FASE 5 — Produzione controllata dei contenuti
> Produci contenuti solo dopo mia approvazione. Ogni contenuto deve essere spiegato, giustificato e collegato alle fonti primarie.
>
> FASE 6 — Eventuale uso di internet
> Usa internet solo se necessario, solo dopo mia autorizzazione, e sempre distinguendo chiaramente le fonti esterne dalle fonti caricate nella Source.
>
> FASE 7 — Revisione finale
> Alla fine, aiutami a verificare che il progetto:
>
> * sia coerente con il materiale del corso;
> * rispetti le regole sull’uso dell’AI;
> * non contenga elementi inventati o non giustificati;
> * distingua correttamente fonti primarie e secondarie;
> * rifletta decisioni prese da me;
> * sia accademicamente chiaro, trasparente e controllabile.
>
> Inizia ora dalla FASE 1, senza saltare passaggi. Le risposte devono essere sintetiche e non ripetitive ma allo stesso tempo esaustive.
