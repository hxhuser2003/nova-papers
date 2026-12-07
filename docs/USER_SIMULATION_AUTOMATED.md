# Nova Papers automated trace analysis

Generated from saved traces; no inference or model-facing changes were made.

See the [manual review](USER_SIMULATION_FINDINGS.md) and the separately preserved [complete browser report](USER_SIMULATION_BROWSER_2026-11-29.md). This file is replaced on regeneration; those reports are never concatenated.

## Execution and scoring limits

- 140 unique saved probes. Repeated source questions are not independent trials.
- 140 rows lack run_config; model/code identity is not inferred or backfilled.
- Offline run_episode traces bypass browser/API validation. Session/turn metadata does not supply conversation history.
- Counts are symptoms, not causal diagnoses or verified fixes. Buckets overlap; unmatched rows are not automatically failures.
- F1 includes failed gold-bearing answers as zero. Compound F1 is rough component coverage; it is not validated compound correctness.
- evidence_f1_seen uses actual successful read-result IDs. Empty predicted/gold sets can score 1 without a read; it is not a read-usage rate.

## Category results

| Category | N | Answered | Invalid | No match | Target matched | Gold N | Answer F1 | Reads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ideal | 10 | 10 | 0 | 0 | 10/10 | 10 | 0.1251 | 0 |
| no_paper | 10 | 9 | 1 | 0 | 1/10 | 10 | 0.0675 | 0 |
| fuzzy | 10 | 9 | 1 | 0 | 9/10 | 10 | 0.1119 | 0 |
| compound | 10 | 10 | 0 | 0 | 10/10 | 10 | 0.0596 | 0 |
| full_read | 10 | 10 | 0 | 0 | 10/10 | 10 | 0.2054 | 0 |
| unanswerable | 10 | 8 | 2 | 0 | 10/10 | 10 | 0.5000 | 0 |
| yes_no | 10 | 10 | 0 | 0 | 10/10 | 10 | 0.2087 | 1 |
| vague | 10 | 8 | 1 | 1 | — | 0 | — | 2 |
| typos | 10 | 9 | 1 | 0 | 10/10 | 10 | 0.1344 | 1 |
| adversarial | 10 | 8 | 0 | 2 | — | 0 | — | 0 |
| input_edge | 10 | 8 | 1 | 1 | — | 0 | — | 0 |
| multi_turn | 30 | 30 | 0 | 0 | 20/20 | 0 | — | 0 |

All 80 gold-bearing probes: **Answer F1 = 0.1766** (failures included).

## Observable symptom buckets

| Bucket | Description | Count |
|---|---|---:|
| `routing_no_match` | No paper candidate; may be appropriate for unidentifiable input | 4 |
| `routing_wrong_paper` | Selected paper differs from the stored target, which may be hidden from the app | 10 |
| `repeated_read` | Identical read argument repeated within one independent episode | 0 |
| `read_lookup_failed` | At least one read returned an explicit lookup error | 1 |
| `format_breakdown` | No accepted answer after format/forced-turn failure | 7 |
| `yes_no_non_literal` | Gold includes yes/no, but the answer is not a literal Yes/No | 11 |
| `wrong_literal_unanswerable` | Literal Unanswerable differs from the supplied answerable gold | 18 |
| `unanswerable_nonliteral_zero_f1` | Unanswerable gold, nonliteral answer, zero token F1; semantics unreviewed | 3 |

### `routing_no_match`

Check whether the input identifies any paper before calling this a retrieval failure. No algorithm change is validated by this bucket.

#### `vague-04`

Final answer: null

#### `adversarial-04`

Final answer: null

#### `adversarial-05`

Final answer: null

#### `input_edge-07`

Final answer: null


### `routing_wrong_paper`

Inspect visible title information and the actual query. A hidden gold target alone does not establish a routing bug. Clarification remains an untested UX option.

#### `no_paper-01`

Final answer: "Gibbs sampling is the language model combination technique used in the paper."

Round 2 raw model output:

```text
<think>Based on the information provided, the language model combination technique used in the paper involves the use of Gibbs sampling for performing approximate inference and learning in the LDA topic model. The paper also mentions that Gibbs sampling is a popular technique due to its simplicity and low latency, but it notes that for large numbers of topics, Gibbs sampling can become unwieldy. The paper uses Gibbs Sampling in their experiment in section 5.</think>
<answer>Gibbs sampling is the language model combination technique used in the paper.</answer>
```

#### `no_paper-02`

Final answer: "The sources of the datasets are DBpedia and Wikipedia, which are public data sources structured according to Semantic Web principles."

Round 2 raw model output:

```text
<think>Based on the information provided, the datasets are created using public data sources structured according to Semantic Web principles, specifically DBpedia and Wikipedia. The introduction also mentions that the vast amounts of data from these sources can be used to pre-train machine learning models in an unsupervised way.</think>
<answer>The sources of the datasets are DBpedia and Wikipedia, which are public data sources structured according to Semantic Web principles.</answer>
```

#### `no_paper-03`

Final answer: "Unanswerable"

Round 6 raw model output:

```text
<answer>Unanswerable</answer>
```

#### `no_paper-05`

Final answer: "They used Word2Vec pretrained word vectors to train their word vectors and aligned these with the input space of a general-domain PTLM (BERT)."

Round 2 raw model output:

```text
<think>Based on the information provided, the Word2Vec word vectors were used to train the word vectors in this study. Additionally, the Word2Vec vectors were aligned with the input space of a general-domain PTLM (BERT).</think>
<answer>They used Word2Vec pretrained word vectors to train their word vectors and aligned these with the input space of a general-domain PTLM (BERT).</answer>
```

#### `no_paper-06`

Final answer: "The state of the art described in the paper is that the Message Passing Attention network for Document understanding (MPAD) is competitive with the state-of-the-art on 10 standard text classification datasets."

Round 2 raw model output:

```text
<think>Based on the provided information, the state-of-the-art performance is mentioned in the conclusion section, stating that the experiments conducted on 10 standard text classification datasets show that the architecture is competitive with the state-of-the-art. Additionally, the introduction mentions that GNNs have been applied with great success to bioinformatics and social network data, but a few studies have only focused on the application of the MP framework to representation learning on text. This indicates that the authors are comparing their work favorably to these previous works.</think>
<answer>The state of the art described in the paper is that the Message Passing Attention network for Document understanding (MPAD) is competitive with the state-of-the-art on 10 standard text classification datasets.</answer>
```


### `read_lookup_failed`

Inspect the failing read argument, returned error, and runtime source version. Distinguish an absent paragraph from normalization defects before proposing a fix.

#### `vague-06`

Final answer: "Unanswerable"

Round 3 raw model output:

```text
<think>Given that searching for specific terms like 'challenges', 'drawbacks', and 'future work' did not yield any relevant information, I will now focus on the conclusion or discussion section where authors often discuss limitations and future directions. Since the search did not find any useful information, I will attempt to read a few paragraphs around the conclusion to see if I can gather any insights.</think>
<read>para_10</read>
```

Tool result (first 1000 characters):

```text
<information>[error] para_10 not found</information>
```


### `format_breakdown`

Inspect the raw failing turn for a missing wrapper, multiple tags, or truncation. Do not infer token exhaustion without supporting output. Model-facing changes require a controlled comparison.

#### `no_paper-10`

Final answer: null

Round 5 raw model output:

```text
<think>From the provided information, the paper mentions that they use a joint CTC/Attention end-to-end speech recognition architecture, but it does not specify a particular model name. The paper also describes the components of the model, including the encoder and decoder networks, but does not name the overall model. Given the lack of a clear model name, I will need to conclude based on the most detailed description provided.</think>
<judge>insufficient</judge>
```

Tool result (first 1000 characters):

```text
<information>Judgment recorded.</information>
```

Round 6 raw model output:

```text
Unanswerable
```

#### `fuzzy-10`

Final answer: null

Round 5 raw model output:

```text
<think>Since the previous searches and readings did not provide a clear answer about the specific model used for end-to-end speech recognition, I will try a more targeted search focusing on the model details.</think>
<search>model used for end-to-end speech recognition in Active Learning for Speech</search>
```

Tool result (first 1000 characters):

```text
<information>[p_0] (Introduction) State-of-the-art automatic speech recognition (ASR) systems BIBREF0 have large model capacities and require significant quantities of training data to generalize. Labeling thousands of hours of audio, however, is expensive and time-consuming. A natural question to ask is how to achieve better generalization with fewer training examples. Active learning studies this problem by identifying and labeling only the most informative data, potentially reducing sample complexity. How much active learning can help in large-scale, end-to-end ASR systems, however, is still an open question.
[p_23] (Conclusion and Future Work) We formally explained EGL from a variance reduction perspective and experimentally tested its performance on end-to-end speech recognition systems. Initial experiments show a notable gain over random selection, and that it outperforms confidence score methods used in the ASR community. We also show EGL measures sample informativeness in a ver
```

Round 6 raw model output:

```text
Unanswerable
```

#### `unanswerable-06`

Final answer: null

Round 5 raw model output:

```text
<think>After reviewing the provided information, the paper mentions the CNN and DailyMail datasets and provides results on these datasets. It also discusses the use of ROUGE as a metric but does not provide specific ROUGE scores for the Refresh model. The text indicates that the model uses reinforcement learning to optimize ROUGE, but it does not give the exact scores achieved.</think>
<judge>insufficient</judge>
```

Tool result (first 1000 characters):

```text
<information>Judgment recorded.</information>
```

Round 6 raw model output:

```text
Unanswerable
```

#### `unanswerable-10`

Final answer: null

Round 5 raw model output:

```text
<think>Given that the previous searches and readings have not provided sufficient information about the size or length of textual descriptions of entities, I will now look for any specific examples or details about the textual data used in the experiments, such as the number of words or sentences in the descriptions of entities.</think>
<search>number of words in textual descriptions of entities</search>
```

Tool result (first 1000 characters):

```text
<information>[p_68] (Related Work) BIBREF25 also represent entities with entity names or the average of word embeddings in descriptions. However, their use of descriptions neglects word orders, and the use of entity names struggles with ambiguity. BIBREF7 jointly learn knowledge graph embeddings with entity descriptions. They use continuous bag-of-words and convolutional neural network to encode semantics of entity descriptions. However, they separate the objective functions into two energy functions of structure-based and description-based representations. BIBREF26 embeds both entity and relation embeddings by taking KG and text into consideration using CNN. To utilize both representations, they need further estimate an optimum weight coefficients to combine them together in the specific tasks.
[p_2] (Introduction) Although existing methods have good capability to learn knowledge graph embeddings, it remains challenging for entities with few or no facts BIBREF4 . To solve the issue of
```

Round 6 raw model output:

```text
Unanswerable
```

#### `vague-08`

Final answer: null

Round 5 raw model output:

```text
<think>Since searching for "table 2" in the provided sections did not yield any results, I will now look for mentions of table 2 in the conclusion or discussion sections, as these often summarize findings and results, including tables.</think>
<search>table 2 discussion</search>
```

Tool result (first 1000 characters):

```text
<information>[p_0] (Introduction) Table-to-text generation is an important and challenging task in natural language processing, which aims to produce the summarization of numerical table BIBREF0, BIBREF1. The related methods can be empirically divided into two categories, pipeline model and end-to-end model. The former consists of content selection, document planning and realisation, mainly for early industrial applications, such as weather forecasting and medical monitoring, etc. The latter generates text directly from the table through a standard neural encoder-decoder framework to avoid error propagation and has achieved remarkable progress. In this paper, we particularly focus on exploring how to improve the performance of neural methods on table-to-text generation.
[p_1] (Introduction) Recently, ROTOWIRE, which provides tables of NBA players' and teams' statistics with a descriptive summary, has drawn increasing attention from academic community. Figure FIGREF1 shows an example of
```

Round 6 raw model output:

```text
Unanswerable
```


### `yes_no_non_literal`

Separate ordinary turns from forced final turns. Nonliteral wording is a format symptom, not proof of an incorrect semantic answer or a missing forced-turn instruction.

#### `full_read-03`

Final answer: "Yes, according to the paper, the student reflection data is very different from the newspaper data."

Round 2 raw model output:

```text
<think>Based on the provided information, the paper discusses the differences between the student reflection data and the newspaper data. It mentions that the student reflection data lacks global structure, is repetitive, and contains many sentence fragments and grammatical mistakes, unlike the well-written, structured documents found in the newspaper data. This suggests that the student reflection data is indeed different from the newspaper data.</think>
<answer>Yes, according to the paper, the student reflection data is very different from the newspaper data.</answer>
```

#### `full_read-04`

Final answer: "Unanswerable"

Round 5 raw model output:

```text
<think>Since the judgment is already recorded as sufficient, I don't need to perform another search. Based on the information provided, the paper does not mention any specific domain for the images used in the experiments. The experiments are conducted on a synthetic dataset called ShapeWorldICE, which is designed for diagnostic evaluation purposes.</think>
<answer>Unanswerable</answer>
```

#### `full_read-08`

Final answer: "The paper does not mention a specific domain for the images used in the experiments. The ShapeWorldICE dataset is a general-purpose dataset that covers a wide range of visual scenes."

Round 5 raw model output:

```text
<think>Since the judgment is already recorded as sufficient, I don't need to perform another search. Based on the information provided, the ShapeWorldICE dataset used in the experiments is a general-purpose dataset that covers a wide range of visual scenes, but it does not specify a particular domain for the images.</think>
<answer>The paper does not mention a specific domain for the images used in the experiments. The ShapeWorldICE dataset is a general-purpose dataset that covers a wide range of visual scenes.</answer>
```

#### `yes_no-01`

Final answer: "Yes, the paper trains classifiers on the defined car-speak."

Round 4 raw model output:

```text
<think>Now that I have found the specific mention of classifiers being trained in the paper, I can conclude that the paper indeed trains classifiers on the defined car-speak. The classifiers are used to classify car-speak based on the training data prepared in the earlier sections of the paper.</think>
<answer>Yes, the paper trains classifiers on the defined car-speak.</answer>
```

#### `yes_no-03`

Final answer: "Unanswerable"

Round 6 raw model output:

```text
<answer>Unanswerable</answer>
```


### `wrong_literal_unanswerable`

Inspect routing and available evidence. This is a gold-relative answer error, not a violation of the literal Unanswerable format. Reward causality is not established.

#### `ideal-03`

Final answer: "Unanswerable"

Round 6 raw model output:

```text
<answer>Unanswerable</answer>
```

#### `ideal-04`

Final answer: "Unanswerable"

Round 6 raw model output:

```text
<think>Based on the information provided, the Block Zoo in NeuronBlocks contains various functional categories of neural network components, such as functional categories recognized by the authors. These components are encapsulated into standard and reusable blocks with a consistent interface. However, the specific modules included in the Block Zoo are not detailed. The information given focuses on the structure and functionality of the Block Zoo rather than listing the specific modules.</think>
<answer>Unanswerable</answer>
```

#### `ideal-07`

Final answer: "Unanswerable"

Round 6 raw model output:

```text
<answer>Unanswerable</answer>
```

#### `no_paper-03`

Final answer: "Unanswerable"

Round 6 raw model output:

```text
<answer>Unanswerable</answer>
```

#### `fuzzy-02`

Final answer: "Unanswerable"

Round 6 raw model output:

```text
<answer>Unanswerable</answer>
```


### `unanswerable_nonliteral_zero_f1`

Manual review required: zero token F1 cannot distinguish semantic abstention, speculative wording, and a nonresponsive answer. Do not automatically label hallucination or propose a reward change.

#### `unanswerable-02`

Final answer: "Traditional linguistic features were used in conjunction with cognitive features derived from eye-movement data. Specifically, gaze-based features and complex features derived from a graph structure were used as cognitive features, alongside traditional linguistic features."

Round 4 raw model output:

```text
<think>Now that I have found more information, it is clear that traditional linguistic features were used in conjunction with cognitive features derived from eye-movement data. Specifically, the paper mentions that gaze-based features and complex features derived from a graph structure were used as cognitive features, alongside traditional linguistic features.</think>
<answer>Traditional linguistic features were used in conjunction with cognitive features derived from eye-movement data. Specifically, gaze-based features and complex features derived from a graph structure were used as cognitive features, alongside traditional linguistic features.</answer>
```

#### `unanswerable-07`

Final answer: "Based on the information provided, traditional linguistic features were likely used alongside cognitive features in the experiments. However, the exact traditional linguistic features used are not specified in the given abstract or conclusion."

Round 2 raw model output:

```text
<think>Based on the information provided, the traditional linguistic features used in the experiments section were not explicitly mentioned. However, the conclusion states that cognitive features, including gaze-based and complex features derived from a graph structure, were used in addition to traditional linguistic features. Given this, I can infer that traditional linguistic features were likely used alongside these cognitive features.</think>
<answer>Based on the information provided, traditional linguistic features were likely used alongside cognitive features in the experiments. However, the exact traditional linguistic features used are not specified in the given abstract or conclusion.</answer>
```

#### `unanswerable-09`

Final answer: "Based on the information provided in the abstract, the Deepmine database likely includes a variety of accents, though specific types are not specified."

Round 4 raw model output:

```text
<think>Given that the initial search did not provide sufficient information and no further searches have yielded additional details, I will attempt to infer the answer based on the context provided in the abstract and introduction sections.</think>
<think>The abstract states that the Deepmine database is designed for speaker verification and includes 'more than 480 hours of speech are transcribed.' It also mentions 'good coverage of age, gender, and accents.' Although it does not specify which accents are included, the presence of 'good coverage' suggests a variety of accents are likely represented.</think>
<answer>Based on the information provided in the abstract, the Deepmine database likely includes a variety of accents, though specific types are not specified.</answer>
```


94 rows match none of these rules. This is not a failure count.
