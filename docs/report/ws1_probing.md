## Abstract

We examine how universal part-of-speech (UPOS) tags can be decoded across layers of frozen BERT and GPT-2 on the English Web Treebank. For current-word UPOS, linear probe accuracy reaches 95.19% in BERT and 93.44% in GPT-2. Selectivity, measured as the accuracy difference between UPOS and a word-type control task, peaks several layers later in both models. Next-word UPOS accuracy reaches 82.96% in BERT, which can attend to the target word, and 52.73% in GPT-2, which has access only to the prefix. Randomly initialized backbones yield substantially lower selectivity. A multilayer perceptron improves peak current-word accuracy slightly, but its larger gains on the control task reduce selectivity at every layer.

## Introduction

### Layer-wise decoding of grammatical categories

Supervised probing measures which linguistic properties can be recovered from a model's hidden states. We use UPOS tagging to study how grammatical categories become accessible across layers of two frozen language models. The current-word task traces how decodability changes with depth. The next-word task examines representations with different access to context, using bidirectional BERT and causal GPT-2. We compare both models with embedding-layer and random-initialization baselines, then examine whether a higher-capacity probe improves accuracy on the linguistic task relative to a matched control.

## Background

### Control tasks and baselines in linguistic probing

Hewitt and Liang (2019) introduced word-type control tasks to test how well a probe can learn arbitrary labels from representations that retain lexical identity. They define selectivity as the difference in accuracy between the linguistic task and its control. Zhang and Bowman (2018) showed that untrained representations can support syntactic classification when word identity is recoverable. Cao et al. (2021) found that resetting BERT's encoder and embeddings reduced part-of-speech probing accuracy. Together, these studies motivate evaluating pretrained contextual representations alongside non-contextual and untrained baselines.

Alammar (2021) assesses part-of-speech decodability across BERT layers using hidden states and word-type controls. Li et al. (2022) compare linear and nonlinear probes for GPT-2 and show that control-task performance can depend on the underlying representation. These studies provide qualitative points of comparison for our layer profiles and probe architectures under different datasets and fitting procedures.

## Method

### Probe architectures and evaluation metrics

For each word $w_i$ at layer $l$, we extract a representation $h_i^{(l)}$ from a frozen backbone and fit a separate classifier at each layer. At $l=0$, the representation is the embedding output before the first Transformer block. The linear probe uses $L_2$-regularized multinomial logistic regression. The nonlinear probe is a multilayer perceptron (MLP) with one hidden layer of 256 ReLU units. For both probes, feature standardization uses statistics estimated on the training data.

Following Hewitt and Liang (2019), we fit a separate control probe with the same architecture and examples as the corresponding UPOS probe. Each case-sensitive word form receives a fixed random tag drawn from the empirical UPOS frequency distribution over tokens in the full training split. Forms unseen during training receive a deterministic draw from the same distribution using a seed derived from the form. Both models share these assignments. The control label is indexed by the current word in current-word UPOS and by the next word in next-word UPOS. At layer $l$, we compute selectivity as

$$
S_l = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{control}}(l).
$$

We report relative depth $\tau_l = l/L$, where $L$ is the number of Transformer blocks. The normalized center of gravity is the mean relative depth weighted by positive selectivity.

$$
\mathrm{CoG}_{\mathrm{norm}} =
\frac{\sum_{l=1}^{L} \tau_l \max(S_l,0)}
     {\sum_{l=1}^{L} \max(S_l,0)}.
$$

We exclude layer 0 and clip negative values only when computing the center of gravity. Layer-wise selectivity retains its sign. To assess how accuracy changes after contextual processing, we compare each layer with the embedding-layer baseline under the same initialization. To assess the contribution of pretrained weights, we retain each architecture and tokenizer, randomly initialize the backbone including its embeddings, and train new probes on the resulting frozen representations.

## Experimental analysis

### Probing Tasks

#### Current-word and next-word UPOS

Given $h_i^{(l)}$, the current-word probe predicts the gold tag of $w_i$, and the next-word probe predicts the gold tag of $w_{i+1}$. Both targets use the 17-category UPOS inventory. The next-word task excludes sentence-final positions. BERT's bidirectional attention allows $h_i^{(l)}$ to incorporate $w_{i+1}$ in contextual layers. GPT-2's causal attention restricts the representation to the input prefix ending at the selected subword of $w_i$.

### Experimental settings

#### Data, models, and probe training

We use the official training, development, and test splits of the English Web Treebank (EWT) from Universal Dependencies v2.19. BERT (`bert-base-cased`) and GPT-2 (`gpt2`) each contain 12 Transformer blocks with a hidden size of 768. We extract the first-subword representation for both backbones in the current-word task and for BERT in the next-word task. For GPT-2 in the next-word task, we extract the last-subword representation so that its contextual layers can incorporate the full current word.

We use seed 42 for sampling, control-label assignment, and model and probe initialization where applicable. Each probe is trained on 50,000 examples, with the same sample across layers and within each task–control pair. We select the linear probe's inverse regularization strength $C$ from $\{0.01, 0.1, 1, 10\}$ by development accuracy. We train the MLP with AdamW at a learning rate of $10^{-3}$, a batch size of 512, and zero weight decay. Training runs for at most 50 epochs, with early stopping after five epochs without improvement and restoration of the parameters with the highest development accuracy. Test accuracy is computed over 25,094 current-word examples and 23,017 next-word examples. We evaluate the random-weight and MLP comparisons on current-word UPOS.

### Results

#### Depth profiles, baseline comparisons, and probe capacity

**Peak test accuracy, peak selectivity, and normalized center of gravity for linear probes on pretrained representations.** Parentheses indicate the layer at which each maximum occurs.

| Task | Model | Best accuracy (layer) | Maximum selectivity (layer) | $\mathrm{CoG}_{\mathrm{norm}}$ |
| --- | --- | ---: | ---: | ---: |
| Current word | BERT | 95.19% (6) | 0.3818 (11) | 0.5977 |
| Current word | GPT-2 | 93.44% (8) | 0.3609 (12) | 0.5943 |
| Next word | BERT | 82.96% (6) | 0.4432 (6) | 0.5462 |
| Next word | GPT-2 | 52.73% (11) | 0.2459 (9) | 0.5683 |

For current-word UPOS, selectivity peaks later than accuracy in both models. Between BERT's accuracy maximum at layer 6 and its selectivity maximum at layer 11, task accuracy decreases from 95.19% to 94.33%, while control accuracy decreases from 63.38% to 56.15%. GPT-2 follows the same pattern between layers 8 and 12, with task accuracy declining from 93.44% to 91.44% and control accuracy from 61.98% to 55.35%. The larger decline on the control task accounts for the increase in selectivity. The normalized centers of gravity are similar across models despite the difference in peak layers.

> **Figure placeholder.** Current-word UPOS accuracy, control accuracy, and selectivity by relative depth. Path `docs/results/figures/ws1/bert_vs_gpt2__ewt__ewt__seed42__upos_curves.png`.

For next-word UPOS, BERT reaches 80.56% accuracy by layer 2. Its selectivity is nearly identical at layers 6 and 7. GPT-2 improves more gradually, reaching its selectivity maximum at layer 9 and its accuracy maximum at layer 11. The higher next-word selectivity in BERT shows that its accuracy advantage persists after accounting for performance on the matched control. BERT's access to the target word remains a difference in the information available to the two models.

> **Figure placeholder.** Next-word UPOS accuracy, control accuracy, and selectivity by relative depth. Path `docs/results/figures/ws1/bert_vs_gpt2__ewt__ewt__seed42__upos_next_curves.png`.

Pretrained layer-0 accuracy is 87.23% for BERT and 88.39% for GPT-2. The best contextual layers improve on these baselines by 7.97 and 5.05 percentage points, respectively, based on unrounded scores. With random initialization, test accuracy falls from 74.45% to 70.80% between layers 0 and 12 in BERT and from 74.28% to 62.15% in GPT-2. The random backbones reach maximum selectivities of 0.0173 and 0.0205, respectively, compared with 0.3818 and 0.3609 for the pretrained backbones.

> **Figure placeholder.** Pretrained and random-weight current-word UPOS accuracy, with layer-0 references. Path `docs/results/figures/ws1/bert_vs_gpt2__ewt__ewt__seed42__upos_baselines.png`.

The MLP raises peak current-word accuracy to 95.80% for BERT and 93.85% for GPT-2, with both maxima at layer 8. At each model's shared selectivity peak (BERT layer 11 and GPT-2 layer 12), the MLP improves task accuracy by 0.85 percentage points. Control accuracy rises by 13.24 points for BERT and 11.88 for GPT-2, yielding lower selectivity for the MLP. This reduction holds at all 13 measured layer indices in both models. The appendix gives the layer-matched scores.

> **Figure placeholder.** Linear and MLP current-word UPOS accuracy, control accuracy, and selectivity. Path `docs/results/figures/ws1/bert_vs_gpt2__ewt__ewt__seed42__upos_linear_vs_mlp.png`.

## Discussion

### Interpreting layer-wise selectivity and context access

The separation between accuracy and selectivity peaks in BERT is consistent with the hidden-state results of Alammar (2021), who uses a different evaluation protocol. The comparison with random backbones supports the contribution of pretrained weights to selectivity. The relatively high layer-0 accuracies also suggest that embedding representations already contain cues associated with UPOS, such as lexical identity. An improvement over layer 0 measures the benefit of contextual-layer features under the probe and leaves open which cues drive the gain.

The MLP results are qualitatively consistent with Li et al. (2022), who observe a larger gain in control accuracy than in part-of-speech accuracy for GPT-2 probes on OntoNotes. Control accuracy reflects both probe capacity and the accessibility of word identity in the representation. The selectivity ranking therefore applies to the two fitted probe architectures and the specific word-type control used here.

The next-word comparison is asymmetric because only BERT has access to the target word. Differences in tokenization, pooling, and pretraining also limit attribution of the observed gap to attention direction alone. In the current-word task, first-subword pooling can limit the lexical evidence available to GPT-2 when a word is split into multiple subwords. All layer maxima are descriptive estimates from one seed and one test treebank.

## Conclusions

**Probing**

Linear probes achieve their highest current-word selectivity near the final layers of BERT and GPT-2. Next-word UPOS is more readily decoded from BERT under bidirectional attention, while GPT-2 shows a gradual improvement using only the prefix. The linear probe is more selective than the MLP throughout the network in the current-word task. Repeating the study with multiple seeds and matched context access would help assess the stability of these depth profiles and the contribution of target-word visibility.

## References

- Alammar, J. (2021). Ecco: An Open Source Library for the Explainability of Transformer Language Models. ACL-IJCNLP System Demonstrations. [ACL Anthology](https://aclanthology.org/2021.acl-demo.30/)
- Cao, S., Sanh, V., & Rush, A. M. (2021). Low-Complexity Probing via Finding Subnetworks. NAACL-HLT. [ACL Anthology](https://aclanthology.org/2021.naacl-main.74/)
- Hewitt, J., & Liang, P. (2019). Designing and Interpreting Probes with Control Tasks. EMNLP-IJCNLP. [ACL Anthology](https://aclanthology.org/D19-1275/)
- Li, J., Cotterell, R., & Sachan, M. (2022). Probing via Prompting. NAACL-HLT. [ACL Anthology](https://aclanthology.org/2022.naacl-main.84/)
- Zhang, K., & Bowman, S. R. (2018). Language Modeling Teaches You More than Translation Does: Lessons Learned Through Auxiliary Syntactic Task Analysis. BlackboxNLP. [ACL Anthology](https://aclanthology.org/W18-5448/)

## Appendix / supplemental material

### Layer-matched comparison of linear and MLP probes

**Current-word UPOS at the selectivity peak of each backbone.** Within each model, both probes use pretrained representations from the same layer with first-subword pooling.

| Model | Layer | Probe | Task accuracy | Control accuracy | Selectivity |
| --- | ---: | --- | ---: | ---: | ---: |
| BERT | 11 | Linear | 94.33% | 56.15% | 0.3818 |
| BERT | 11 | MLP | 95.18% | 69.39% | 0.2579 |
| GPT-2 | 12 | Linear | 91.44% | 55.35% | 0.3609 |
| GPT-2 | 12 | MLP | 92.29% | 67.23% | 0.2506 |

The analysis uses seed-42 runs trained and evaluated on EWT. We match linguistic and control scores by model, layer, probe, initialization, and pooling. Layer-wise scores and depth summaries are available in the repository. [Probing artifacts](../../results/probing/) · [Depth summaries](../../results/summary/cog.parquet)

The accompanying notes document the selected configurations and provide the commands used to reproduce the figures. [Probing results and reproduction](../results/ws1_probing.md)
