=== Depth profiles, baseline comparisons, and probe capacity

*Peak test accuracy, peak selectivity, and normalized center of gravity for linear probes on pretrained representations.* Parentheses indicate the layer at which each maximum occurs.

#table(
  columns: 5,
  table.header([Task], [Model], [Best accuracy (layer)], [Maximum selectivity (layer)], [$"CoG"_("norm")$]),
  [Current word], [BERT], [95.19% (6)], [0.3818 (11)], [0.5977],
  [Current word], [GPT-2], [93.44% (8)], [0.3609 (12)], [0.5943],
  [Next word], [BERT], [82.96% (6)], [0.4432 (6)], [0.5462],
  [Next word], [GPT-2], [52.73% (11)], [0.2459 (9)], [0.5683],
)

For current-word UPOS, selectivity peaks later than accuracy in both models. Between BERT's accuracy maximum at layer 6 and its selectivity maximum at layer 11, task accuracy decreases from 95.19% to 94.33%, while control accuracy decreases from 63.38% to 56.15%. GPT-2 follows the same pattern between layers 8 and 12, with task accuracy declining from 93.44% to 91.44% and control accuracy from 61.98% to 55.35%. The larger decline on the control task accounts for the increase in selectivity. The normalized centers of gravity are similar across models despite the difference in peak layers.

#block(width: 100%, inset: 6pt, stroke: 0.4pt + gray)[
  *Figure placeholder.* Current-word UPOS accuracy, control accuracy, and selectivity by relative depth.
  #linebreak() #text(size: 8pt)[`docs/results/figures/ws1/bert_vs_gpt2__ewt__ewt__seed42__upos_curves.png`.]
]

For next-word UPOS, BERT reaches 80.56% accuracy by layer 2. Its selectivity is nearly identical at layers 6 and 7. GPT-2 improves more gradually, reaching its selectivity maximum at layer 9 and its accuracy maximum at layer 11. The higher next-word selectivity in BERT shows that its accuracy advantage persists after accounting for performance on the matched control. BERT's access to the target word remains a difference in the information available to the two models.

#block(width: 100%, inset: 6pt, stroke: 0.4pt + gray)[
  *Figure placeholder.* Next-word UPOS accuracy, control accuracy, and selectivity by relative depth.
  #linebreak() #text(size: 8pt)[`docs/results/figures/ws1/bert_vs_gpt2__ewt__ewt__seed42__upos_next_curves.png`.]
]

For current-word UPOS, pretrained layer-0 accuracy is 87.23% for BERT and 88.39% for GPT-2. The best contextual layers improve on these baselines by 7.97 and 5.05 percentage points, respectively, based on unrounded scores. With random initialization, test accuracy falls from 74.45% to 70.80% between layers 0 and 12 in BERT and from 74.28% to 62.15% in GPT-2. The random backbones reach maximum selectivities of 0.0173 and 0.0205, respectively, compared with 0.3818 and 0.3609 for the pretrained backbones.

#block(width: 100%, inset: 6pt, stroke: 0.4pt + gray)[
  *Figure placeholder.* Pretrained and random-weight current-word UPOS accuracy, with layer-0 references.
  #linebreak() #text(size: 8pt)[`docs/results/figures/ws1/bert_vs_gpt2__ewt__ewt__seed42__upos_baselines.png`.]
]

The MLP raises peak current-word accuracy to 95.80% for BERT and 93.85% for GPT-2, with both maxima at layer 8. At each model's shared selectivity peak (BERT layer 11 and GPT-2 layer 12), the MLP improves task accuracy by 0.85 percentage points. Control accuracy rises by 13.24 points for BERT and 11.88 for GPT-2, yielding lower selectivity for the MLP. This reduction holds at all 13 measured layer indices in both models. The appendix gives the layer-matched scores.

#block(width: 100%, inset: 6pt, stroke: 0.4pt + gray)[
  *Figure placeholder.* Linear and MLP current-word UPOS accuracy, control accuracy, and selectivity.
  #linebreak() #text(size: 8pt)[`docs/results/figures/ws1/bert_vs_gpt2__ewt__ewt__seed42__upos_linear_vs_mlp.png`.]
]
