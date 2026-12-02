== Probe architectures and evaluation metrics

For each word $w_i$ at layer $l$, we extract a representation $h_i^((l))$ from a frozen backbone and fit a separate classifier at each layer. At $l=0$, the representation is the embedding output before the first Transformer block. The linear probe uses $L_2$-regularized multinomial logistic regression. The nonlinear probe is a multilayer perceptron (MLP) with one hidden layer of 256 ReLU units. For both probes, feature standardization uses statistics estimated on the training data.

Following #cite(<hewitt2019>, form: "prose"), we fit a separate control probe with the same architecture and examples as the corresponding UPOS probe. Each case-sensitive word form receives a fixed random tag drawn from the empirical UPOS frequency distribution over tokens in the full training split. Forms unseen during training receive a deterministic draw from the same distribution using a seed derived from the form. Both models share these assignments. In each task, the control label comes from the word whose UPOS tag the probe predicts. At layer $l$, we compute selectivity as

$
S_l = "Acc"_("task")(l) - "Acc"_("control")(l).
$

We report relative depth $tau_l = l/L$, where $L$ is the number of Transformer blocks. The normalized center of gravity is the mean relative depth weighted by positive selectivity.

$
"CoG"_("norm") =
frac(sum_(l=1)^L tau_l max(S_l, 0), sum_(l=1)^L max(S_l, 0)).
$

We exclude layer 0 and clip negative values only when computing the center of gravity. Layer-wise selectivity retains its sign. To assess how accuracy changes after contextual processing, we compare each layer with the embedding-layer baseline under the same initialization. To assess the contribution of pretrained weights, we retain each architecture and tokenizer, randomly initialize the backbone including its embeddings, and train new probes on the resulting frozen representations.
