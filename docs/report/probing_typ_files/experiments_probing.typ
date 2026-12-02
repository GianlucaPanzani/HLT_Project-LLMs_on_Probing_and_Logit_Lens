== Probing Tasks

=== Current-word and next-word UPOS

Given $h_i^((l))$, the current-word probe predicts the gold tag of $w_i$, and the next-word probe predicts the gold tag of $w_(i+1)$. Both targets use the 17-category UPOS inventory. The next-word task excludes sentence-final positions. BERT's bidirectional attention allows $h_i^((l))$ to incorporate $w_(i+1)$ in contextual layers. GPT-2's causal attention restricts the representation to the input prefix ending at the selected subword of $w_i$.

== Experimental settings

=== Data, models, and probe training

We use the official training, development, and test splits of the English Web Treebank (EWT) from Universal Dependencies v2.19. BERT (`bert-base-cased`) and GPT-2 (`gpt2`) each contain 12 Transformer blocks with a hidden size of 768. We extract the first-subword representation for both backbones in the current-word task and for BERT in the next-word task. For GPT-2 in the next-word task, we extract the last-subword representation so that its contextual layers can incorporate the full current word.

We use seed 42 for sampling, control-label assignment, and model and probe initialization where applicable. Each probe is trained on 50,000 examples, with the same sample across layers and within each task–control pair. We select the linear probe's inverse regularization strength $C$ from $\{0.01, 0.1, 1, 10\}$ by development accuracy. We train the MLP with AdamW at a learning rate of $10^(-3)$, a batch size of 512, and zero weight decay. Training runs for at most 50 epochs, with early stopping after five epochs without improvement and restoration of the parameters with the highest development accuracy. Test accuracy is computed over 25,094 current-word examples and 23,017 next-word examples. We evaluate the random-weight and MLP comparisons on current-word UPOS.
