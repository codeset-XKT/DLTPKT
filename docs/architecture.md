# DLTPKT Architecture Notes

[The framework diagram](../assets/framework.png) shows the two levels of
representation. The implementation is in [model.py](../dltpkt/model.py).

## Statics protocol

[The loader](../dltpkt/data.py) interleaves the histories in the two
bundled files to reconstruct the experiment order. A fixed permutation
(seed 714) assigns 199 learners to training, 66 to validation and 66 to
testing. Changing the training seed leaves all three partitions unchanged.

The loader partitions learners before splitting each history into segments
of up to 200 responses. Segments with fewer than three responses are skipped.
Each segment starts with a zero gap. Later gaps use elapsed seconds between
the current and previous interactions, with no normalization over future
timestamps.

## Graph initialization and learning

The initial skill graph counts consecutive item transitions in the training
histories. Each item distributes unit mass across its skills. Rows receive
and columns send. We remove self-edges and normalize each nonempty row.
After each Adam update, the model projects the learned skill matrix back
onto the nonnegative simplex with a zero diagonal. Initially empty rows
can have total mass below one. A zero entry in the initial graph can
become positive during optimization.

Spectral clustering of the symmetrized training graph initializes the
skill-to-concept assignments. For connected skills, the initial distribution
averages cluster membership and the weighted distribution of neighboring
clusters. Isolated skills start with uniform assignments. A factorization
of centered log probabilities initializes both embedding tables. The skill
and concept embeddings then learn
jointly. Given their current assignment matrix A and the learned skill
matrix G, the model removes the diagonal of `A.T @ G @ A` and normalizes
the rows to obtain the concept graph.

## One interaction in the recurrent loop

The diagram spans two adjacent steps. The forward loop starts with the
adjustment for the current response. Time decay produces the pre-response
state. The observed response then updates the active nodes. Perception
compares their weighted contexts before and after this update.

Induction updates transfer states using the interaction and the
pre- and post-response contexts. At both levels, the model multiplies the
structural weights by the current transfer coefficients elementwise.
For either level, let G denote its current structural matrix and T its
transfer state. The rows of Q and K are normalized linear projections of T.

```text
capability = sigmoid(10 * (Q @ K.T))
effective = G * capability
inflow = effective @ (effective @ post_response_state)
output = post_response_state + row_sum(effective) * (inflow - post_response_state)
```

This example uses the default two hops. The row sum scales the change
applied to each receiving node. A learned gate then blends concept
information back into the skill states. The prediction head reads the
result before the next response is observed.

## Prediction Path

For the target question, DLTPKT uses an explicit hierarchical mastery path and
a separately inspectable residual-ability path:

```text
concept_mastery = sigmoid(concept_mastery_readout(concept_state))
concept_support_for_skill = skill_concept_attention @ concept_mastery
skill_mastery = sigmoid(skill_mastery_readout(skill_state) + beta * concept_support_for_skill)
target_skill_mastery = weighted_mean(skill_mastery, target_question_skills)
target_concept_mastery = weighted_mean(concept_mastery, target_question_concepts)
mastery_ability = linear([target_skill_mastery; target_concept_mastery])
residual_ability = MLP([fused_state; fused_question_embedding])
difficulty = linear(fused_question_embedding)
probability = sigmoid(5 * (mastery_ability + residual_ability - difficulty))
```

The node-level mastery readouts and their target-question summaries are bounded
to `(0, 1)`. The mastery contribution, residual ability, and difficulty are
returned separately for auditing. The residual path preserves predictive
capacity but means this is not a strict mastery-only bottleneck.

## Mastery Readout Interface

When called with `return_details=True`, the model additionally returns:

```text
skill_mastery
concept_mastery
target_skill_mastery
target_concept_mastery
mastery_ability
residual_ability
difficulty
```

The first two tensors contain node-level sigmoid readouts. The next two summarize
mastery for the target question. The last three terms enter the prediction
head directly.

The main BCE loss trains both readout layers because big-concept mastery feeds
skill mastery and both target mastery summaries contribute to the prediction.
These values are useful for case analysis, but should not be reported as
calibrated mastery probabilities unless their calibration has been separately
validated.

## Training and evaluation

[Training](../train.py) minimizes binary cross-entropy on unpadded
next-response targets. It saves the best validation AUC checkpoint and
restores those weights for the final test. [Evaluation](../evaluate.py)
checks that the saved training graph matches the reconstructed graph.
AUC and RMSE use probabilities. Accuracy uses a threshold of 0.5.

## Released checkpoint

The [bundled weights](../checkpoints/DLTPKT_statics_best.pth) correspond to
seed 44, epoch 29, selected by validation AUC on Statics. The model uses
64-dimensional embeddings, five latent concepts and two propagation steps.
The checkpoint includes the model state, training seed, epoch, model
configuration and segment length limits. It contains no optimizer state.

Run the following command from the repository root to evaluate these weights.

```bash
python evaluate.py --checkpoint checkpoints/DLTPKT_statics_best.pth
```

By default, training saves new weights in `outputs/`, leaving the released
checkpoint unchanged.
