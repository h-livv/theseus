# From behaviour to a signature of consciousness

How this project went, from the first question to the last result, with the mathematics, the data and the figures. For a short version see the [README](README.md).

1. [The question](#1-the-question)
2. [The simulated brain](#2-the-simulated-brain)
3. [The four replacement parts](#3-the-four-replacement-parts)
4. [Experiment 1: behaviour](#4-experiment-1-behaviour)
5. [From behaviour to consciousness](#5-from-behaviour-to-consciousness)
6. [The score, step by step](#6-the-score-step-by-step)
7. [Does the score measure what it should?](#7-does-the-score-measure-what-it-should)
8. [Experiment 2: complexity](#8-experiment-2-complexity)
9. [Do AI neurons change the response?](#9-do-ai-neurons-change-the-response)
10. [Behaviour and complexity side by side](#10-behaviour-and-complexity-side-by-side)
11. [The tipping point](#11-the-tipping-point)
12. [What was tried and dropped](#12-what-was-tried-and-dropped)
13. [Limits](#13-limits)
14. [Next steps](#14-next-steps)
15. [Data files and reproduction](#15-data-files-and-reproduction)
16. [References](#16-references)

## 1. The question

Two thought experiments inspired this project:

- **The Ship of Theseus.** A ship has its planks replaced one by one. When none of the old ones is left, is it still the same ship?
- **Gradual neuron replacement.** Swap one neuron of a brain for a tiny device that behaves exactly the same way. Is the person still conscious? What if you keep going until every neuron is replaced? We know it from Geoffrey Hinton, who uses it to argue that machines can be conscious ([OfficeChai 2025](https://officechai.com/ai/geoffrey-hinton-thought-experiment-that-shows-how-ai-could-be-conscious)). The philosopher David Chalmers (1995) worked out an earlier version with silicon chips.

Both assume that the new part is as good as the old one. In a simulation we can also ask what happens when it is only almost as good.

The project asks this twice, in a simulated fruit fly brain:

- **Experiment 1:** does the fly still *act* the same? We give it a stimulus and read the neuron that drives the behaviour.
- **Experiment 2:** does its brain still *respond* in the same rich way when it is given a small push? In people, this richness goes along with being conscious.

## 2. The simulated brain

The model is by Shiu et al. (2024). It has 127,400 neurons, wired as in the FlyWire map of a real fly brain (version 630). Every neuron follows the same simple equation; what differs is who is connected to whom.

Each neuron $i$ has a voltage $u_i$ (in mV above rest) and a synaptic input $g_i$:

```math
\tau_m \frac{du_i}{dt} = -u_i + g_i, \qquad \tau_s \frac{dg_i}{dt} = -g_i
```

When $u_i$ passes the threshold $\theta$, the neuron fires, and $u_i$ and $g_i$ return to 0. After a delay $\delta$, every neuron $j$ that it connects to receives

```math
g_j \leftarrow g_j + w\, s_{ij}
```

where $s_{ij}$ is the number of synapses from $i$ to $j$, negative if $i$ is inhibitory. For a short time after firing, a neuron ignores its input (refractory period).

| Quantity | Symbol | Value |
|---|---|---|
| Membrane time constant | $\tau_m$ | 20 ms |
| Synapse time constant | $\tau_s$ | 5 ms |
| Threshold above rest | $\theta$ | 7 mV |
| Strength of one synapse | $w$ | 0.275 mV |
| Delay | $\delta$ | 1.8 ms |
| Refractory period | | 2.2 ms |
| Time step | | 0.1 ms |

Between two inputs the equations have an exact solution, so the engine only computes neurons when something happens to them:

```math
u(t) = u_0\, e^{-t/\tau_m} + g_0\, \frac{\tau_s}{\tau_m - \tau_s} \left( e^{-t/\tau_m} - e^{-t/\tau_s} \right), \qquad g(t) = g_0\, e^{-t/\tau_s}
```

**Stimuli.** The fly "tastes" or "feels" something when a group of sensory neurons is made to fire at random times at a fixed rate. This is the only source of randomness in the model; without a stimulus the brain is silent.

| Behaviour | Stimulated neurons | Rate | Neuron read out |
|---|---|---|---|
| Sugar: feeding | 21 sugar neurons | 100 Hz | MN9 |
| Water: feeding | 18 water neurons | 200 Hz | MN9 |
| Sugar + bitter: feeding held back | 21 sugar and 21 bitter neurons | 100 Hz | MN9 |
| Touch on the antennae: grooming | 146 touch neurons | 160 Hz | aDN1 |

**Check.** The engine here is our own. Given the same input as the authors' program, it produces the same spikes, every one of them: 10,097 for sugar, 13,382 for sugar + bitter and 28,074 for touch. `verify.py` repeats this check.

## 3. The four replacement parts

| Part | What it is | Why |
|---|---|---|
| Perfect copy | The same equations, computed by a separate step-by-step program | Control: nothing should change |
| AI neuron | A small neural network trained to imitate the model's neurons | The actual question |
| 10% too weak | The original, but every input it receives counts 10% less | A small, systematic error |
| Removed | Nothing: it neither receives nor sends | The worst case |

### The AI neuron

It is a gated recurrent unit (GRU) with 32 internal values and 3,489 trained numbers. One and the same network is used for every neuron. Every millisecond it sees how much excitation $x^+$ and inhibition $x^-$ arrived, updates its internal state $h$ and gives the expected number of spikes $y$:

```math
\begin{aligned}
r &= \sigma(W_r x + U_r h + b_r), \qquad z = \sigma(W_z x + U_z h + b_z) \\
\tilde h &= \tanh\left(W_h x + b_h + r \odot (U_h h + c_h)\right) \\
h &\leftarrow (1 - z) \odot \tilde h + z \odot h, \qquad y = \max(0,\; w \cdot h + b)
\end{aligned}
```

with $x = (x^+, x^-)/10$. The outputs add up over time, starting from a random value between 0 and 1, and each time the sum reaches 1 the neuron sends one spike.

**Training.** We recorded the input and output of up to 250 active and 80 silent neurons per trial in the original brain, in 8 trials for each of six inputs: sugar at 50, 100 and 200 Hz, one group of touch neurons at 100 and 200 Hz, and another kind of taste neuron (Ir94e) at 150 Hz. **Water and bitter were never used.** The network was trained for 6,000 steps (Adam, 1,024 stretches of 200 ms per step) to minimise

```math
\mathcal L = \Big\langle \big( k * y - k * y^{\text{true}} \big)^2 \Big\rangle + 200\, \Big\langle \big( \bar y - \bar y^{\text{true}} \big)^2 \Big\rangle + \text{drift}
```

where $k$ is the 5 ms decay of a synapse. The first term compares what the next neuron would feel, the second compares firing rates ($\bar y$ is the average over time), and the third keeps the network still when there is no input.

## 4. Experiment 1: behaviour

**Method.** For each behaviour we listed the neurons that take part (at least 0.5 spikes/s in the normal brain): 340 for sugar, 239 for water, 270 for sugar + bitter and 388 for grooming. We replaced them one at a time until all were replaced, in five random orders that are the same for all four parts, and ran 40 trials of one second at every step. The stimulated neurons and the neuron that is read out stay original. As a last point we replaced every neuron in the brain except the stimulated ones, 200 trials. The normal range comes from 20,000 trials of the untouched brain.

![Firing of the neuron that drives each behaviour, while neurons are replaced](figures/behaviour/overview.png)

Firing of the neuron that drives the behaviour, in spikes/s:

| Behaviour | Normal (95% of trials) | All active neurons: AI | 10% too weak | Removed | Whole brain: AI | 10% too weak |
|---|---|---|---|---|---|---|
| Sugar | 67.5 (58 to 77) | 66.0 | 62.0 | 0 | 66.2 | 60.6 |
| Water | 30.8 (21 to 42) | 30.4 | 11.6 | 0 | 31.2 | 7.9 |
| Sugar + bitter | 4.3 (0 to 11) | 4.6 | 1.5 | 0 | 4.7 | 1.6 |
| Grooming | 23.2 (19 to 27) | 22.4 | 19.1 | 0 | 22.2 | 16.6 |

**What happened**

- **Perfect copies** gave the same spikes as the original in every check.
- **AI neurons** kept every behaviour close to normal, also water and bitter, which they had never seen. With the whole brain replaced they stayed within 5% of normal for sugar, water and grooming, and 0.4 spikes/s above it for sugar + bitter.
- **10% too weak** sounds harmless, but the error points the same way in every neuron and adds up: water feeding lost more than half, and 74% with the whole brain replaced.
- **Removing** neurons broke behaviour, often suddenly. Sugar feeding was down by half after about 74 of 340. Water feeding jumped up or collapsed depending on the order, and was gone in all five orders after 162 of 239. Grooming often rose at first, then stopped after 115 to 300 of 388, in one step in every order (see [hinge neurons](#hinge-neurons)). With sugar + bitter, removals released the brake in three of the five orders, and feeding rose up to 96 spikes/s, more than for sugar alone, before it fell to zero.

### Hinge neurons

Grooming stopped in a single step in every order. That step was always the same neuron, FlyWire ID `720575940630907434`. Its position in the order is simply where the shuffle had put it, so the range of 115 to 300 says nothing about how much damage grooming can take:

| Order | Removed at step | aDN1 before and after (spikes/s) |
|---|---|---|
| 1 | 115 | 26 → 0 |
| 2 | 300 | 26 → 0 |
| 3 | 123 | 51 → 0 |
| 4 | 235 | 18 → 0 |
| 5 | 143 | 37 → 0 |

The measured neuron itself (aDN1) is never removed here, so the drop is not an artefact of losing the readout.

**Test.** `hinge.py` removes every active neuron on its own from an otherwise intact brain, with 20 trials each. The five lowest and five highest of each behaviour are measured again with 200 new trials, because the extremes of a long list are partly luck.

![Every active neuron removed on its own](figures/behaviour/hinge.png)

| Behaviour | Normal | Strongest single removal | Result | Within 10% of normal |
|---|---|---|---|---|
| Grooming | 23.2 | aBN1 | **0.0** | 377 of 388 neurons |
| Water | 30.8 | Roundup | **0.9** | 203 of 239 |
| Sugar + bitter | 4.3 | CB0219 | **61.6** | 114 of 270 (many small deviations are noise at this low rate) |
| Sugar | 67.5 | Roundup | 49.6 | 329 of 340 |

**Which cell is the grooming hinge?** It is **aBN1** (antennal grooming brain interneuron 1), not aBN2. Both were described by Hampel et al. (2015). The authors of the model use this ID as aBN1 in [their code](https://github.com/philshiu/Drosophila_brain_model/blob/main/figures.ipynb), and [Virtual Fly Brain](https://www.virtualflybrain.org/term/abn1-vfb_fw001307/) lists it as aBN1 too (type SAD093, predicted to be cholinergic, so excitatory).

- **Circuit:** touch neurons on the antennae connect to aBN1 and aBN2, and these connect to the descending neurons aDN1 and aDN2 (Shiu et al. 2024).
- **Why aBN1 can be a hinge:** there is only one aBN1 per hemisphere, but several aBN2 (Shiu et al. 2024). In the wiring used here it has 78 synapses directly onto aDN1. The second strongest removal, aDN2, has 32 and only lowers grooming to 16.7. aDN1 still has other inputs without aBN1, but they no longer make it fire.
- **Fits earlier work:** Shiu et al. also silenced neurons one at a time and found aBN1 among the three that lower aDN1 by more than 20%.
- **In a real fly** the loss may be less complete. Shiu et al. describe aBN1 and aBN2 as each "at least partially required" for antennal grooming.

**Water and sugar.** Roundup is the name the authors of the model give to a pair of neurons, one on each side (type CB0553). The hinge for water (`720575940623211725`) has 424 synapses onto the measured feeding neuron MN9; its partner has 3. For sugar the same neuron is the strongest single removal too, but there feeding only drops by about a quarter, so other paths carry it.

**Sugar + bitter: the brake.** CB0219 (`720575940624600840`) receives 247 synapses from the stimulated bitter neurons and none from the sugar neurons, and it inhibits others, Roundup among them. This explains why removals released the brake in only three of the five orders. In those three, feeding jumped when CB0219 was removed (at step 167, 3 and 86). In the other two, feeding had already stopped for good before its turn came.

A hinge is not a law, though. In two of the five orders water feeding had stopped before Roundup was removed. In two others it came back afterwards, once up to the normal level and once to about a third of it, probably because later removals took away inhibition.

Single figures: [sugar](figures/behaviour/sugar.png), [water](figures/behaviour/water.png), [sugar + bitter](figures/behaviour/bitter.png), [grooming](figures/behaviour/groom.png).

## 5. From behaviour to consciousness

Behaviour is read from one neuron. A brain could give the right output there and still be a different brain inside. So the next question was whether something closer to consciousness could be put into a number.

**Nobody can measure consciousness directly.** What exists are *signatures*: quantities that go up and down with consciousness in people, or that a theory says matter. We looked at the main candidates:

| Candidate | Idea | Verdict for this project |
|---|---|---|
| Perturbational complexity (Casali et al. 2013) | Push the brain and see how rich the response is. High in awake people, low in deep sleep and under anaesthesia | **Chosen.** Works on any system that can be pushed and recorded, and has been adapted to slices of cortex (D'Andola et al. 2018) and simulations |
| Integrated information, Φ | How much a system is more than its parts | Cannot be computed for a whole brain. A recent review says it "has not been computed on any real physical system" (Barrett et al. 2026), and practical versions disagree with each other (Mediano et al. 2019). In flies, a version for small groups of recording channels falls under anaesthesia (Leung et al. 2021) |
| Feedback between brain areas | Weakens under anaesthesia, also in flies (Cohen et al. 2018) | Needs a definition of areas; left out to keep to one measure |
| Global workspace, "ignition" | Information becomes conscious when it is broadcast to the whole brain | A large test in people challenged key parts of both this theory and integrated information theory (Cogitate Consortium 2025) |

**One objection should be stated early.** According to integrated information theory, a computer that simulates a brain neuron by neuron would not have its experience (Findlay et al. 2024). If that is right, none of our brains is conscious, whatever its neurons are made of. What we can test is narrower: *does replacing neurons change a signature that goes along with consciousness in people?*

We found no published study that combines replacing neurons one by one with such a signature, but our search was not exhaustive.

## 6. The score, step by step

The method is known as "zap and zip": push the brain, then see how far the response can be compressed.

**Step 1: the pulse.** 300 ms after the stimulus starts, 50 neurons fire one extra spike at the same moment. We use ten such groups per behaviour, drawn at random from the 500 neurons with the most synapses onto the neurons that take part. The pulsed neurons do not themselves take part, so they are never replaced in the one-by-one experiment, and the pulse is the same at every step.

**Step 2: the difference.** Every trial runs twice with the same random input, once with and once without the pulse. For neuron $i$, time bin $b$ (ten bins of 10 ms after the pulse) and trial $k = 1 \dots 40$:

```math
d_{ibk} = \text{spikes with pulse} - \text{spikes without pulse}
```

As everything else is identical, any difference is caused by the pulse.

**Step 3: ones and zeros.** A cell of the map counts as changed if the difference is consistent across trials:

```math
T_{ib} = \frac{\left| \sum_k d_{ibk} \right|}{\sqrt{\sum_k d_{ibk}^2}}, \qquad M_{ib} = \begin{cases} 1 & T_{ib} > T^* \\ 0 & \text{otherwise} \end{cases}
```

The threshold $T^*$ comes from chance: flip the sign of whole trials at random, note the largest $T$ in the map, repeat 100 times and take the 99th percentile. If the pulse had no effect at all, only about 1 map in 100 would then contain even a single 1.

![Maps of which neurons changed after one pulse, in four brains](figures/complexity/response_maps.png)

The figure shows the first of the ten pulses for sugar, and only the 51 of 341 neurons that changed in at least one of the four brains. It also shows what the score reacts to. With AI neurons about as many cells changed as in the normal brain (55 against 52), but almost all neurons answered in the same first 10 ms, and the score is half as high. This is one pulse only: over all ten pulses and five orders, the score at this point was 88% of normal.

**Step 4: count the patterns.** The neurons are sorted by how often they changed, and the map is read as one long string, time bin after time bin. The Lempel-Ziv algorithm (1976) cuts the string into the shortest pieces that have not occurred before. The number of pieces is $c$:

| String | Pieces | $c$ |
|---|---|---|
| `0000000000000000` | 0 · 000000000000000 | 2 |
| `0101010101010101` | 0 · 1 · 01010101010101 | 3 |
| `0001101001000101` | 0 · 001 · 10 · 100 · 1000 · 101 | 6 |

Repetition is cheap, variety is expensive. A response in which everything does the same thing at once scores low, however strong it is.

**Step 5: scale.** With $L$ the length of the string (neurons × 10 bins, for example 341 × 10 = 3,410 for sugar):

```math
C = \frac{c \, \log_2 L}{L}
```

A string of random zeros and ones scores about 1. The responses here are small: a normal map has only about 14 to 16 pieces, so a single map is a coarse measurement and only averages mean something. One point in the figures is the average of $C$ over the ten pulses. Removed neurons stay in the map as rows of zeros, so $L$ never changes.

**One change from the original.** Casali et al. also divide by the entropy of the map, $H = -p \log_2 p - (1-p) \log_2 (1-p)$, where $p$ is the share of ones. We left this out, for the reason given in the next section. The consequence is that $C$ depends on the size of the response as well as on its variety. The share of cells that changed is therefore stored next to every score.

## 7. Does the score measure what it should?

A useful score has to fall when the brain is put into a state that resembles anaesthesia. We tried two crude versions of that, both without replacing any neuron: weakening all synapses, and strengthening only the inhibitory ones.

![The score in weakened brains](figures/complexity/measure_check.png)

Score in percent of normal (8 repeats per point):

| Change | Sugar | Water | Sugar + bitter | Grooming |
|---|---|---|---|---|
| All synapses at 90% | 100 | 93 | 85 | 89 |
| 80% | 80 | 91 | 79 | 78 |
| 70% | 71 | 68 | 76 | 69 |
| 60% | 65 | 51 | 66 | 47 |
| Inhibition × 1.25 | 89 | 92 | 102 | 98 |
| × 1.5 | 95 | 86 | 106 | 102 |
| × 2 | 122 | 76 | 134 | 96 |
| × 3 | 94 | 70 | 93 | 90 |

- **Weaker synapses: passed.** The score falls in all four behaviours: the weaker the synapses, the lower the score. The brain with all synapses at 60% serves as a reference line in the figures of section 8, where it was measured again with 40 repeats (49 to 71%).
- **Stronger inhibition: not passed.** Only water falls steadily. Sugar and sugar + bitter first *rise*, to 122% and 134% at double strength. The score therefore reacts to weaker transmission, not to every disturbance, and a disturbed brain can even score higher.
- **Dividing by entropy: rejected.** With this step, as in the original index, the score *rises* to between 122% and 140% when the synapses are weakened to 60%. Fewer cells change then, and the few that do are scattered, which looks complex relative to their number. In our small, short responses this step turns the result around, so we left it out before starting the main run.

## 8. Experiment 2: complexity

**Method.** The same four behaviours, parts and random orders as in experiment 1. The score was measured every 10 replacements, with 10 pulses and 40 trials per point (440 trials of 0.4 s, including the runs without a pulse). The normal range comes from 40 repeats of the whole measurement in the untouched brain.

![Complexity of the response, while neurons are replaced](figures/complexity/overview.png)

Average score over the second half of the replacements, compared with perfect copies (± 1 standard error, from the five orders):

| Behaviour | AI neurons | 10% too weak | Removed |
|---|---|---|---|
| Sugar | +1% ± 2 | +7% ± 3 | −48% ± 5 |
| Water | **−9% ± 1.5** | −7% ± 2 | −59% ± 4 |
| Sugar + bitter | +5% ± 2 | −1% ± 2 | −40% ± 7 |
| Grooming | **−5% ± 0.8** | +7% ± 1 | −54% ± 1 |

And once all active neurons are replaced, in percent of the normal brain:

| Behaviour | Normal range (95% of repeats) | Perfect copy | AI neurons | 10% too weak | Removed | For comparison: all synapses at 60% |
|---|---|---|---|---|---|---|
| Sugar | 76 to 141 | 103 | 88 | 96 | 9 | 63 |
| Water | 89 to 113 | 100 | 84 | 87 | 4 | 52 |
| Sugar + bitter | 78 to 125 | 93 | 107 | 98 | 11 | 71 |
| Grooming | 87 to 114 | 100 | 94 | 108 | 0 | 49 |

- **Removing neurons destroys the signature,** gradually rather than suddenly: it falls to between 0 and 11% of normal. Part of this is automatic, because a neuron that is gone cannot respond.
- **AI neurons keep it close to normal.** Three behaviours end inside the normal range. Water ends just below it, at 84%, still far above the brain with weakened synapses (52%). Section 9 looks at these small differences.
- **Perfect copies** stay around 100%. What is left is noise, and it shows how much a single point can be trusted.
- **10% too weak** moves the score a little, *up* for sugar and grooming and *down* for water. So a small change of the score only says that the response is different, not that the brain is a little more or less conscious.

**Whole brain.** With every neuron except the stimulated ones replaced at once, in percent of normal:

| Behaviour | Normal range | Perfect copy | AI neurons | 10% too weak |
|---|---|---|---|---|
| Sugar | 76 to 141 | 113 | 93 | 111 |
| Water | 89 to 113 | 107 | **82** | 92 |
| Sugar + bitter | 78 to 125 | 98 | 102 | 82 |
| Grooming | 87 to 114 | 89 | 96 | **80** |

Two values lie below the normal range (bold): AI neurons for water, in line with the one-by-one curve, and 10% too weak for grooming, where the one-by-one curve had gone *up*. Each of these numbers is a single measurement, so they carry much less weight than the curves. Here the pulsed neurons are replaced as well.

Single figures: [sugar](figures/complexity/sugar.png), [water](figures/complexity/water.png), [sugar + bitter](figures/complexity/bitter.png), [grooming](figures/complexity/groom.png).

## 9. Do AI neurons change the response?

In the first run, AI neurons scored lower than perfect copies for water and for grooming, in every one of the five orders. But we chose to look at the second half of the replacements after seeing part of the data, and there were four behaviours to choose from. That is how chance findings are made.

So we repeated the comparison for these two behaviours with everything random drawn anew: replacement orders, pulses and trials. The comparison itself stayed exactly the same, and we looked at the result only when all orders were in.

![AI neurons against perfect copies, first run and repeat](figures/complexity/ai_against_perfect_copies.png)

| AI neurons against perfect copies (± 1 standard error) | First run | Repeat |
|---|---|---|
| Water | −9% ± 1.5 | −7% ± 2 |
| Grooming | −5% ± 0.8 | −5% ± 1 |

**Both differences came back.** For grooming, every AI order was again below every copy order. For water the two groups overlapped slightly this time.

So AI neurons do change the response, by a little. Behaviour barely shows it: after all replacements, water feeding was at 30.4 against 30.8 spikes/s, and grooming at 22.4 against 23.2.

Is the response smaller, or less varied? Both. The share of cells that changed fell too, but by less than the score: by 4% and 2% for water, and by 1% both times for grooming (first run and repeat).

### Over the whole curve

The numbers above use only the second half of the replacements, because at the start most of the active neurons are still original. Does the result depend on that choice? To find out, we compared the whole curves as well. This was decided later, with the results above already known, and the first half of the repeat was measured only then (`whole_curve.py`, same orders, pulses and seeds as the rest of the repeat).

| Whole curve, AI neurons against perfect copies | First run | Repeat |
|---|---|---|
| Water | −6.5% ± 1.0 | −4.9% ± 1.1 |
| Grooming | −4.1% ± 0.4 | −3.5% ± 0.7 |

The differences are smaller, as expected, but just as clear: for both behaviours and in both runs, every AI order was below every copy order.

### The other two behaviours

For sugar there is no difference (+1% ± 2). For sugar + bitter the score is slightly higher (+5% ± 2), which is borderline: the orders of the two groups overlap, and this behaviour was not repeated.

## 10. Behaviour and complexity side by side

![Behaviour and complexity in percent of normal](figures/complexity/behaviour_and_complexity.png)

- **With AI neurons** both stay close to normal. The largest drop is that of complexity for water, to 84% at the end, while feeding stays at 99%.
- **With neurons removed** the two come apart, and *behaviour goes first*. For sugar, feeding is below half for good after 74 removals, complexity only after about 260. For water it is 97 against 160, for grooming 212 against 290, for sugar + bitter 215 against 230.
- For sugar + bitter and at first for grooming, behaviour rises far above normal while complexity stays level or falls slowly. The size of an output says little about the richness of the activity behind it.

This makes sense: behaviour hangs on the few paths that lead to one neuron, while the score looks at all neurons that take part. A brain in this model can therefore stop acting and still respond in a complex way. The opposite, normal behaviour with a collapsed response, did not occur.

## 11. The tipping point

Without a stimulus the model is silent, and a small pulse fades. If the pulse reaches enough well connected neurons, however, activity keeps itself going:

![Tipping point](figures/complexity/tipping_point.png)

The jump comes between 18 and 19 pulsed neurons. With 18, about 60 neurons fire and the brain falls silent again. With 19, thousands fire and do not stop while we watch (0.7 s). More pulsed neurons change nothing any more: the state is the same with 19 as with 100.

| Every neuron of this type | Tipping point | Neurons that fire | Spikes in the last 0.1 s |
|---|---|---|---|
| Original | between 18 and 19 | about 8,100 | about 45,000 |
| AI neuron | between 18 and 19 | about 10,400 (+28%) | about 69,000 (+51%) |
| 10% too weak | between 18 and 19 | about 7,300 (−10%) | about 39,000 (−15%) |

All three tip at the same point, but into different states. AI neurons imitate well as long as activity is ordinary. In this extreme state, which is unlike the recordings they were trained on, their small errors feed on each other. None of the trials in experiment 1 went into this state.

## 12. What was tried and dropped

| Idea | What happened |
|---|---|
| Several measures at once (Φ for small groups, feedback, ignition) | Dropped for one measure that can be explained and checked |
| Dividing by entropy, as in the original index | The score then *rose* when synapses were weakened (section 7) |
| Pulsing neurons that take part in the behaviour | Dropped because those neurons are themselves replaced, so the pulse would change along the way |
| Pulsing a brain without a stimulus | Nothing happens or everything happens (section 11); there is no range in between that could be scored |
| Counting wiring loops | In a first trial, nearly all neurons stayed connected in one loop even when half of the active ones were removed. It hardly changes, so it says nothing (that code is not included) |

## 13. Limits

- **It is a signature, not consciousness.** A high score does not show that the simulated fly feels anything, and a low one does not show that it does not. The threshold used in people does not carry over.
- **A simple model.** All neurons follow one equation. There is no learning, no body, no chemistry beyond excite or inhibit, and no activity of its own. Real neurons are much harder to imitate: for a detailed model of a single cortical neuron, researchers needed a deep network (Beniaguev et al. 2021).
- **A passive brain.** The response to a pulse is short, so there is less to measure than in an awake human brain.
- **Size matters for the score,** not only variety (section 6).
- **Four behaviours,** each read from a single neuron. Others could react differently.
- **"Anaesthesia" is a crude stand-in.** Weaker synapses are not a drug, and with stronger inhibition instead, the score did not fall reliably (section 7).
- **The score is coarse.** About 15 pieces per map leave a lot of noise in every single point. The comparisons rest on averages over many points.
- **One AI neuron,** one design, trained once. Another one could behave differently.
- **Five orders per part.** Differences of a few percent can be missed.

## 14. Next steps

1. **More activity.** Do the small differences of AI neurons fade or grow when more of the brain takes part? Section 11 suggests that they can grow.
2. **More behaviours,** such as smell, vision or walking.
3. **Mammals.** A cubic millimetre of mouse visual cortex has been mapped, with more than 200,000 cells and 0.5 billion synapses (MICrONS Consortium 2025). This would need a new model and new AI neurons.

## 15. Data files and reproduction

**Run it.** Needs Linux, Python 3.12 or newer and g++. First `pip install -r requirements.txt`, then:

| Step | Command | Time (12 threads) |
|---|---|---|
| Get the wiring | `python get_data.py` | a download of about 90 MB |
| Check the engine and the published numbers | `python verify.py` | under a minute |
| Normal range and lists of active neurons (optional) | `python run.py normal` | |
| A few steps of experiment 1, to try it out | `python run.py sample` | under a minute |
| Experiment 1 | `python run.py` | about 2 hours |
| Hinge neurons (section 4) | `python hinge.py` | about 2 minutes |
| Experiment 2 | `python complexity.py` | about 100 minutes |
| Repeat | `python complexity.py repeat` | about 20 minutes |
| Whole curve (section 9) | `python whole_curve.py` | about 8 minutes |
| Checks (sections 6, 7 and 11) | `python checks.py` | about 5 minutes |
| All figures | `python plot.py` | under a minute |
| Train the AI neuron again (optional) | `pip install -r requirements-train.txt`, then `python train.py` | a few minutes on a GPU, slower without one |

Runs can be stopped and resumed. Their raw output goes to `runs/`, which is not part of the repository.

Everything is seeded. On the original machine, training again gave exactly the same neuron, bit for bit. Other hardware may give slightly different weights, so the neuron used in the figures is included.

**Code**

| File | What |
|---|---|
| `flybrain.py`, `engine/` | The simulator (Python and C++) and the four parts |
| `run.py` | Experiment 1, behaviour |
| `hinge.py` | Removes every active neuron on its own (section 4) |
| `whole_curve.py` | AI neurons against perfect copies over the whole curve (section 9) |
| `complexity.py`, `checks.py` | Experiment 2, complexity, and the checks of its score |
| `train.py` | How the AI neuron was trained |
| `plot.py` | Draws all figures from the CSV files |
| `verify.py`, `reference/` | The check of the engine, with spikes recorded from the authors' own program |
| `data/` | Neuron lists and the AI neuron |

**Data.** Every number in this document can be found in, or computed from, these files:

| File | Content |
|---|---|
| `results/behaviour/<behaviour>.csv` | Experiment 1: firing rate for every part, order and step |
| `results/behaviour/<behaviour>_whole_brain.csv` | Every neuron replaced at once |
| `results/behaviour/one_removed.csv` | Every active neuron removed on its own, and its position in the five orders |
| `results/behaviour/normal_brain.csv` | Normal range, 20,000 trials per behaviour |
| `results/complexity/curves.csv` | Experiment 2: score and share of cells changed for every part, order and step |
| `results/complexity/whole_brain.csv` | Every neuron replaced at once |
| `results/complexity/reference_brains.csv` | 40 repeats each: normal brain, and all synapses at 60% |
| `results/complexity/comparison.csv` | Every part against perfect copies, first run and repeat |
| `results/complexity/repeat.csv` | The repeat for water and grooming, second half of the replacements |
| `results/complexity/repeat_first_half.csv` | The first half of the repeat |
| `results/complexity/whole_curve.csv` | Every part against perfect copies over the whole curve, first run and repeat |
| `results/complexity/measure_check.csv` | Section 7 |
| `results/complexity/tipping_point.csv` | Section 11 |
| `results/complexity/response_maps.csv` | The maps in section 6, one row per changed cell |

## 16. References

- Barrett et al. (2026). *Integrated information theory: the good, the bad and the misunderstood.* [arXiv:2604.11482](https://arxiv.org/abs/2604.11482)
- Beniaguev, Segev, London (2021). *Single cortical neurons as deep artificial neural networks.* Neuron 109, 2727–2739. [link](https://cris.huji.ac.il/en/publications/single-cortical-neurons-as-deep-artificial-neural-networks/)
- Casali et al. (2013). *A theoretically based index of consciousness independent of sensory processing and behavior.* Science Translational Medicine 5, 198ra105. [doi:10.1126/scitranslmed.3006294](https://doi.org/10.1126/scitranslmed.3006294)
- Chalmers (1995). *Absent qualia, fading qualia, dancing qualia.* In: Conscious Experience. [link](https://consc.net/papers/qualia.html)
- Cogitate Consortium (2025). *Adversarial testing of global neuronal workspace and integrated information theories of consciousness.* Nature 642, 133–142. [PubMed](https://pubmed.ncbi.nlm.nih.gov/40307561/)
- Cohen, van Swinderen, Tsuchiya (2018). *Isoflurane impairs low-frequency feedback but leaves high-frequency feedforward connectivity intact in the fly brain.* eNeuro 5(1). [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC5846228/)
- D'Andola et al. (2018). *Bistability, causality, and complexity in cortical networks: an in vitro perturbational study.* Cerebral Cortex 28, 2233. [link](https://academic.oup.com/cercor/article/28/7/2233/3835700)
- Dorkenwald et al. (2024). *Neuronal wiring diagram of an adult brain.* Nature. [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)
- Findlay et al. (2024). *Dissociating artificial intelligence from artificial consciousness.* [arXiv:2412.04571](https://arxiv.org/abs/2412.04571)
- Hampel, Franconville, Simpson, Seeds (2015). *A neural command circuit for grooming movement control.* eLife 4, e08758. [doi:10.7554/eLife.08758](https://doi.org/10.7554/eLife.08758)
- Kaspar, Schuster (1987). *Easily calculable measure for the complexity of spatiotemporal patterns.* Physical Review A 36, 842.
- Lempel, Ziv (1976). *On the complexity of finite sequences.* IEEE Transactions on Information Theory 22, 75–81.
- Leung et al. (2021). *Integrated information structure collapses with anesthetic loss of conscious arousal in Drosophila melanogaster.* PLoS Computational Biology 17, e1008722. [link](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008722)
- Mediano, Seth, Barrett (2019). *Measuring integrated information: comparison of candidate measures in theory and simulation.* Entropy 21, 17. [arXiv:1806.09373](https://arxiv.org/abs/1806.09373)
- MICrONS Consortium (2025). *Functional connectomics spanning multiple areas of mouse visual cortex.* Nature 640, 435–447. [link](https://par.nsf.gov/biblio/10623788-functional-connectomics-spanning-multiple-areas-mouse-visual-cortex)
- Schlegel et al. (2024). *Whole-brain annotation and multi-connectome cell typing of Drosophila.* Nature. Cell types of FlyWire neurons, [annotation table](https://github.com/flyconnectome/flywire_annotations).
- Shiu et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature. [doi:10.1038/s41586-024-07763-9](https://doi.org/10.1038/s41586-024-07763-9)
