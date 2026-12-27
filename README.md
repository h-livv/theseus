# Theseus

Replacing the neurons of a simulated fruit fly brain one at a time, to see when it stops being the same brain.

There is also a [five-minute video](https://www.youtube.com/watch?v=4Tfcf6VP-i4) about it.

## Idea

The name comes from the Ship of Theseus: if you replace every plank of a ship one by one, is it still the same ship?

Geoffrey Hinton uses [a version of this for the brain](https://officechai.com/ai/geoffrey-hinton-thought-experiment-that-shows-how-ai-could-be-conscious). Replace one of your neurons with a tiny device that behaves exactly like it. Are you still conscious? Now keep going until there are no neurons left.

I can't try this on a real brain, but the wiring of a fruit fly brain has been mapped and there is a model that simulates it. So I tried it on that.

## Experiment

The model is by Shiu et al. (2024) and has 127,400 neurons. The fly gets a stimulus: sugar, water, sugar mixed with something bitter, or touch on its antennae. The neurons that respond to it are then replaced one at a time, in five random orders, with one of these:

- **Perfect copy**: the control, nothing should change
- **AI neuron**: a small neural network trained to imitate the neurons in the model
- **10% too weak**: the same neuron, but it reacts 10% less to its input
- **Removed**: no neuron at all

## Behaviour

![Behaviour while neurons are replaced one at a time](figures/behaviour/overview.png)

Each panel is one behaviour, measured by how fast the neuron that drives it fires. The grey band is the normal range, and the dots on the right are for the whole brain replaced at once.

AI neurons keep all four behaviours close to normal, even for water and bitter, which they never saw in training. Neurons that are only 10% too weak do more damage, and feeding on water drops by more than half. Removing neurons breaks the behaviour, often suddenly.

## The hinge neuron

Grooming always stopped in one step, but at a different point in every order, anywhere from 115 to 300 removals. It turned out to be the same neuron each time. If you remove only that one and leave the rest of the brain alone, grooming goes from 23.2 spikes/s straight to zero.

![Every neuron removed on its own](figures/behaviour/hinge.png)

The neuron is **aBN1**, a known interneuron of the antennal grooming circuit (Hampel et al. 2015). So I removed every active neuron on its own, for all four behaviours:

- **Grooming**: hangs entirely on aBN1
- **Water**: hangs almost entirely on one neuron called Roundup (30.8 to 0.9)
- **Sugar + bitter**: one neuron, CB0219, is the brake. Without it, feeding jumps from 4.3 to 61.6
- **Sugar**: no hinge, the worst single removal costs about a quarter

## Complexity

Behaviour is read from a single neuron, so a lot could change in the rest of the brain without showing up there. I wanted to look at something closer to consciousness.

Nobody can measure consciousness directly, but there is a signature of it called perturbational complexity, or "zap and zip". Give the brain a pulse and see how complex its response is. In people, it is high when they are awake and low in deep sleep or under anaesthesia.

![Complexity of the brain's response while neurons are replaced one at a time](figures/complexity/overview.png)

Removing neurons wears the response down gradually, and it lasts longer than the behaviour does. With AI neurons it stays close to normal, but is slightly lower for two behaviours: about 4% for grooming and 5 to 7% for water, averaged over the whole curve. I repeated those two with new random orders, pulses and trials, and the difference was still there.

## Conclusion

With AI neurons the fly behaves almost the same, but its brain responds a little differently. You wouldn't know from the behaviour alone.

This doesn't tell us whether the fly is conscious. Complexity is only a signature, and a change of a few percent just means that the response is different. It is also a simple model, with no learning and no body.

## Read more

[RESEARCH.md](RESEARCH.md) has the math, all the results, the checks, the limitations and [how to run it](RESEARCH.md#15-data-files-and-reproduction).

## References

- Shiu et al. (2024), *A Drosophila computational brain model reveals sensorimotor processing*, Nature. [doi:10.1038/s41586-024-07763-9](https://doi.org/10.1038/s41586-024-07763-9)
- Dorkenwald et al. (2024), *Neuronal wiring diagram of an adult brain*, Nature. [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)
- Hampel et al. (2015), *A neural command circuit for grooming movement control*, eLife. [doi:10.7554/eLife.08758](https://doi.org/10.7554/eLife.08758)
- Casali et al. (2013), *A theoretically based index of consciousness independent of sensory processing and behavior*, Science Translational Medicine. [doi:10.1126/scitranslmed.3006294](https://doi.org/10.1126/scitranslmed.3006294). The complexity measure used here is a simplified version of theirs.

License: MIT (see [`LICENSE`](LICENSE)). Material from others is listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).
