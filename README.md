# Organica

**A small laboratory for raising artificial creatures instead of configuring them.**

Organica puts very simple agents in grid worlds, gives them needs, lets them learn from what they eat, and asks what their upbringing does to them. They start identical and live different lives. Some are born as small adults with every ability in place. Others get a childhood: a brain that grows, early plasticity, early curiosity, and a caregiver who decides which lessons come first. In one version nobody designs the childhood and selection has to find it.

Everything runs on a laptop with NumPy. Every source of difference between two creatures is something you can read in the code, switch off or swap.

| Experiment | Question | Short answer in this model |
|---|---|---|
| Twins (`experiment.py`) | Where do differences between identical creatures sit, and do they last? | Differences about things a shared world still contains mostly vanish; those about absent things mostly stay |
| Growing up (`childhood.py`) | Does childhood change what a creature can come to understand? | Yes, when maturing and a caregiver come together. Either one alone does not |
| Evolution (`evolve.py`) | Left to selection, do creatures end up with a childhood? | Yes: all four populations kept a long, curious one |
| LLM creature (`llm_agent.py`) | Does the same hold for an agent that can only grow in its memory? | Not yet run with a model |

## The aim: agents that grow up

Most AI agents are assembled: take a trained model, add tools, memory and a persona, and it is as capable on its first day as it will ever be by design. Organica starts from the other end. Its creatures are to be treated more like children than like deployed software: born with little, needing things, acting for themselves, learning from what happens to them, gradually becoming able to do more, and shaped by those who look after them. The hope is that intelligence and individuality are things such an agent grows into.

They are **agents**. Each senses its world, has internal needs, chooses its own actions and learns from the consequences, with no instructions telling it what to do. This is agency in the artificial-life sense. A language-model version with a perceive, recall, decide, act and reflect harness is included as a second kind of creature.

| Part of growing up | State |
|---|---|
| Acts on its own, driven by needs | Built: hunger and sickness shape what it tries |
| Learns from its own experience | Built |
| Becomes an individual through its history | Partly: behaviour diverges between twins |
| Childhood and maturing abilities | Built: growing brain, early plasticity, early curiosity |
| A caregiver who teaches | Built in a simple form: it orders the lessons |
| Genes, life stages and breeding | Built |
| Skills that build on earlier skills | Barely: one rule learned in stages |
| A caregiver who watches and responds to the child | Not yet |
| Creatures that meet each other, communicate or use language | Not yet |

Nothing here shows general intelligence developing. It shows, on one small rule-learning task, that how a creature grows up changes what it ends up understanding.

## Contents

0. [The aim: agents that grow up](#the-aim-agents-that-grow-up)
1. [Motivation](#motivation)
2. [What is and is not new](#what-is-and-is-not-new)
3. [Prior art and related work](#prior-art-and-related-work)
4. [Books](#books)
5. [Related software](#related-software)
6. [The model](#the-model)
7. [Experimental protocol](#experimental-protocol)
8. [Results: twins](#results-twins)
9. [Results: growing up](#results-growing-up)
10. [Results: after Creatures](#results-after-creatures-chemistry-genes-and-breeding)
11. [The language-model creature](#the-language-model-creature)
12. [What was designed and what emerged](#what-was-designed-and-what-emerged)
13. [Limitations](#limitations)
14. [Roadmap and open questions](#roadmap-and-open-questions)
15. [Running the code](#running-the-code)

## Motivation

A deployed AI model has, in the usual arrangement, no childhood. It is trained once, then copied into many short sessions. It can describe a self before it has done anything that would give it one. Adding memory and tools makes it more useful, but its abilities are not something it grew into by living.

Animals, and people most of all, do it differently. They are born unfinished. For a long stretch they are fed and protected, they try things no sensible adult would try, their brains are still changing, and others choose much of what they meet. Alan Turing suggested in 1950 that instead of programming an adult mind we might build a child's and educate it ([Turing 1950](https://doi.org/10.1093/mind/lix.236.433) (not read in full)). Steve Grand's *Creatures* (1996) put organisms with genes, chemistry, neural networks and a life cycle on ordinary home computers, for players to look after. Ted Chiang's *The Lifecycle of Software Objects* (2010) imagined what follows when such beings are raised for years and their histories begin to matter.

Organica takes that idea and makes it small enough to test. Its questions are:

1. Does the way a creature grows up change what it can come to understand, given the same lifetime and the same starting brain?
2. Which ingredients matter: maturation, curiosity, teaching, or their combination?
3. If selection controls the childhood genes, does a childhood appear, and what does it look like?
4. When identical creatures live different lives, which differences last, and where are they stored?

The longer interest is the chain from development to memory to biography to individuality. Each experiment tests one link in a form where the answer can come out against the guess. Several did.

## What is and is not new

Most of the ingredients here are old. Software creatures with drives, learning and breeding date to *Creatures* and before. The idea that starting small or learning easy things first can help a network has been argued both ways since the 1990s. Long childhoods and sensitive periods have already been evolved in neural network models. Memories have been swapped between language-model agents.

What this repository offers is narrower:

- a body with needs, a maturing brain and a scripted caregiver together in one small open testbed, with each part switchable;
- an observation on one rule-learning task: neither maturation nor ordered lessons helped by itself, and the two together did;
- an ablation showing that evolved creatures lose most of their advantage when only the childhood gene is set to zero.

I have not found this combination reported in the work below, which is a reading map and not a systematic search. The results come from one toy task and should be read that way.

It is also not a biological simulator, not a study of autobiographical memory, and makes no claim about consciousness, experience or moral status.

## Prior art and related work

### Artificial life and digital evolution

Von Neumann worked out what a machine would need in order to copy itself, and Christopher Langton later framed artificial life as the study of life as it could be. Reynolds' Boids showed group behaviour arising from local rules ([Reynolds 1987](https://doi.org/10.1145/37402.37406) (not read in full)). In Thomas Ray's Tierra, self-copying programs competed for processor time and memory ("An approach to the synthesis of life", *Artificial Life II*, 1992 (not read in full)). Avida turned digital evolution into an experimental instrument ([Ofria and Wilke 2004](https://doi.org/10.1162/106454604773563612) (not read in full)), used for example to study how complex functions evolve ([Lenski et al. 2003](https://doi.org/10.1038/nature01568) (not read in full)). PolyWorld evolved neural creatures that also learned within their lives (Yaeger, *Artificial Life III*, 1994 (not read in full)). How learning and evolution steer each other was studied by [Hinton and Nowlan 1987](https://openalex.org/W1562393358) (not read in full) and by Ackley and Littman ("Interactions between learning and evolution", *Artificial Life II*, 1992 (not read in full)).

### Creatures and Steve Grand

Each Norn in *Creatures* has a genome, a neural network, a simulated biochemistry with drives, a life cycle and reproduction ([Grand, Cliff and Malhotra 1997](https://doi.org/10.1145/267658.267663) (not read in full)), and players' creatures formed an online ecosystem ([Cliff and Grand 1999](https://doi.org/10.1162/106454699568683) (not read in full)). In *Creation*, Grand argues that lifelike behaviour should arise from many interacting low-level parts and not be written in as rules. He went on to build a robot orangutan, Lucy, to study how a mind might develop. Organica takes these ideas in much reduced form:

| In *Creatures* | Here (`evolve.py`) |
|---|---|
| Biochemistry and drives | Energy, and a toxin that builds up after poison and fades |
| Reward and punishment chemicals drive learning | Each meal's outcome drives the network's weight change |
| Genes that switch on at life stages | Eight genes, several acting by age |
| Baby, child, adolescent, adult | The same four labels, tied to the childhood gene |
| Breeding with crossover and mutation | Yes, with parents chosen by lifetime nutrition |
| A player who looks after and teaches | A scripted caregiver, in `childhood.py` only |
| Language, social life, ageing, death, disease | Not built |

### Starting small, curricula and shaping

Newport proposed that children's limited processing may help them learn language ([Newport 1990](https://doi.org/10.1207/s15516709cog1401_2) (not read in full)), and Turkewitz and Kenny argued that early sensory limits are useful to development ([Turkewitz and Kenny 1982](https://doi.org/10.1002/dev.420150408) (not read in full)). [Elman 1993](https://doi.org/10.1016/0010-0277%2893%2990058-4) found that a recurrent network could learn a complex grammar if either the input was staged from simple to complex or its memory started short and grew. Either one was enough, and he did not combine them. [Rohde and Plaut 1999](https://doi.org/10.1016/s0010-0277%2899%2900031-1) could not reproduce the benefit in related simulations: staged input got in the way and growing memory gave no advantage.

In machine learning, ordering examples from easy to hard became curriculum learning ([Bengio et al. 2009](https://doi.org/10.1145/1553374.1553380) (not read in full)), surveyed for reinforcement learning by [Narvekar et al. 2020](https://arxiv.org/abs/2003.04960) (not read in full). In neuroscience the animal-training practice of shaping has been modelled in a working-memory network ([Krueger and Dayan 2009](https://doi.org/10.1016/j.cognition.2008.11.014) (not read in full)), and [Lee, Sarao Mannelli and Saxe 2024](https://arxiv.org/abs/2402.18361) show analytically that pre-training the parts of a compositional task can speed learning and make it more robust to noise. Deep networks also have periods early in training when a defect in the input does lasting damage ([Achille, Rovere and Soatto 2017](https://arxiv.org/abs/1711.08856) (not read in full)).

Organica's result differs from Elman's: here neither a growing brain nor ordered lessons helped alone, and ordered lessons alone hurt. The task, the learner and what "growing" means all differ, so this is not a replication or a refutation of either study.

### Evolved childhoods and sensitive periods

This is the closest prior art for `evolve.py`. [Bullinaria 2009](https://doi.org/10.1162/artl.2009.15.3.bullinaria.010) evolved neural-network individuals whose parents could protect them while they learned, and a protected period of about half the lifespan emerged when individuals could not reproduce during it, balancing better learning against lost offspring. When reproduction during protection was allowed, the period grew without that brake. Hidden layer size, when evolvable, climbed to its limit. See also [Bullinaria 2007](https://doi.org/10.1145/1276958.1277007) (not read in full) and later work on imitative and direct learning ([Bullinaria 2017](https://doi.org/10.1162/ARTL_a_00237) (not read in full)). [Ellefsen 2013](https://doi.org/10.1162/978-0-262-31709-2-ch059) (not read in full) evolved plasticity that varies with age and reports patterns resembling sensitive periods. Mathematical models of when sensitive periods should evolve are reviewed by [Frankenhuis and Walasek 2020](https://doi.org/10.1016/j.dcn.2019.100715) (not read in full), and evolved learning networks in general by [Soltoggio, Stanley and Risi 2018](https://doi.org/10.1016/j.neunet.2018.07.013) (not read in full).

So "selection produces a long childhood" is not a new finding, and Organica's version is weaker in one respect: its childhood costs nothing beyond the meals a curious or immature creature gets wrong. There is no delayed reproduction and no cost to a parent. The near-maximal brain size at birth agrees with Bullinaria's observation that more capacity was simply selected when it was free.

### Childhood, exploration and caregivers

Gopnik proposes that a long protected childhood lets humans explore widely before they need to exploit what they know ([Gopnik 2020](https://doi.org/10.1098/rstb.2019.0502) (not read in full)). Data from ages 5 to 55 suggest that development resembles a gradual cooling of several learning parameters, not of random exploration alone ([Giron et al. 2023](https://doi.org/10.1038/s41562-023-01662-1) (not read in full)). Organica's early exploration is only the crude random-move version of this. Its caregiver is a fixed script. Recent work studies which kinds of caregiver feedback help child-like language learners ([Liu, Schweitzer and Fourtassi 2026](https://arxiv.org/abs/2609.08576) (not read in full)), which is the kind of responsiveness missing here.

### Developmental robotics and open-ended learning

Developmental robotics builds robots that acquire abilities in stages ([Lungarella et al. 2003](https://doi.org/10.1080/09540090310001655110) (not read in full)), including curiosity that seeks situations where the learner is improving ([Oudeyer, Kaplan and Hafner 2007](https://doi.org/10.1109/tevc.2006.890271) (not read in full)). [MIMo grows](https://arxiv.org/abs/2509.09805) (not read in full) simulates an infant's body and senses changing with age. POET co-evolves environments and the agents that solve them ([Wang et al. 2019](https://arxiv.org/abs/1901.01753) (not read in full)), Animal-AI tests artificial agents with tasks from animal cognition ([Beyret et al. 2019](https://arxiv.org/abs/1909.07483) (not read in full)), and Voyager lets a language-model agent build a skill library in Minecraft ([Wang et al. 2023](https://arxiv.org/abs/2305.16291) (not read in full)).

### Needs, memory and learning systems

Ashby described adaptation as keeping essential variables within bounds, and homeostatic reinforcement learning derives reward from internal needs ([Keramati and Gutkin 2014](https://doi.org/10.7554/elife.04811) (not read in full)). Memory for particular events is often separated from slowly learned knowledge ([McClelland, McNaughton and O'Reilly 1995](https://doi.org/10.1037/0033-295x.102.3.419) (not read in full)), and there is the question of which of two controllers to trust ([Daw, Niv and Dayan 2005](https://doi.org/10.1038/nn1560) (not read in full)). Organica has a crude form of the split, a habit store and a memory store joined by a fixed weight. The "hot stove effect" explains why bad first impressions last: you stop sampling what you think is bad ([Denrell and March 2001](https://doi.org/10.1287/orsc.12.5.523.10092) (not read in full)).

The memory store follows a line of work from Kanerva's sparse distributed memory to versions using sparse N-of-M codes ([Furber et al. 2004](https://doi.org/10.1016/j.neunet.2004.07.003) (not read in full)), including a rank-ordered sequence memory built at Manchester ([Bose, Furber and Shapiro 2005](https://arxiv.org/abs/cs/0611020)). A recent re-examination found that much of the noise robustness of the rank-order design comes from its write rule and only a little from the code ([Bose 2026](https://arxiv.org/abs/2607.02967)). SpiNNaker ([Furber et al. 2014](https://doi.org/10.1109/jproc.2014.2304638) (not read in full)) is an obvious place to run a spiking version of these creatures. The SDM in this repository is a much simpler value-learning stand-in.

### Individuality and identity

Individual differences appear without genetic differences. They grew among inbred mice sharing a large enclosure ([Freund et al. 2013](https://doi.org/10.1126/science.1235294) (not read in full)). Clonal fish isolated at birth in highly standardised tanks still developed repeatable differences in activity, and added social experience did not increase them ([Bierbach, Laskowski and Wolf 2017](https://doi.org/10.1038/ncomms15361)). Such differences have been reported from the first day of life ([Laskowski et al. 2022](https://doi.org/10.1038/s41467-022-34113-y) (not read in full)), and learning has been reported to add to them in flies ([Manna et al. 2026](https://doi.org/10.7554/elife.111235.3) (not read in full)). So "same genome, different individual" is not by itself a result. Levin argues for studying minds across very unusual substrates ([Levin 2022](https://doi.org/10.3389/fnsys.2022.768201) (not read in full)).

Parfit used copying and replacement cases to ask what matters in survival. Buddhist accounts of a person as a process with no fixed owner, brought into cognitive science by Varela, Thompson and Rosch, put the question differently. Organica settles none of this. It reports which parts of a simple system carry which differences in behaviour.

### Language-model agents

Generative Agents gave characters a memory stream and let them live in a small town ([Park et al. 2023](https://doi.org/10.1145/3586183.3606763) (not read in full)). [Takata, Masumori and Ikegami 2024](https://arxiv.org/abs/2411.03252) report that ten initially identical agents developed different behaviour, memories and personality-test types through interaction. [Alisch et al. 2026](https://arxiv.org/abs/2611.31543) swapped persona prompts or accumulated memories between agents, and either swap moved the recipient about 60% of the way toward the donor (a preprint; the swaps used a single donor). [OpenLife](https://arxiv.org/abs/2606.31046) places persistent agents with limited budgets in the open internet. Agents that learn by rewriting their own verbal notes follow Reflexion ([Shinn et al. 2023](https://arxiv.org/abs/2303.11366) (not read in full)).

These systems arrive with language and wide knowledge from pretraining, which makes it harder to say what an individual history contributed. Organica takes the opposite trade: very little ability, with every source of difference visible. Its language-model creature uses invented words to limit what pretraining can supply.

## Books

### Artificial life and emergence

| Book | What it offers here |
|---|---|
| John von Neumann, *Theory of Self-Reproducing Automata* (1966, ed. A. W. Burks) | The formal starting point for machines that reproduce |
| Christopher Langton (ed.), *Artificial Life* (1989) | The founding collection of the field |
| Steven Levy, *Artificial Life* (1992) | Readable history of the early movement |
| George Dyson, *Darwin Among the Machines* (1997) | Long history of the idea of evolving machines |
| Steve Grand, *Creation: Life and How to Make It* (2000) | The thinking behind *Creatures*, from its builder |
| Steve Grand, *Growing Up with Lucy* (2004) | An attempt to build a developing mind in a robot |
| John Holland, *Adaptation in Natural and Artificial Systems* (1975) | Genetic algorithms and adaptation |
| Joshua Epstein and Robert Axtell, *Growing Artificial Societies* (1996) | Social patterns from simple agents |
| Robert Axelrod, *The Evolution of Cooperation* (1984) | How repeated encounters change behaviour |

### Embodiment

| Book | What it offers here |
|---|---|
| W. Ross Ashby, *Design for a Brain* (1952) | Adaptation as keeping essential variables in bounds |
| W. Grey Walter, *The Living Brain* (1953) | Early autonomous robots with lifelike behaviour |
| Valentino Braitenberg, *Vehicles* (1984) | Complex-looking behaviour from tiny wiring diagrams |
| Rodney Brooks, *Cambrian Intelligence* (1999) | Intelligence from layered embodied behaviours |
| Rodney Brooks, *Flesh and Machines* (2002) | The wider argument about humans and machines |
| Andy Clark, *Being There* (1997) | Cognition spread over brain, body and world |
| Andy Clark, *Supersizing the Mind* (2008) | The extended mind |
| Rolf Pfeifer and Josh Bongard, *How the Body Shapes the Way We Think* (2006) | Design principles for embodied agents |

### Evolution, intelligence and mind

| Book | What it offers here |
|---|---|
| Daniel Dennett, *Darwin's Dangerous Idea* (1995) | Design without a designer |
| Daniel Dennett, *From Bacteria to Bach and Back* (2017) | From competence to comprehension |
| Humberto Maturana and Francisco Varela, *Autopoiesis and Cognition* (1980) | Living systems as self-producing |
| Francisco Varela, Evan Thompson and Eleanor Rosch, *The Embodied Mind* (1991) | Enaction, with Buddhist philosophy |
| Evan Thompson, *Mind in Life* (2007) | Continuity of life and mind |
| Terrence Deacon, *Incomplete Nature* (2011) | How purpose and meaning might arise physically |
| Peter Godfrey-Smith, *Other Minds* (2016) | A very different animal mind, the octopus |
| Max Bennett, *A Brief History of Intelligence* (2023) | A staged evolutionary account of brain abilities |
| Joscha Bach, *Principles of Synthetic Intelligence* (2009) | A cognitive architecture with motivation |
| Douglas Hofstadter, *I Am a Strange Loop* (2007) | The self as self-reference |

### Memory and identity

| Book | What it offers here |
|---|---|
| Pentti Kanerva, *Sparse Distributed Memory* (1988) | The associative memory used in simplified form here |
| Endel Tulving, *Elements of Episodic Memory* (1983) | Remembering events against knowing facts |
| Derek Parfit, *Reasons and Persons* (1984) | Copies, replacement and personal identity |

### Development

| Book | What it offers here |
|---|---|
| Alison Gopnik, *The Gardener and the Carpenter* (2016) | Raising children as tending, not building to a specification |

### Fiction

| Book | What it asks |
|---|---|
| Ted Chiang, *The Lifecycle of Software Objects* (2010) | What do we owe software beings we have raised? |
| Greg Egan, *Permutation City* (1994) | What survives when a mind can be copied? |
| Greg Egan, *Diaspora* (1997) | Minds born in software |
| Richard Powers, *Galatea 2.2* (1995) | Does a trained machine understand what it reads? |
| Ian McEwan, *Machines Like Me* (2019) | Living alongside an artificial person |
| Kazuo Ishiguro, *Klara and the Sun* (2021) | Attachment between a child and an artificial friend |

## Related software

| Project | What it is |
|---|---|
| Creatures (1996 onwards) | Commercial game with Norns; the main ancestor here |
| openc2e, https://github.com/openc2e/openc2e | Open-source engine for the Creatures series |
| Tierra, Avida | Digital evolution of self-copying programs |
| PolyWorld | Evolving neural creatures in a shared world |
| LIFE, https://github.com/dominikvytisk/life-simulation | Browser artificial life with genomes, brains, memory and communication, with behaviour left unscripted |
| Clockgrove, https://github.com/clockgrove/clockgrove | Persistent worlds separating physical truth from what characters believe |
| SpiNNaker | Neuromorphic hardware and software for spiking networks |
| memory-under-constraints, https://github.com/joyboseroy/memory-under-constraints | Sister repository comparing memory mechanisms under resource limits |

Several of these are far richer than Organica. Its narrower aim is a controlled test: identical creatures, separate lives, a common world, and parts that can be exchanged.

## The model

### World
- Each creature has its own 10x10 grid that wraps at the edges, holding 25 objects.
- There are 24 object types. A given world uses 12 of them.
- Each type is either food (+1) or poison (-1) according to that world's rules.
- An eaten object is replaced by a new one on a random free cell.
- With probability 0.1 a meal's outcome is flipped. This is one source of luck.
- Optionally (`turnover`), uneaten objects are replaced now and then. It is off in the twin experiments.

### Body
- Energy lies between 0 and 1. Each step costs 0.01; food adds 0.08 and poison removes 0.08.
- Low energy raises the appeal of every occupied cell, so a hungry creature takes more chances.
- There is no death in this version.

### Senses and action
The creature sees the four neighbouring cells and moves into one, chosen by softmax over their values (temperature 0.25) with 2% random moves. Moving onto an object eats it.

### Object codes
Each type has 6 active features out of 48, weighted by rank (1, 0.8, 0.64 and so on) and normalised. Types share some features, so learning about one spills over to others.

### Stores
- **Habit:** a weight per feature, updated by the delta rule `w += 0.1 * (outcome - w.x) * x`.
- **Episodic memory:** a ring buffer of the last 64 meals (type and outcome). Recall is a similarity-weighted average that is sharply peaked on the same type. The oldest meal is overwritten.
- **SDM:** 256 hard locations; each type activates the 8 best matching ones with rank weights; each location keeps a running estimate of outcome.
- **None:** habit only.

### Combining them
`value = (1 - k) * habit + k * memory`, where `k = lam * confidence`, `lam = 0.5` by default, and confidence falls to zero for things not in memory.

### What twins share
Object codes, memory addressing and a blank starting state. Newborn creatures behave identically, which a test checks.

## Experimental protocol

1. **Separate lives.** 32 twin pairs live for 5,000 steps. In the *different* condition every creature has its own object types and rules. In the *same* condition all share one set, so only luck differs.
2. **Swap.** At the end of life, memories are exchanged on copies of the creatures. Controls: a stranger's memory, and the twin's memory with contents attached to the wrong keys.
3. **Common world.** All creatures move to one rule set with 12 types for 10,000 steps, either normally or with 50% random moves.
4. **Measurement.** The *phenotype* is the probability of approaching each type, computed at half energy without learning. The *gap* is the mean absolute difference between twins. It is reported separately for types present in and absent from the common world.

Each condition is run with 20 seeds. Intervals in the figure are 95% across seeds.

## Results: twins

![differences between twins](results/figure.png)

Episodic memory, capacity 64:

| | end of separate lives | after common world: types present | types absent |
|---|---|---|---|
| different lives | 0.42 | 0.05 | 0.29 |
| same world, luck only | 0.05 | 0.05 | 0.06 |

1. **A shared world erases differences about what it contains.** Differences about things it no longer contains mostly survive.
2. **A bounded memory did not make individuality last longer.** On absent types, creatures with episodic memory (0.29), SDM (0.29) and no memory (0.30) ended about the same. The buffer fills with recent events, so what survives is in the habit weights.
3. **A memory that never forgets does preserve more** (0.36 against 0.29 on absent types), but adapts more slowly to the new world (0.17 against 0.08 on present types at step 2,000). *Exploratory.*
4. **Lasting false fears appeared only in cautious creatures.** The expectation was that creatures would keep avoiding food they once learned was poison. With default settings false fears fell from 0.35 to 0.00. With low temperature, no random moves and no hunger effect, 0.09 of food types were still feared at the end, against 0.01 of poisons still trusted. *Exploratory.*

### Memory swaps

0 means the creature still behaves like itself, 1 like its twin.

| memory weight `lam` | twin's memory | a stranger's memory | difference |
|---|---|---|---|
| 0.25 | 0.15 | 0.05 | 0.10 |
| 0.50 | 0.39 | 0.15 | 0.24 |
| 0.75 | 0.57 | 0.23 | 0.34 |

Behaviour follows the transplanted memory roughly as far as `lam` allows, and `lam` was chosen by hand. So this does **not** show that identity lives in memory. Swapping memories between agents has been done before, in language-model societies ([Alisch et al. 2026](https://arxiv.org/abs/2611.31543)). A stranger's memory also scores above zero, because a foreign memory pulls behaviour toward the middle; only the difference column is specific to the twin. For the swap to be informative, a creature has to learn or evolve its own reliance on memory.

Full numbers are in `results/summary.csv` and `results/followup_summary.csv`.

## Results: growing up

Objects have one of 8 colours and 8 shapes. Colours and shapes each fall into two hidden classes, and an object is food when the classes agree. No single attribute reveals the answer. Sixteen combinations are never met during life and are used as the test.

The brain is a two-layer network with 16 hidden units. A childhood lasts the first third of a 24,000-step life and has up to four parts:

- **growing brain:** 2 hidden units at birth, 16 by the end of childhood
- **early plasticity:** learning rate starts three times higher and settles
- **early exploration:** half of moves are random at birth, 2% after childhood
- **caregiver:** first only shapes of one class are around (so colour decides), then colours of one class are added (so shape decides), then everything

Every arm gets the same lifetime and identical newborn weights. 20 rules, 64 creatures each.

![growing up](results/childhood.png)

Share of objects judged correctly at the end of life. "Gain" is the paired difference from creatures born adult, on objects never met, with a 95% interval.

| | met | never met | gain | gain with food regrowing |
|---|---|---|---|---|
| born adult | 0.88 | 0.64 | | |
| growing brain | 0.84 | 0.59 | -0.05 ± 0.04 | -0.05 ± 0.04 |
| early plasticity | 0.85 | 0.60 | -0.04 ± 0.02 | -0.03 ± 0.03 |
| early exploration | 0.91 | 0.70 | +0.06 ± 0.02 | +0.05 ± 0.02 |
| maturing child (all three) | 0.87 | 0.64 | 0.00 ± 0.04 | -0.01 ± 0.04 |
| adult with caregiver | 0.81 | 0.57 | -0.07 ± 0.04 | -0.12 ± 0.05 |
| curious with caregiver | 0.86 | 0.66 | +0.02 ± 0.03 | -0.05 ± 0.05 |
| **child with caregiver** | **0.93** | **0.85** | **+0.21 ± 0.08** | **+0.14 ± 0.07** |

1. **Maturing alone did not help.** A growing brain and early plasticity each hurt a little.
2. **Teaching alone hurt.** An adult given easy lessons first ended worse than one thrown into everything.
3. **Together they helped a lot.** A maturing child with a caregiver understood unmet combinations far better, in 18 of 20 worlds.
4. **Curiosity plus lessons is not enough** to reproduce this, so the growing brain, the early plasticity or both are needed once lessons are ordered. Which one has not been separated.

The nearest study is [Elman 1993](https://doi.org/10.1016/0010-0277%2893%2990058-4), where either staged input or a growing memory was enough on its own. Here neither was. [Rohde and Plaut 1999](https://doi.org/10.1016/s0010-0277%2899%2900031-1) found no benefit from either in related simulations, so effects of this kind should be expected to depend on the task.

"Never met" can fall below 0.5: a creature that adds up separate impressions of colour and shape, without the rule, is systematically wrong on the held-out pairs.

The second column of gains repeats everything in a world where food regrows. Without regrowth a creature that learns to avoid poison eats only the food, and its world slowly fills with poison.

## Results: after Creatures: chemistry, genes and breeding

Here nobody designs the childhood. Eight genes set its length, brain size at birth, early plasticity, early curiosity, adult learning rate, how strongly hunger and sickness act, and how fast toxin clears. 64 creatures live a full life, parents are chosen by how well they fed, and children get crossed and mutated genes. Nothing learned is inherited, and every generation meets a new rule, so selection can only act on the way of learning. There is no caregiver. Four independent populations, 40 generations.

![evolution](results/evolution.png)

Evolved genes against unselected random genes, on four rules neither had met:

| | nutrition | met | never met |
|---|---|---|---|
| evolved (range over 4 populations) | 398 to 411 | 0.93 to 0.96 | 0.74 to 0.80 |
| evolved, childhood removed | 234 to 257 | 0.83 to 0.85 | 0.51 to 0.57 |
| random genes | 199 | 0.79 | 0.54 |

- **Selection kept a childhood:** 0.52 to 0.64 of life in all four populations.
- **It is what makes them good.** Setting only the childhood gene to zero loses most of the advantage.
- **Mostly a curious, plastic childhood, not a small brain.** Evolved creatures were born with 13 to 15 of 16 units, in line with the growing brain hurting when there is no caregiver. Curiosity ended near the upper limit I allowed (0.6).
- **Felt sickness was almost switched off.** The gene that makes a sick creature warier fell close to zero.

Long evolved childhoods and sensitive periods have been reported before ([Bullinaria 2009](https://doi.org/10.1162/artl.2009.15.3.bullinaria.010); [Ellefsen 2013](https://doi.org/10.1162/978-0-262-31709-2-ch059) (not read in full)). Childhood here has no reproductive cost, so its evolved length says little about how long a childhood should be.

Run `python evolve.py --story` to read one creature's life:

```
  2000  child      brain 10  hunger 0.47  toxin 0.61  ate good 117 bad 108  understands 56%
  8000  adolescent brain 14  hunger 0.18  toxin 0.47  ate good 120 bad  55  understands 92%
 16000  adult      brain 16  hunger 0.07  toxin 0.29  ate good 104 bad  34  understands 100%
```

A first version of this experiment was unusable: hunger and toxin sat at maximum for nearly the whole life, so the chemistry did nothing, and lives were too short to learn the rule. The results above come after changing the energy and toxin constants, doubling the lifetime and letting food regrow.

## The language-model creature

`llm_agent.py` puts a language model in the role of the creature. The harness is: perceive an object, recall a diary of meals and a page of notes, decide to eat or leave, feel the outcome, and every ten encounters rewrite the notes. Colours and shapes are invented words, so prior knowledge cannot say which are safe.

The weights never change, so growing up can only happen in the diary and notes: a child's grow with age, it is curious early, and a caregiver orders its lessons. It is much smaller than the other experiments (a 4 by 4 rule, 80 encounters), and the default run is 24 creatures and about 2,500 model calls.

It has been checked with a stand-in that only looks things up in the diary. **It has not been run with a real model, so there are no results.**

```
export LLM_BASE_URL=https://api.groq.com/openai/v1   # or http://localhost:11434/v1 for Ollama
export LLM_API_KEY=...
export LLM_MODEL=...
python llm_agent.py --seeds 4 --out runs_llm         # resumes if stopped
```

With four seeds, expect only large differences to be visible.

## What was designed and what emerged

| Designed by hand | Came out of the runs |
|---|---|
| Senses, movement, energy | Which things each creature approaches or avoids |
| Both learning rules | How far twins drift apart |
| Effect of hunger on choice | Which differences survive a shared world |
| The weight `lam` | False fears in cautious creatures |
| World rules and object codes | |
| The childhood parts and the caregiver's lesson order | That they help only in combination |
| Which genes exist and their ranges | A long, curious childhood under selection |

## Limitations

- The large gap after different lives is expected: the twins were taught different rules.
- The world is very simple. There is no social contact or language.
- One task. The childhood results may not carry over to others.
- The caregiver knows the rule and follows a fixed script; it does not watch the child.
- The adult learning rate in `childhood.py` was tuned on adults born that way.
- In evolution, removing childhood removes small brain, plasticity and curiosity at once.
- Creatures live on separate grids and never meet.
- One main parameter setting per arm, chosen without tuning.
- Results 3 and 4 were added after seeing the first run and need fresh tests.
- The SDM is a small stand-in and says nothing about N-of-M or spiking memories as published.
- Childhood has no reproductive or parental cost, which earlier work shows matters for how long it evolves to be.
- The related-work section is a reading map, not a systematic review.

## Roadmap and open questions

| Next step | Question |
|---|---|
| Separate growing brain from plasticity under a caregiver | Which one makes teaching work? |
| A caregiver that watches the child and chooses the next lesson | Does responsive teaching beat a script? |
| Evolve with a caregiver present | Does selection then favour a small brain at birth? |
| Skills that depend on earlier skills | Can a creature learn late what it could not learn without early stages? |
| Run the language-model creature | Does growing memory help an agent whose weights are fixed? |
| Pluggable memories, including N-of-M and spiking versions | Does the memory design change the life? |
| Creatures that meet | Can they learn from, or about, each other? |
| Later | Communication, language, traditions that outlast individuals |

Open questions this model cannot yet address: what would make a memory autobiographical, whether a creature can model itself, and whether social recognition is part of being the same individual.

## Running the code

```
pip install -r requirements.txt
python test_organica.py
python experiment.py --seeds 20      # about 10 minutes on one core; resumes if stopped
python analyse.py
python followup.py                   # a few minutes

python test_growing.py
python childhood.py                  # about 15 minutes on two cores
python childhood.py --turnover 0.4   # the same with food regrowing
python evolve.py                     # about 30 minutes on two cores
python evolve_check.py               # childhood removed from evolved creatures
python evolve.py --story             # one creature's life
```

`experiment.py` skips runs already in `results/runs.csv`. Delete that file after changing the model.

| File | Contents |
|---|---|
| `organica.py` | Creatures, memories, world |
| `experiment.py` | Main protocol |
| `followup.py` | Exploratory checks |
| `analyse.py` | Summary table and figure |
| `test_organica.py` | Sanity tests |
| `childhood.py` | Growing up and the caregiver |
| `evolve.py`, `evolve_check.py` | Chemistry, genes, breeding |
| `llm_agent.py` | Language-model creature and harness |
| `test_growing.py` | Tests for the three above |
| `results/` | Raw runs, summaries, figure |

## Licence

MIT. See `LICENSE`.
