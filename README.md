# Altruism Engine — Senior Project

An evolutionary neural-network ecosystem that studies how altruistic vs. selfish food-sharing strategies emerge under predator pressure. 300 agents across 3 species, each controlled by a batched 10-hidden-layer feed-forward network, evolve over thousands of generations in a shared 2D environment with 10 predators ("chasers") hunting them.

Built as my high-school senior project (BASIS Independent Fremont, 2025). Graded F30 / 100%.

---

## The setup

Every agent is a feed-forward neural network that takes a 10-ish dimensional state vector — nearest food distance + angle, nearest agent distance + angle, nearest chaser distance + angle, its own size, its altruism gene, and edge-proximity terms — and outputs one of four cardinal-direction moves. Agents belong to one of three species with radii `[6.0, 3.0, 1.5]`; bigger agents move faster (step size scales with radius) but are easier targets.

Food spawns continuously. When two or more agents overlap the same food spot, one of two sharing rules fires:

**Altruism mode** — the food is split in proportion to agent sizes. Bigger agents get a bigger slice, but everyone eats something.

**Steal mode** — the single largest agent gets the whole food spot. If multiple agents are tied for largest, nobody eats. Smaller agents get nothing.

Chasers hunt agents. Getting caught costs 30 fitness points and freezes the agent for 900 frames (~15 s at 60 fps). Walking into the edge of the environment costs 2 fitness per step.

Every generation, each species' top-performing 10% of agents are cloned forward with their weights mutated at rate 0.1. The other 90% are replaced. Over 3000 generations, this selection pressure shapes very different behavioural strategies depending on which food-sharing rule is active.

## The implementation

All 300 agents' networks are packed into a single `BatchNeuralNetwork` module whose weights are 3D tensors of shape `(N_agents, input_dim, output_dim)`. Each forward pass is one `torch.bmm` call per layer — roughly a 60–100× speedup over looping 300 individual networks. The simulation itself runs on CPU or CUDA; a single generation takes a few seconds on a mid-range GPU.

### Key constants

```python
ENV_SIZE          = 1000        # square environment side length
FOOD_RADIUS       = 2           # per food spot
FOOD_SCORE        = 10          # fitness reward per eaten food
EDGE_PENALTY      = 2           # per-step penalty for touching boundary
NUM_AGENTS        = 300         # split across species
INITIAL_FOOD      = 100         # food spots at generation start
GENERATIONS       = 3000        # evolution length
SPECIES_RADII     = [6.0, 3.0, 1.5]
NUM_CHASERS       = 10
CHASER_RADIUS     = 4.0
CHASER_FREEZE_TIME= 900         # frames; an agent is frozen this long after being caught
CHASER_PENALTY    = 30          # fitness cost per catch
```

### Top-level structure

| Class / fn | Role |
|---|---|
| `BatchNeuralNetwork` | 10-hidden-layer FFN batched across all agents via `torch.bmm`. |
| `AgentPopulation` | Per-species container: positions, fitness, brain, evolve() step. |
| `FoodSpot` | A food instance — position, eaters list, consumption resolution (altruism vs. steal). |
| `Chaser` | A predator — movement, catch detection, freeze management. |
| `Simulation` | Drives the ecosystem: one `run_generation()` = one evolutionary epoch. |
| `SingleAgentNetwork` | Unbatched replay network, used by `load_best_agent()` to run a saved champion. |
| `load_best_agent(filename)` | Load a saved `.pth` and return a playable single-agent network. |

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

> **Heads up — Colab paths.** The original project ran on Google Colab with Google Drive mounted at `/content/drive/`. `main.py` still saves checkpoints to `/content/drive/My Drive/Colab Notebooks/…`. If you're running locally, that path will fail; either create the folder, symlink it somewhere writable, or edit the two `torch.save` call sites (lines ~122 and ~434) to a local directory before running. I've left them intact to keep the Colab workflow reproducible.

### Toggling altruism

`main.py` has a single line near the top:

```python
altruism_enabled = True  # set False for steal mode
```

Flip it and re-run. Each run saves the top agent per species with its mode tagged in the filename (`best_agent_radius_60_altruism.pth`, `best_agent_radius_15_steal.pth`, etc.).

### Hardware

Runs on CPU, but a GPU (any recent NVIDIA card) cuts generation time from ~3s to ~0.3s. The script auto-detects CUDA via `torch.cuda.is_available()`.

## What I found

*(Short version — the full abstract is in the [senior project abstract](https://github.com/sakethpilli007/senior-project-altruism).)*

Agents in altruism mode converge on cooperative swarming behaviour within a few hundred generations: medium- and small-species agents stay close to food hotspots and let large agents approach, since they'll still get a slice. Steal mode produces territorial behaviour: smaller species learn to avoid large agents entirely and scavenge at the edges where the big ones don't bother to go. Both modes show clear chaser-avoidance patterns — agents cluster near edges because chasers grid-restricted movement makes cornered escape easier than open-field.

## Files

| File | Purpose |
|---|---|
| `main.py` | Simulation, training loop, and champion-save logic. |
| `requirements.txt` | `torch`, `numpy`. |
| `.gitignore` | Python + model-checkpoint ignores. |
| `LICENSE` | MIT. |

## Acknowledgements

Advised by the BASIS Senior Project program. Concept inspired by the long tradition of evolutionary simulation work — Dawkins' memes, Ray's *Tierra*, and contemporary neuroevolution (HyperNEAT, EvoRL). No claims to novelty; this is a learning project exploring how classical selection dynamics interact with neural-network controllers.

## License

MIT — see [LICENSE](./LICENSE).
