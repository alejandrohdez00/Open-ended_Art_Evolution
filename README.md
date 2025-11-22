# Open-ended Art Generation System

<div align="center">
  <img src="media/output.gif" alt="Romantic mountain example">
  <br>
  <em>Example simulation given input concepts: "Romanticism" and "Mountain".</em>
</div>

&nbsp;

A Python-based research tool for exploring creative AI through artistic evolution. Generates artwork iteratively using GPT-4, measures novelty with CLIP embeddings, and supports multiple experimental conditions for automated creative exploration.

## Quick Start

```bash
# Setup
python -m venv .venv
source .venv/bin/activate  # Unix/Mac - use .venv\Scripts\activate on Windows
pip install -r requirements.txt
export OPENAI_API_KEY="your-key-here"

# Run with config file
python -m art_agents.run --config configs/example_basic.yaml

```

## How It Works

![Open-ended Art Generation System](media/openended-system.png)

1. **Initialize the Concept Pool** with a set of starting concepts (e.g., *mountain*, *romanticism*).
2. **Propose new concepts** based on the experimental condition, an algorithm suggests additional concepts to add to the pool.
3. **Select concepts for creation**: an LLM chooses a subset of concepts from the pool to use in artwork generation.
4. **Generate artwork**: the LLM composes an image prompt incorporating the selected concepts, and an image is produced from that prompt.
5. **Measure novelty**: the system evaluates how different the newly generated idea is from previous ones using embeddings.
6. **Update the Concept Pool** by tracking concept usage and optionally removing concepts that are no longer used.
7. **Repeat** the process for *N* generations.


## Running Experiments

```bash
# Standard experiment
python -m art_agents.run --config configs/example_basic.yaml

# Fast testing mode
python -m art_agents.run --config configs/example_fast_testing.yaml

# LLM simulation
python -m art_agents.run --config configs/example_llm_simulation.yaml

# Resume previous run
python -m art_agents.run --config configs/my_config.yaml --resume runs/previous_run_20240101_120000
```

## Configuration

### Creating a Config File

Copy an existing template:

```bash
cp configs/example_basic.yaml configs/my_experiment.yaml
```

### Required Fields

```yaml
agent_type: "gpt"           # Experimental condition
concepts:                   # Initial concepts
  - "mountain"
  - "romanticism"
num_generations: 10         # Number of generations
```

### Optional Parameters

**Concept Management:**
- `concept_expiry: true` - Enable concept expiry
- `max_unsuccessful_uses: 3` - Max uses before expiry
- `preserve_original: true` - Keep original concepts forever

**Modes:**
- `text_only_novelty: true` - Skip image generation (fast and cheaper testing)
- `low_budget_mode: true` - Limit conversation history (reduce API costs)

**Image Generation:**
- `stable_diffusion: true` - Use Stable Diffusion instead of OpenAI image generator
- `img_size: "1024x1024"` - Image dimensions (1024x1024, 1792x1024, 1024x1792)

**Output:**
- `no_logging: true` - Disable result saving
- `no_visualizations: true` - Skip visualization generation

## Experimental Conditions

- **`gpt`**: GPT suggests concepts and LLM selects from suggestions
- **`random`**: Random concept selection from vocabulary

## Architecture

### Core Components

**Main Orchestrator:**
- [`ArtEvolutionAgent`](art_agents/art_evolution_agent.py) - Coordinates the evolution process

**Concept Generation:**
- [`InspirationProvider`](art_agents/inspiration_provider.py) - Generates concept suggestions (GPT or random)
- [`PromptFormatter`](art_agents/prompt_formatter.py) - Formats prompts for the agent
- [`ArtworkFormatter`](art_agents/artwork_formatter.py) - Formats artwork info and metadata

**Core Systems:**
- [`core/novelty.py`](art_agents/core/novelty.py) - Concept pool management and expiry
- [`core/history.py`](art_agents/core/history.py) - Generation history tracking
- [`core/metrics.py`](art_agents/core/metrics.py) - Image generation and novelty calculation

**Services:**
- [`services/`](art_agents/services/) - LLM, Image, and Embedding services

**Configuration:**
- [`config.py`](art_agents/config.py) - Experimental condition definitions

### Data Flow

```
Initialization → Inspiration Generation → Concept Selection →
Prompt Creation → Image Generation → Novelty Calculation →
Pool Update → Iteration
```

## Output Structure

Results saved to `runs/CONDITION_TIMESTAMP/`:

```
runs/gpt_20240101_120000/
├── images/                      # Generated artwork (full size)
├── info/                        # Generation metadata
│   └── artwork_info_gen_N.json  # Per-generation artwork info
├── messages.json                # GPT conversation history
├── novelty_pool.json            # Concept pool state
├── history.json                 # Generation history with metrics
├── agent.log                    # Execution logs
└── embeddings.safetensors       # Embeddings cache
```

## Requirements

- Python 3.9+
- OpenAI API key
- PyTorch and Transformers for embeddings
- CLIP for novelty calculations
- GPU recommended for faster inference

## Environment Variables

**Required:**
```bash
export OPENAI_API_KEY="your-key-here"
```

## Future Work
- Integrate additional LLMs and image generation models
- Implement better memory management for long-term experiments
- Add alien recombination algorithm in InspirationProvider