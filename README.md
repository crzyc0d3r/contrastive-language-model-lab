# contrastive-language-model-lab

A small, CPU-only **Contrastive Language Model (CLM)**: a model that makes an agent's small, repeated decisions (which tool to call, which move to make, which answer is right) by **retrieval instead of generation**. Pure NumPy, trains in about 20 seconds, no GPU and no downloads.

It reimplements the core ideas of the open-source [Contrastive-LM/CLM](https://github.com/Contrastive-LM/CLM) project (reference model: [Contrastive-LM/CLM-v0.1-8B](https://huggingface.co/Contrastive-LM/CLM-v0.1-8B)) at toy scale, so you can read, run and change every part.

## What it does and why

An LLM picks a tool by generating its name one token at a time. For a decision with a fixed set of options that is wasted work: the application already knows the options and only needs to know which one fits.

A CLM treats the decision as a lookup:

1. **Encode the state.** The current context and the question being asked are embedded together by a *frozen* encoder, then mapped by a small trainable **state head** into a shared vector space.
2. **Encode every candidate action.** A separate **action head** maps each option the application supplies (`jump` / `duck` / `run`, a list of tool descriptions, candidate answers) into the same space. The model never makes up a new option. It only ranks the ones it is given.
3. **Learn which states and actions belong together.** Training uses **InfoNCE**, the contrastive loss behind CLIP and dense retrieval. A batch of N pairs gives an N × N similarity matrix. The true pairs sit on the diagonal and every other cell is a negative. Training is a curriculum with three stages that get harder: Q&A pairs, then Q&A with plausible wrong answers as *hard negatives*, then steps from agent runs.
4. **Turn similarity into a decision.** At inference the model computes `scale × cos(state, action)` for each candidate and applies a softmax. The caller can take the argmax, require a confidence threshold, or **escalate** an uncertain case.

States and actions are encoded **separately**, and that is where the speed comes from. Action embeddings are cached, so an agent choosing among the same options step after step pays for **one encoder pass for the state plus a few dot products**. With three game moves that is 1 encoder input per step instead of 4.

### Limits (they apply to the real model too)

- It **cannot generate** a new action. It only ranks candidates.
- Probabilities are **relative to the supplied candidates**. An out-of-scope request still spreads 100% across the options, so use a threshold (see the poem example in the demo).
- The encoder is frozen, so what the heads can learn is limited by what the encoder represents.

## Architecture

```mermaid
flowchart LR
    subgraph Inference
      S[state text<br/>context + question] --> E1[frozen encoder<br/>backbone.py]
      E1 --> SH[state head<br/>MLP + L2 norm]
      C[candidate actions<br/>supplied by the app] --> AC{action cache<br/>hit?}
      AC -- miss --> E2[frozen encoder] --> AH[action head<br/>MLP + L2 norm] --> PC[(projected<br/>action cache)]
      AC -- hit --> PC
      SH --> DOT[scale x cosine]
      PC --> DOT
      DOT --> SM[softmax over candidates]
      SM --> D{confidence >= threshold?}
      D -- yes --> ACT[choose argmax]
      D -- no --> ESC[escalate]
    end
    subgraph Training [Training: train.py]
      T1[stage 1<br/>Q&A pairs] --> T2[stage 2<br/>+ hard negatives] --> T3[stage 3<br/>agent steps + replay]
      T3 --> L[symmetric InfoNCE<br/>duplicate masking<br/>learned temperature]
      L -. updates .-> SH
      L -. updates .-> AH
    end
```

## Code map

```
contrastive-language-model-lab/
├── clm_lab/
│   ├── backbone.py    # Frozen encoders. FrozenHashEncoder: deterministic hashed word/bigram/char-trigram
│   │                  #   features (default, no weights). OpenAIEmbeddingEncoder: any OpenAI-compatible
│   │                  #   /v1/embeddings server, e.g. vLLM serving Qwen3-8B. Both count encoder inputs.
│   ├── heads.py       # MLPHead: in -> GELU hidden -> proj -> L2 norm, with hand-written backprop
│   ├── infonce.py     # Symmetric InfoNCE: N x N logits, duplicate-action masking, optional hard-negative
│   │                  #   columns, learnable log-temperature clamped at scale 100; returns all gradients
│   ├── model.py       # CLM: wires encoder + state/action heads + Adam; train_step(), decide() with
│   │                  #   threshold/escalation, rank(), two-level action cache, save()/load() (.npz)
│   ├── data.py        # Synthetic curriculum data: knowledge-base Q&A with held-out phrasings,
│   │                  #   same-type hard negatives, tool-routing requests with held-out cities
│   ├── dino.py        # Text T-Rex runner game (jump / duck / run), oracle policy, expert trajectories
│   ├── train.py       # 3-stage curriculum + evaluation after each stage (Q&A, tools, game steps, full games)
│   ├── demo.py        # Tour of a trained model: ranking, probabilities, threshold escalation, out-of-scope input
│   └── benchmark.py   # Encoder inputs per decision (cache on/off) and latency vs. 3..3000 candidates
├── tests/test_clm.py  # Finite-difference gradient checks (InfoNCE, heads), cache behaviour, thresholding,
│                      #   game rules, short end-to-end training on unseen cities, save/load round trip
├── requirements.txt
└── pyproject.toml
```

How the pieces fit: `train.py` pulls pairs from `data.py` and `dino.py` and calls `CLM.train_step`. That step embeds the texts through `backbone.py`, projects them with the two `heads.py` MLPs, computes the loss and gradients in `infonce.py`, and applies Adam. `demo.py` and `benchmark.py` load the saved heads and only call `CLM.decide` / `CLM.rank`.

## Run it

```bash
pip install -r requirements.txt

python -m clm_lab.train --out clm_head.npz      # ~20 s on a laptop CPU
python -m clm_lab.demo --ckpt clm_head.npz
python -m clm_lab.benchmark --ckpt clm_head.npz
python -m pytest -q
```

### Example output

Training (all evaluations use held-out data: unseen question phrasings, unseen cities, unseen game episodes):

```
[eval] untrained      QA acc 0.08 (p_correct 0.07) | tools 0.12 | T-Rex steps 0.48 | T-Rex game score 1/200
[eval] after stage 1  QA acc 1.00 (p_correct 0.99) | tools 0.34 | T-Rex steps 0.05 | T-Rex game score 0/200
[eval] after stage 2  QA acc 1.00 (p_correct 0.99) | tools 0.32 | T-Rex steps 0.05 | T-Rex game score 0/200
[eval] after stage 3  QA acc 0.96 (p_correct 0.91) | tools 1.00 | T-Rex steps 1.00 | T-Rex game score 200/200
```

Stage 3 teaches the agent tasks. Replaying the stage 1–2 data during stage 3 keeps most of the Q&A skill (without replay, Q&A accuracy fell to about 0.33 in our runs). Because the toy Q&A set is saturated after stage 1, stage 2's hard negatives make no visible difference here. They matter when the wrong answers are harder to tell apart from the right one.

Benchmark:

```
T-Rex game, encoder inputs per decision
  action cache off: 4.00 encoder inputs/step
  action cache on : 1.03 encoder inputs/step

Decision latency vs. number of candidates (ms per decision)
  candidates   uncached     cached  speed-up
           3       1.02       0.27      3.8x
          30       4.72       0.31     15.4x
         300      62.42       0.52    120.1x
        3000     376.54       2.38    158.1x
```

The gain grows with the number of candidates and with how often actions repeat. This matches the reference results, where the largest speed-ups were on WikiRacing (many links) and the T-Rex game (the same three moves every step).

### Using a real LLM encoder

The reference model uses a frozen Qwen3-8B as the encoder. To try that setup, serve an embedding endpoint and swap the backbone:

```bash
vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b --runner pooling --port 8090
export CLM_EMB_URL=http://127.0.0.1:8090/v1/embeddings   # optional: CLM_EMB_MODEL, CLM_EMB_API_KEY
```

```python
from clm_lab import CLM, OpenAIEmbeddingEncoder
enc = OpenAIEmbeddingEncoder()
enc.encode(["probe"])                  # sets enc.dim from the server (4096 for Qwen3-8B)
model = CLM(enc)                       # then train as in clm_lab/train.py
```

Heads are tied to the backbone they were trained on. After switching encoders, retrain before loading anything.

## References

- Contrastive Language Models, code and serving: https://github.com/Contrastive-LM/CLM
- Reference weights and datasets: https://huggingface.co/Contrastive-LM
- CLIP (contrastive image–text pre-training with InfoNCE): https://openai.com/index/clip/
