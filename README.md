# Drishiシ

*Have you ever used an AI model and wondered why it re-reads all its training weights even if we are just doing a simple greeting? Or why it fetches all its weights, including those regarding white African elephants, when we are just asking it how to make a coffee?*

## Introducing Drishiシ

Drishi is a revolutionary architecture whose name is derived from Dream. It is an architecture based on the idea that if our context is only asking for coffee, we must only fetch weights related to coffee, nothing else, no African Elephants. *(no offence to Elephants 🐘, elephants are awesome ❤️)*

So... what's Drishi in a nutshell? Lemme explain:

There are 4 core principles that Drishi is built on:

1. No unnecessary thinking about elephants when our task is based on coffee. *(Saves Compute)*
2. If we are not thinking about elephants, then why are we fetching weights for that elephant? Let's skip that too. *(Saves Memory Bandwidth)*

Our architecture is closely related to MoE (Mixture of Experts) architecture, where only experts related to cooking are activated when the required output is a coffee recipe.

So... did I just rebuild the MoE architecture? No, look: how many experts can an MoE model have? 24? 48? 128? The more experts it have, the harder it will be to decide which experts are needed and how to manage their outputs. A coffee recipe might need a chef, as well as a math expert for quantity measurement, plus grammar, communication, and language experts because the user asked for crisp, concise bullet points in Mandarin.

The problem above gets summarized to this:

- More experts = less compute & bandwidth consumption = faster inference.
- Meanwhile, expert selection gets harder, and experts will still be complete units rather than a few thousand weights whose expertise is limited to translating "Coffee" (English) to "Kafei" (Mandarin).

Here our #3 & #4 core principles enter the chat:

3. **Too much sparse, literally too much.** We divided our model so much that our `Drishi v0.9 A1` (310M) has **12,288 micro-blocks** (groups of neurons or weights, or you can say micro-experts). Our original idea was firing actual individual neurons on demand, but Gemini rejected it saying that it would be too chaotic and slow as well.
4. **No Router layer, everything is hardcoded by math.** The core idea is that we will:
   - **Step 1.** Take the context & prefill it, use the output in Step 2.
   - **Step 2.** Math! Math! Math!
   - **Step 3.** Output will be some number.
   - **Step 4.** Math! Math! Math!
   - **Step 5.** Output number will be the direction of the 1st micro-block.
   - **Step 6.** Go in that direction, fetch & do required math with the 1st micro-block.
   - **Step 7.** Put both Step 4's output and Step 6's output into Step 8.
   - **Step 8.** Math! Math! Math!
   - **Step 9.** Output will be the direction of the 2nd micro-block.
   - **Step 10.** Go in that direction, fetch & do required math with the 2nd micro-block.
   - *The cycle will continue & continue & continue...*

*(The above explanation is very rough—for actual accurate technical details, check the `docs/v0.9/` folder.)*

After all this complicated braining, we end up using only the required 1% of the total parameters—that 1% has the necessary information needed to brew a coffee, with no unnecessary thinking about African Elephants. Because that 1% is very tiny as compared to the whole model file, we end up having 100× throughput while still maintaining almost similar quality to the complete model.

Now look: the model is giving 100× higher throughput, and an SSD has 20× slower read speed compared to RAM. `100× / 20× = 5×`, So we end up having 5× the throughput even when offloading the heavy model to an SSD.

## Okay, cool math... does it actually work?

Short answer: yes. Long answer: look at the chart.

![Chart](./docs/v0.9/stage1_v09_vs_v08_vs_dense.svg)

Everything here was trained on free Kaggle 2× T4 GPUs (74,743 consecutive steps with 0 overflow skips and 0 dead micro-blocks out of 12,288). On the same 750M-token Stage-1 dataset:

- `Drishi v0.9 A1` (`Cutie`) hit **1.1471 BPB**, beating `Drishi v0.8` (`1.2071 BPB`) and our iso-data Dense-6M baseline across every domain, while closing 47.7% of the gap to Dense-25M.
- On an actual Android phone CPU (ARM64 NEON, zero PyTorch, pure C++20 `mmap`), the 168 MB `Drishi v0.9 A1` (310M) binary runs at **463 tok/s** in `Cutie` mode and **917 tok/s** in `Lite` mode.
- One checkpoint gives you multiple speed/quality tiers (`Elastic-K`): same `.drishi` file, just pick how many micro-blocks you want to wake up (`Lite` for raw speed, `Cutie` for full quality).

## Models built on Drishi (Reference Checkpoints)

Quick reminder: **Drishi is the architecture.** The models below are reference checkpoints I trained on top of it to prove the idea works outside of paper math. All weights live on Hugging Face.

| Model | Arch | Total Params | Active (Non-Emb) | File Size | Format | Val BPB | Phone CPU Speed (`T=2`) | Weights |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Drishi-0.9-50M (Cutie-only, SFT) | `v0.9` | 55.52M | 2.57M (4.63%) | 32.15 MB | `DRSH v6` (`FLAG_EMB_INT8`) | 1.2500 Pass 1 / 0.7932 SFT* | 629–701 tok/s | [Hugging Face](https://huggingface.co/Cloak121210/Drishi_v0.9_50M) |
| Drishi-0.9-A1 (Cutie / Lite, Base) | `v0.9` | 310.37M | 4.45M / 1.99M | 168.03 MB | `DRSH v6` | 1.1471 / 1.2415 | 463 / 917 tok/s | [Hugging Face](https://huggingface.co/Cloak121210/Drishi_v0.9_checkpoint) |
| Drishi-0.8 (Cutie / Lite, Base) | `v0.8` | 206.92M | ~2.4M / ~0.9M | 107.60 MB | `DRSH v5` (`--attn-int8`) | 1.2071 / 1.4311 | ~891 / ~2,109 tok/s | [Hugging Face](https://huggingface.co/Cloak121210/Drishi_v0.8_checkpoint) |

*\*SFT val BPB uses a fallback 4.0 bytes/token ratio.*

## Wanna run it yourself?

No PyTorch, no llama.cpp, no heavy frameworks needed for inference. Just run this one-liner (works on Android Termux, Linux, and macOS):

```bash
curl -fsSL [https://raw.githubusercontent.com/LevitatingCloak/Drishi/main/setup.sh](https://raw.githubusercontent.com/LevitatingCloak/Drishi/main/setup.sh) | bash
```

It clones the repo, compiles the C++20 runtime, grabs a checkpoint from Hugging Face, and drops you straight into chat.

## What's inside this repo?

- `v9/` — Active v0.9 architecture (310M A1 & 50M Cutie), `bmm_dyn` trainer, SFT builder, DRSH v6 exporter, and C++20 NEON runtime.
- `v4/` — Frozen reference for v0.4, v0.6, and v0.8 (DRSH v4 & v5), Triton kernels, 750M dataset builder, `tokenizer_v08.json`, and Dense baselines.
- `trainer/` — Frozen archive of the original v0.1 pure-C++ byte-level trainer.
- `infer/` — Frozen archive of the original v0.1 Python `mmap` reference inference.
- `docs/` — Full v0.9 specs, v0.8 & v0.9 devlogs, Kaggle scripts, and SVG benchmark charts.
- `data/` — Original v0.1 sanity dataset.
- `LICENSE` — Apache License 2.0.

## Reality check (what's rough right now)

I'd rather tell you upfront than let you find out the hard way:

- **Small training budget:** These checkpoints are trained on 750M tokens on free Kaggle T4s, so they are proof-of-concept base/SFT models, not ChatGPT replacements. Expect quirky completions and occasional loops on out-of-distribution prompts.
- **Quantization is touchy with SimHash:** Naive PTQ on attention projections or embeddings shifts SimHash bucket bits and breaks routing. That's why we built `--attn-int8` and `FLAG_EMB_INT8` into the exporters.

For the full math, ablations, and devlogs, check the `docs/v0.9/` and `docs/v0.8/` folders.

## License

Apache License 2.0. Do whatever you want within it, just keep the notice.