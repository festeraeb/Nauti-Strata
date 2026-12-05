# Inkling 2 Mini

Back to [README.md](../../README.md)

**Inkling 2 Mini** by Thinking Machines: a file of 9 to 18 GB. It is experimental here. It has run on Linux with an
RTX 4090 D (24 GB) and an RTX 5090, on Windows with an 8 GB laptop card and on a Mac with an M5 Ultra (a beta there). It
reads pictures too. Its 24 layers of weights run as 48: the twelve in the middle run three
times for every token. Forty of the 48 look back 1,024 tokens only, so a long conversation takes little VRAM:
32,768 bytes a token.

## How fast is it?

Measured on an RTX 4090 D (24 GB) with a Xeon Gold 6330 and 62 GB of RAM on Linux (`python polystrata.py benchmark --model <id> --prompt-tokens 24000`, three runs after warm-up; the card holds every expert of all four sizes, and the default drafter is `Inkling-2-Mini-DFlash2-mix.safetensors`):

| Size | Drafter | Writes answers (median / fastest) | Writes after a 24K prompt | Reads a 24K prompt (median / fastest) | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| **UD-Q4_K_XL** (24 GB default) | DFlash2 (default) | 219.6 / 220.5 tokens/s | 180.3 tokens/s | 3,103 / 3,106 tokens/s | 20.9 GiB |
| **GSQ-RCO IQ3_S** | DFlash2 (default) | 255.2 / 257.1 tokens/s | 192.5 tokens/s | 4,202 / 4,202 tokens/s | 15.1 GiB |
| **UD-Q3_K_XL** | DFlash2 (default) | 256.0 / 268.2 tokens/s | 192.1 tokens/s | 3,273 / 3,284 tokens/s | 17.1 GiB |
| **UD-Q2_K_XL** | DFlash2 (default) | 238.4 / 239.0 tokens/s | 197.7 tokens/s | 3,904 / 3,905 tokens/s | 12.7 GiB |
| **UD-Q4_K_XL** | `--no-draft` | 140.6 / 140.9 tokens/s | 117.0 tokens/s | 3,105 / 3,106 tokens/s | 19.3 GiB |
| **GSQ-RCO IQ3_S** | `--no-draft` | 151.5 / 151.5 tokens/s | 124.3 tokens/s | 4,213 / 4,218 tokens/s | 13.2 GiB |

Earlier comparison without speculative decoding on an RTX 5090 (32 GB) with a Xeon Platinum 8470Q (25 vCPU) and 90 GB of RAM, on Linux. The card holds
every expert of all three sizes. Each run writes 256 tokens, the most likely one each time, at a 32K context, and each
number is the range of three runs.

| Size | Writes after a 19-token prompt | Writes after a 10,081-token prompt | Reads that prompt |
| --- | ---: | ---: | ---: |
| **UD-Q4_K_XL** | 111-112 tokens/s | 109 tokens/s | 3,290-3,300 tokens/s |
| **UD-Q3_K_XL** | 114 tokens/s | 110-112 tokens/s | 3,360-3,450 tokens/s |

llama.cpp on the same card, run in turns with the above on the same prompts (commit 29b52d3 with the fix of its
pull request 32704, `llama-server -ngl 99`):

| Size | Writes after a 19-token prompt | Writes after a 10,081-token prompt | Reads that prompt |
| --- | ---: | ---: | ---: |
| **UD-Q4_K_XL** | 82-83 tokens/s | 76-77 tokens/s | 1,540-1,550 tokens/s |
| **UD-Q3_K_XL** | 84-86 tokens/s | 77-78 tokens/s | 1,510-1,530 tokens/s |

Both runs print the three likeliest tokens of every step, which the comparison below reads; that costs a little.
Without it, UD-Q4_K_XL writes 127-129 tokens/s after the short prompt and 124 after the long one, and reads the long
one at 3,280-3,320 tokens/s (six runs each); the README's benchmark measures 128.

The two start with the same tokens. For UD-Q4_K_XL the first 13 after the short prompt and the first 14 after the
long one are the same, and they part at a step whose two leading candidates are nearly as likely (0.35 against 0.34,
and 0.028 against 0.028). For UD-Q3_K_XL the first 13 and the first 40 are the same.

On an RTX 30 card or newer, UD-Q2_K_XL's MXFP4 experts (the down of one layer) are multiplied on the int8 tensor
cores while it reads a prompt, with the prompt's numbers rounded to 8 bits, as the file's other experts already are.
On an RTX 3090 that reads a 2,048-token prompt 3.1% faster (2,068 against 2,005 tokens/s) and an 8,192-token one 1.0%
faster. Against a run with every product in halves, it moved the answers no more than the other int8 products do on
a 302- and an 8,192-token prompt (one prompt each). `STRATA_PREFILL_MXFP4=fp16` keeps them on halves, as before.

UD-Q2_K_XL's Q2_0 experts (the down of 12 layers, rows of 1,152 values) go to the same int8 kernel while it reads a
prompt: on an RTX 30 card or newer by default, on an RTX 20 card with `--prompt-int8`. On an RTX 2070 Super with
`--prompt-int8` that reads a 2,048-token prompt 3.2% faster (858 against 831 tokens/s) and an 8,192-token one 3.4%
faster (902 against 873). Against a run with every product in halves, on six prompts of 302 to 8,192 tokens, the
answers moved about as much as with the other int8 products alone (less on four prompts, more on two).
`STRATA_PF_I8MMA=0` keeps every prompt product on halves.

On an RTX 50 card the engine multiplies the experts kept in NVFP4 (most of them, in both sizes) on the FP4 tensor
cores while it reads a prompt, with the prompt's numbers rounded to about 8 bits instead of 11. That reads a prompt
1.5 to 1.9 times as fast as multiplying them as halves (`STRATA_PREFILL_NVFP4=fp16`). It moves the answers a little:
written after the halves' greedy answers to eight prompts of 19 to 10,124 tokens, 256 tokens each, it gives the same
most likely token at 98.5% of the steps (95.3% to 100% a prompt); the halves run again give 100%. A card that holds
only part of the experts was not measured. Three runs each, 32 tokens written after the prompt:

| Size | Prompt | Halves (`fp16`) | FP4 (the default on RTX 50) |
| --- | ---: | ---: | ---: |
| **UD-Q4_K_XL** | 2,664 tokens | 2,450-2,490 tokens/s | 3,800-3,840 tokens/s |
| | 10,081 tokens | 3,200-3,220 tokens/s | 5,390-5,410 tokens/s |
| | 20,162 tokens | 3,250-3,260 tokens/s | 5,500-5,510 tokens/s |
| **UD-Q3_K_XL** | 2,664 tokens | 2,570-2,600 tokens/s | 3,750-3,880 tokens/s |
| | 10,081 tokens | 3,340-3,360 tokens/s | 5,360-5,400 tokens/s |
| | 20,162 tokens | 3,390-3,400 tokens/s | 5,480-5,510 tokens/s |

On an RTX 20 card (Turing) the engine multiplies the experts as halves while it reads a prompt. With `--prompt-int8`
it multiplies them on the int8 tensor cores, as it does on RTX 30 and newer, with the prompt's numbers rounded to 8
bits with a scale for every 32 (`STRATA_PF_I8MMA=0` turns the int8 products off on every card). It is not the
default on RTX 20 because it moves the answers more: measured on a Quadro RTX 4000 (8 GB),
which holds a third to two thirds of the experts, written after the halves' greedy answers to three prompts of 302
to 8,192 tokens, 64 tokens each, with three files (the two below and an IQ3_S), it gives the same most likely token
at 560 of the 576 steps (97.2%). On an AMD RDNA3 or RDNA4 card (HIP) the same kernel is the default, and
`--no-prompt-int8` turns it off. Prompt speed on the RTX 20 card, three runs each:

| Size | Prompt | Halves (the default on RTX 20) | int8 (`--prompt-int8`) |
| --- | ---: | ---: | ---: |
| **IQ4_NL** | 2,048 tokens | 329-338 tokens/s | 419-447 tokens/s |
| | 8,192 tokens | 355-361 tokens/s | 456-461 tokens/s |
| **UD-Q2_K_XL** | 2,048 tokens | 361-363 tokens/s | 434-439 tokens/s |
| | 8,192 tokens | 347-348 tokens/s | 411-412 tokens/s |

With `--prompt-int8`, an RTX 20 card also multiplies a prompt batch's experts in VRAM in one launch for each
class of rows (up to 32, up to 128, more) over all of that class's experts, wherever their slots are, in place of a
launch for each run of slots that lie one behind the other. The int8 kernel sums each output in the same order
whatever its launch, so the answers are the same to the bit. It was measured +1.8% to +2.5% on prompts on an RTX 2080
Ti (22 GB, every expert in VRAM) and no change on an RTX 2070 (8 GB). `STRATA_POLY_EXPERT_TILES=0` goes back to a
launch for each run.

On an RTX 20 card a prompt's attention runs in a tensor-core kernel shaped for Turing: one layer's call of 1,024 rows
takes 1.0 ms in a sliding-window layer and 18 ms in a full layer at 32K keys (RTX 2070 Super). It rounds the
attention's sums in another order than the kernel before it, which `STRATA_INK_MMA75=0` goes back to (2.8 ms and
39 ms; a 32K prompt reads about 9% slower). Against that kernel's greedy answers to the three prompts above (64 tokens
each, the three files) it gives the same most likely token at 566 of the 576 steps (98.3%).

On an RTX 30 card or newer, most of a prompt's products run on the int8 tensor cores, with the prompt's numbers
rounded to 8 bits. UD-Q2_K_XL's IQ1_S experts (the gate and up of 6 layers) are the exception: they stay on halves
unless `STRATA_PREFILL_IQ1S=int8` is set. On an RTX 3090 that setting reads a 2,048-token prompt 7.7% faster (2,159
against 2,005 tokens/s) and an 8,192-token one 6.7% faster, but on a 302-token prompt it moved the answers more for
each matrix than the other experts' int8 products do, so it is opt-in until more prompts are measured.

On a card that does not hold every expert, a prompt of more than one batch hands each call's row tables to the card
by a kernel, so they no longer wait behind the experts copied over the bus. The answers are the same and no VRAM is
added. On an RTX 2070 Super 8 GB a 2,048-token prompt reads 6.5% faster with IQ4_NL (477 against 448 tokens/s) and
2.7% faster with UD-Q2_K_XL; 32,768 tokens read as fast as before. `STRATA_INK_KERNEL_TABLES=0` turns it off.

On a laptop with an RTX 4070 Laptop (8 GB), a Core i7-14700HX and 32 GB of RAM, on Windows, UD-Q3_K_XL has 1,216 of
its 3,072 experts on the card and the rest are computed on the CPU. On a card that does not hold every expert, setup
gives Inkling 2 Mini three settings that read fewer bytes for each token: `--attn-requant q5_k` (the attention's
matrices in 5 bits instead of 8), `--loop-bf16` (the loop controllers in BF16 instead of F32) and `--tail-skip 4`.
A card that holds the whole model gets none of them. Expert swaps stay on: with `--expert-swaps 0` the experts the
card holds stay the ones it loaded, fewer of a token's experts are found there, and the CPU computes more of them
(16-23% slower writing after a 302-token prompt on an RTX 4060 Ti 16 GB, a Quadro RTX 4000 8 GB and an RTX 2070
Super 8 GB, about the same after 8,192). On the laptop, the fastest of three runs, 256 tokens written each; the last
column is how often the most likely token is the same as without the settings, written after their greedy answer to
the 4,526-token prompt:

| UD-Q3_K_XL | Writes after a 25-token prompt | Writes after a 4,526-token prompt | Same most likely token |
| --- | ---: | ---: | ---: |
| None of the settings | 37.8 tokens/s | 41.8 tokens/s | 99.6% (run again) |
| Setup's three settings | 47.7 tokens/s | 50.0 tokens/s | 98.0% |
| The three and `--expert-swaps 0` | 53.6 tokens/s | 52.7 tokens/s | 95.7% |

On the laptop `--expert-swaps 0` writes faster, but it moves the answers more, so setup leaves it out.

For answers closer to the model without them (a high-accuracy mode), `./setup.sh --family inkling
--inkling-small-card off` leaves the three settings out; a later setup run keeps that (`"small_card": "off"` in the
run config, also on a card that holds every expert) until `--inkling-small-card on`. With two cards it applies to the
one card Inkling 2 runs on. An existing run config can also be overridden by adding
`--attn-requant off --no-loop-bf16 --tail-skip 0` at the end of its arguments (the last of each flag counts;
`STRATA_ROUTE_TAIL_SKIP`, the app's "Skip rarely used parts of the model" switch, overrides `--tail-skip`). Writing
is slower on an 8 GB card this way (see the table above).

### Setup's four settings, one at a time

These settings make the answers worse to make them faster. Setup adds three of them by itself, without asking,
whenever the card cannot hold every expert of the size: `--attn-requant q5_k`, `--loop-bf16` and `--tail-skip 4`.
It no longer adds `--expert-swaps 0` (measured below because setup used to); `--inkling-small-card off` (above) leaves the
three out. `--attn-requant q5_k` stores the attention's matrices in fewer bits and `--loop-bf16` the loop
controllers: lossy rounding. `--tail-skip 4` does not compute some of a token's experts at all: on the 8 GB cards
below, with the other three settings, 9% to 27% of a token's expert picks. The answers differ measurably from the model's without them
(the same most likely token at 94.3-95.0% of the steps with all four, against 98.2-99.0% for a second run without
them), and with `--tail-skip` the engine's "experts from VRAM" figure counts the skipped experts as found in VRAM, so
it reads high.

To turn them off, delete `"--attn-requant", "q5_k", "--loop-bf16", "--tail-skip", "4"` from
the `"args"` list of the model's run config, `strata-inkling-<size>.json` in the install's `terminal` folder (for
example `strata-inkling-ud-q3_k_xl.json`), and restart the server. To keep the rounding but compute every expert,
change the `4` after `--tail-skip` to `0`, or add `"env": {"STRATA_ROUTE_TAIL_SKIP": "0"}` to the config. Running
setup again for the size writes the three back into `"args"`; an `"env"` entry you added stays.

Three of them round the numbers more coarsely (lossy). `--tail-skip 4` is different: it leaves experts out. For each
token, an expert that is not on the card and that the router ranks fifth or lower of the token's eight is not
computed at all. While a prompt is read, a group of tokens at a time, an expert is left out only if every token of
the group ranks it fifth or lower.

| Setting | What it does | Kind |
| --- | --- | --- |
| `--attn-requant q5_k` | the attention's matrices in 5 bits (Q5_K) instead of 8: fewer bytes a token, and more VRAM for experts | rounding |
| `--loop-bf16` | the loop controllers in BF16 instead of F32 | rounding |
| `--expert-swaps 0` | no expert moves into VRAM while an answer is written (default 128 on their way at a time for Inkling 2, 64 on Metal) | rounding: the same experts, but more of them on the CPU, which rounds a little differently |
| `--tail-skip 4` | a token's experts ranked 5th to 8th that are not on the card are left out | **skips computation** |

Measured on main d1f711e11, one setting at a time and all four, with ggml-org's IQ4_NL file and with UD-Q2_K_XL
(Unsloth's tensors byte for byte, in the `inkling2_loop` layout). 256 tokens written greedily at a 32K context with
an FP16 KV cache; each number is the median of two runs, in tokens/s:

| Card | Settings | Experts on the card | Writes after 302 tokens | Writes after 8,192 | Reads 2,048 |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 4060 Ti 16 GB, Threadripper 2950X | none | 2,619 of 3,072 | 49.0 | 44.6 | 997 |
| | `--expert-swaps 0` | 2,619 | 41.3 | 42.8 | 965 |
| | `--loop-bf16` | 2,632 | 49.9 | 45.5 | 1,040 |
| | `--attn-requant q5_0` | 2,666 | **54.8** | 49.4 | 1,040 |
| | `--tail-skip 4` | 2,619 | 50.9 | 46.2 | 1,011 |
| | all four | 2,678 | 53.9 | **52.5** | 1,019 |
| Quadro RTX 4000 8 GB, Ryzen 5 5600X | none | 998 of 3,072 | 30.9 | 21.7 | 341 |
| | `--expert-swaps 0` | 998 | 23.8 | 22.8 | 338 |
| | `--loop-bf16` | 1,008 | 29.6 | 20.2 | 346 |
| | `--attn-requant q5_0` | 1,045 | 30.9 | 19.6 | 355 |
| | `--tail-skip 4` | 998 | 31.0 | 19.9 | 352 |
| | all four | 1,055 | 30.9 | 18.3 | 358 |
| RTX 2070 Super 8 GB, Ryzen 5 3600XT, UD-Q2_K_XL | none | 1,986 of 3,072 | 39.3 | 32.7 | 515 |
| | `--expert-swaps 0` | 1,986 | 32.3 | 32.9 | 512 |
| | `--loop-bf16` | 2,008 | 40.0 | 33.4 | 515 |
| | `--attn-requant q5_0` | 2,039 | 43.6 | 34.8 | 517 |
| | `--tail-skip 4` | 1,986 | **43.7** | 37.4 | 516 |
| | all four | 2,061 | 43.0 | **40.5** | 515 |

On the 16 GB card `--attn-requant q5_0` brings most of the gain. With UD-Q2_K_XL on the RTX 2070 Super,
`--tail-skip 4` and `--attn-requant q5_0` bring about the same after 302 tokens (+4.4 and +4.3 tokens/s); after
8,192, `--tail-skip 4` brings +4.7 and `--attn-requant q5_0` +2.1. `--expert-swaps 0` costs speed on every card after
a short prompt: the experts the answer needs stay on the CPU (it computes 8.0 instead of 1.6 ms of experts a token on
the 16 GB card, 23 instead of 6.6 on the Quadro). After a long prompt it costs less: the cache also moves while a
prompt is read, with it or without it. On the Quadro no setting is faster than none beyond the run-to-run spread,
which is wide there (none: 29.5-32.2 tokens/s after 302 tokens, 19.1-24.3 after 8,192).

How much each one changes the answers, written after the greedy answer without any of them to four prompts (302,
112, 2,048 tokens and a short chat; 896 steps). "Again" is a second and a third run without them, the spread of
two runs of the same settings:

| Card, file | Settings | Same most likely token | Mean KL of the top 20 |
| --- | --- | ---: | ---: |
| RTX 4060 Ti 16 GB, Threadripper 2950X, IQ4_NL (2,619 experts on the card) | again | 98.2%, 99.0% | 0.002, 0.002 |
| | `--expert-swaps 0` | 98.1% | 0.011 |
| | `--loop-bf16` | 98.1% | 0.004 |
| | `--attn-requant q5_0` | 95.6% | 0.032 |
| | `--tail-skip 4` | 97.9% | 0.025 |
| | all four | 95.0% | 0.022 |
| RTX 2080 Ti 11 GB, Ryzen 9 3900X, IQ4_NL (1,582 experts on the card) | again | 98.4%, 98.9% | 0.001, 0.002 |
| | `--expert-swaps 0` | 98.9% | 0.002 |
| | `--loop-bf16` | 98.4% | 0.002 |
| | `--attn-requant q5_0` | 97.0% | 0.014 |
| | `--tail-skip 4` | 96.4% | 0.010 |
| | all four | 94.3% | 0.034 |
| Both cards, UD-Q2_K_XL (the whole file on the card) | `--attn-requant q5_0` | 94.6%, 97.0% | 0.014, 0.023 |

`--loop-bf16` and `--expert-swaps 0` give 98.1-98.9%, about as close as two default runs (98.2-99.0%).
`--attn-requant q5_0` moves the answers most of the three rounding settings. With the whole file on the card,
`--tail-skip 4`, `--expert-swaps 0` and `--loop-bf16` change nothing (100%, KL 0). On the 16 GB card one step of most
settings has a KL of 6 to 8, which sets the means there; so does the default with the doorbell off
(`STRATA_POLY_BELL=0`; the doorbell is how the card hands its misses to the CPU one token at a time). The medians
are 0.0002 and 0.0001 (again), 0.0004 (`--expert-swaps 0`), 0.0003 (`--loop-bf16`), 0.0017 (`--attn-requant
q5_0`), 0.0007 (`--tail-skip 4`) and 0.0025 (all four).

`--tail-skip 4` leaves out more the fewer experts the card holds. With it, the engine's "experts from VRAM" count
also takes the left-out experts as found in VRAM, so it reads high. The engine counts the left-out experts only with
the doorbell off. There the VRAM figure reads high too, since the left-out experts drop out of the count it divides
by. Counted that way, of a token's 384 expert picks (8 in each of 48 layer runs):

| Card (IQ4_NL unless named) | `--tail-skip 4` alone | All four (no swaps, so more misses) |
| --- | ---: | ---: |
| RTX 4060 Ti 16 GB | 3.3 left out (0.9%) | 10.4 (2.7%) |
| Quadro RTX 4000 8 GB | 30.8 (8.0%) | 94.1 (24.5%) |
| RTX 2070 Super 8 GB, UD-Q2_K_XL | 9.4 (2.4%) | 35.8 (9.3%) |
| RTX 2070 Super 8 GB, IQ4_NL (4 cores) | not run | 101.7 (26.5%) |

The answers above were measured on the 16 GB card, where it leaves out 0.9%, and on the 11 GB one, where it was not
counted. On an 8 GB card, where it leaves out about a quarter (24.5-26.5%) of the picks with the other three
settings, they were not measured.

A prompt is read a group of calls at a time through each layer run, so the experts that are not on the card cross
the bus once for the group instead of once for every call and every pass of the looped layers.

`--kv fp8` keeps the attention caches in 8 bits instead of 16, which leaves about 0.7 GB more VRAM for the experts at
a 32K context.
`--kv fp8` needs an NVIDIA card from Ampere on. `--kv q8_0` saves about the same (Q8_0 blocks: 8-bit codes and a
16-bit scale for every 32 values) without FP8 hardware: checked on Turing by its kernel test; ran on AMD Windows
([#347](https://github.com/simplexai-labs/PolyStrata/issues/347), RX 9070 XT up to 256K/512K); a Mac refuses it. Both are opt-in and change the answers slightly. Setup takes both as `--kv q8_0` and `--kv fp8` and writes
them into the model's run config; on a card without FP8 hardware (RTX 20, AMD) it says so and leaves `--kv fp8` out.
`--kv q4_0` keeps them in 4 bits (Q4_0 blocks: 4-bit codes and a 16-bit scale for every 32 values), 576 bytes a row
where fp8 takes 1,056. Like `--kv fp8` it needs an NVIDIA card from Ampere on, since only the flash kernel reads a
prompt from it; AMD and Mac refuse it. Measured on an RTX 5050 8 GB (PCIe 3.0 x8, Ryzen 5 5500, 32 GB) with the
IQ4_NL file at a 200K context: 1,144 experts in VRAM at load where fp8 had 1,100, writing 40.1 tok/s in a short chat
(fp8 39.5) and 26.1 after a 73,625-token prompt (fp8 25.1), reading that prompt at 884 tok/s (fp8 886). The gain grows
with the context, as the caches take more VRAM. Opt-in; its codes round the keys and values more than fp8 or q8_0.
With `--kv q8_0`, `STRATA_KV_INT8=1` (the name of Kolibri's opt-in) takes the attention scores of a written token that
reads 32,768 keys or more (only the full-attention layers' tokens do) by `__dp4a`, with the queries quantized to Q8_0
codes too. Written tokens are a token alone (the prompt's last token is read so too) or a window of guessed ones; the
rest of the prompt keeps the float readers, also a chunk of it shorter than 32 rows. The softmax, the values, window
layers and shorter contexts are left as they are. On an RTX 2080 Ti one such layer's attention of a token at 131K went
from 1.76 to 1.57 ms; with the IQ4_NL file, a 131K context and the experts held fixed, KL against the default was
about 1e-6 a token at prompts of 40K to 131K. Off by default: it changes the arithmetic.

On a Mac it runs on strata-poly's Metal engine, as a beta. Measured on an Apple M5 Ultra with 256 GB of unified memory,
UD-Q3_K_XL (`--metal-optimize --metal-memory balanced`, greedy, the median of three rounds run in turn): a 23-token
chat prompt, a 3,845-token editing prompt (256 tokens written) and prompts of 8,192 to 65,536 tokens (64 tokens
written), with setup's default DSpark drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`, which writes the same greedy tokens)
and without it (`--no-draft` at setup):

| Prompt | Reads the prompt | Writes (default, with DSpark) | Writes without DSpark |
| --- | ---: | ---: | ---: |
| **23 tokens** (short chat) | — | 104.7 tokens/s | 85.4 tokens/s |
| **3,845 tokens** (editing) | 2,451 tokens/s | 178.3 tokens/s | 81.8 tokens/s |
| **8,192 tokens** | 2,631 tokens/s | 116.2 tokens/s | 76.2 tokens/s |
| **16,384 tokens** | 2,611 tokens/s | 112.7 tokens/s | 77.1 tokens/s |
| **32,768 tokens** | 2,442 tokens/s | 107.3 tokens/s | 73.1 tokens/s |
| **65,536 tokens** | 2,118 tokens/s | 87.5 tokens/s | 67.7 tokens/s |

Given the 128 tokens the CUDA engine wrote after a 4,526-token prompt (UD-Q3_K_XL), it picks the same most likely token
at 126 of the 128 steps. UD-Q2_K_XL has run there too (73 tokens/s in the short chat). UD-Q4_K_XL has not been measured
on a Mac. Pictures run on Apple Silicon Metal by default through `strata-vision` (about 29x faster than CPU on an M5
Ultra: a 1,012-row screenshot dropped from 3.55 s on CPU to 122 ms on Metal, and a 676-row invoice from 1.93 s to 66 ms,
cosine similarity 0.999998; pass `--vision cpu` to keep vision on CPU). Multi-batch serving (`--batch 2` and `--batch 4`)
runs on Metal as well, reaching 106.9 and 142.9 aggregate tokens/s on IQ3_S (+34% and +79% over a single stream).

## What you need

| | |
| --- | --- |
| **Graphics card** | One **NVIDIA** card with **8 GB of VRAM or more**. It has run on an RTX 5090 (32 GB) and on an RTX 4070 Laptop (8 GB). About 3.7 GB are taken before any expert at a 32K context. Or an **Apple Silicon Mac** (beta): it has run on an M5 Ultra. |
| **RAM** | About **21, 15, 17 or 13 GB** beside an 8 GB card for UD-Q4_K_XL, IQ3_S, UD-Q3_K_XL and UD-Q2_K_XL, the installer's estimate. A 32 GB card holds any of them whole (a 12 or 16 GB card holds IQ3_S whole). On a Mac, setup takes IQ3_S from 24 GB of unified memory and UD-Q2_K_XL below that. |
| **Disk** | 9.7 to 18.2 GB (the model file and its 0.55 GB DFlash2 drafter). |
| **System** | Linux or Windows 10 / 11, and a current NVIDIA driver; or macOS 15 or newer. |

**AMD (HIP), experimental, not ready:** the engine builds for RDNA3 and RDNA4 (gfx1100, gfx1200, gfx1201). It has run
on an RX 7900 XT (gfx1100) and an RX 9070 XT (gfx1201), ROCm 7.2.4, in containers that reach the card through
librocdxg: the HIP tests pass (16 of 16) and so does the Inkling 2 kernel test. Two failures of the first runs are
fixed: the first prompt never finished on any AMD card, and with some experts in RAM the RX 9070 XT crashed. With
every expert on the CPU the answers match an RTX 2070 Super's: on the RX 7900 XT the same most likely token at 61 to
64 of 64 steps after a 302-token prompt, and at 15 to 16 of 16 after 2,048 tokens. On RDNA4 the prompt's FP16 products
go through hipBLASLt, which rounds them differently: after one 2,048-token prompt that is unusually sensitive, the RX
9070 XT's answers differed from CUDA's more than the RX 7900 XT's, and with `ROCBLAS_USE_HIPBLASLT=0` as much as the
RX 7900 XT's; after 302 and 8,192 tokens they match CUDA's. With some experts in RAM a decode token is routed on
the card, which hands the experts it lacks to the CPU through the doorbell, as on NVIDIA: no wait for the host at
each layer. The card's routing rounds a little differently from the host's; `STRATA_POLY_BELL=0` routes on the host
as before. Users have since run it without a container: an RX 9070
XT on Windows 11 with the engine setup built ([#323](https://github.com/simplexai-labs/PolyStrata/issues/323), [#347](https://github.com/simplexai-labs/PolyStrata/issues/347)), an
RX 9060 XT on Linux ([#309](https://github.com/simplexai-labs/PolyStrata/issues/309)), and an RX 9070 XT on Linux ([#342](https://github.com/simplexai-labs/PolyStrata/pull/342)). Use an NVIDIA card or a Mac for now.

Not run yet: `--expert-gpu` on two cards (built but not run), `--layer-split`
on two unequal cards (below; it has run on two RTX 2070 Super), UD-Q4_K_XL on the 8 GB card and UD-Q4_K_XL on a Mac.
Pictures go through Unsloth's `mmproj-F16.gguf`, read on the GPU (CUDA or Apple Silicon Metal) or on the CPU (`--vision cpu`).
Setup downloads the DFlash2 drafter (`Inkling-2-Mini-DFlash2-mix.safetensors`, 0.55 GB) and enables `--draft-model` by default on
a Mac or an NVIDIA card that holds all of the model's experts (`--no-draft` or `--mtp off` at setup leaves it off; on a
card that holds only part of the experts it stays off by default so it does not crowd out cached experts, and `--mtp on`
opts in; it is also left off on AMD, with `--layer-split`, and when `"parallel"` is 2 or more). Several requests at once (`"parallel"`, see [BATCHING.md](../BATCHING.md))
are opt-in on NVIDIA cards and Apple Silicon Macs (up to 16 slots), not with the draft file, not with `--layer-split` and not on AMD. With
`--tail-skip` (setup's small-card flags) a chat's answer can then depend on the other chats writing at the same time. Its
license is Apache 2.0.

**DFlash2 and DSpark drafters (`--draft-model`).** `strata-poly` runs DFlash2 drafters on both CUDA and Metal from either
SafeTensors (`Inkling-2-Mini-DFlash2-mix.safetensors` with mixed I8/NVFP4 weights, or raw BF16 `model.safetensors`) or GGUF
(with `selector_hidden.weight`), and stays compatible with both Unsloth's original DSpark GGUF (`dspark-Inkling-2-Mini-Q8_0.gguf`)
and newer `markov_w2` / `ctx_mix` DSpark files. For target models with Q8_0, Q4_K, or Q5_K output heads, the DFlash2 head is
scored from 2-bit copies of the output matrix (about 150 MB of extra GPU memory; `STRATA_DS2_SCREEN=0` disables it) with an
optional vocabulary shortlist (`STRATA_DS2_SHORTLIST=<file.u32>`). At decode time, AngelSpec D-cut adapts the verified block length
online from drafter confidence (`STRATA_DCUT=0` disables it) and greedy decode fuses verification acceptance with the next block
proposal in a single device sync on CUDA (`STRATA_SINGLE_SYNC=0` disables it; opt-in on Metal with `STRATA_SINGLE_SYNC=1`), keeping exact greedy token parity with drafting off.

## Reading a prompt faster on an NVIDIA card: the NVFP4 expert tile

Inkling 2 Mini's UD-Q4_K_XL stores the experts of layers 0 to 19 as NVFP4. A prompt's expert products turn each weight
block into FP16 in shared memory before the tensor cores multiply it, and two changes make that cheaper:

- The conversion handles eight values at a time (one table lookup for four codes, one FP16 product with the scale)
  where it took one value at a time, and no longer recomputes the scale for every value. It gives the same FP16 values
  (`iq_dequant_f16_test` now checks NVFP4 against ggml's values exactly), so nothing else changes.
- `STRATA_PF_WMMA2=1` (off by default) takes NVFP4 experts through the 128 weight rows x 64 prompt rows tile that
  IQ2_S and IQ4_NL already had: 32 KB of shared memory and 122 registers a thread, two blocks a multiprocessor, where
  the default tile takes 85 KB (gate and up) or 52 KB (down) and 241 registers and runs one. On the cases of
  `gemm_nvfp4_grouped_test` its output is bit for bit the default tile's.

Measured on an RTX 4060 8 GB (PCIe 4.0 x8), Core i9-12900H, UD-Q4_K_XL, a prompt of this repository's C++ source cut to
the token counts below, default `--prompt-batch`, `strata-poly` built from this branch's parent for the baseline
(runs alternated, tokens per second):

| Prompt | Baseline | Conversion change | + `STRATA_PF_WMMA2=1` |
| --- | ---: | ---: | ---: |
| 2,048 tokens, three runs | 468.8 to 472.1 | 508.6 to 509.7 | 583.9 to 591.9 |
| 7,580 tokens | 591.2 | 671.7 | 867.2 |

The decode speed of 512 tokens did not change (41.8 and 42.0 tokens/s on the baseline, 42.0 to 42.2 with the conversion
change, three runs, and 42.2 with `STRATA_PF_WMMA2=1`, three runs). The expert products took 1.65 s of a 2,048-token prompt, 1.42 s after the conversion change
and 0.74 s with the second tile (Nsight Systems, one run each). What is left is mostly the 22.8 GB of copies the card's
missing experts need and 0.5 s of the window where neither a kernel nor a copy runs. With `--stage-ring 1`
(which overlaps those copies with the multiplications) the same prompt read at 627 to 630 tokens/s and
the 7,580-token one at 882. Not run: other cards, other models, HIP.

## Reading a prompt faster on an NVIDIA card: pinned copies for the experts the prompt sends out

On a card that holds only part of the experts, the engine keeps a pinned copy of the ones outside VRAM (the mirror) and
the card copies a prompt's missing experts from it. A prompt also takes VRAM from the expert cache, for its buffers and a
wider staging buffer, and the cached experts of the least value go out to make room. An expert that left with no spare
slot in the mirror to be copied into had no pinned copy, and every batch of the prompt then staged it from the mapped
file through a host copy, with the card idle: on an RTX 4060 8 GB with UD-Q4_K_XL, 30 to 41 of the 64 experts of a
staging round in each of the last three layers, and three calls of 160 to 300 ms (513 MB in the longest) in a
2,048-token prompt.

The experts that will go out are now given their pinned copy when the mirror is made, ranked as the cache ranks them, so
they are staged by the card's own copy and leave with no copy from the card. It takes about the RAM the prompt takes VRAM
(2.0 GiB more, 12.2 GiB of pinned memory in all for this model on that card, and 0.8 s more at load) and is left out when
the mirror and 4 GiB more do not fit in the free RAM. `STRATA_POLY_MIRROR_LENT=0` turns it off.

Measured on an RTX 4060 8 GB (PCIe 4.0 x8), Core i9-12900H, UD-Q4_K_XL, a prompt of this repository's C++ source cut to
the token counts below, default settings, three runs of the 2,048-token prompt (tokens per second):

| Prompt | `STRATA_POLY_MIRROR_LENT=0` | Default |
| --- | ---: | ---: |
| 2,048 tokens | 467.8 to 469.5 | 500.9 to 501.1 |
| 7,580 tokens, one run | 589.7 | 605.1 |

Decode of 512 tokens did not slow (42.1 tokens/s on the unmodified build, 42.5 to 42.6 with this change, three runs
each). Not run: other cards, other models, a card that holds every expert (nothing leaves it), HIP (no mirror there).

## Reading a prompt faster on a card that holds only part of the experts

On a card that holds only part of the experts, a prompt batch copies every expert it lacks through the staging buffer, and
the card multiplies them once they are there; with one buffer the copy of the next layer cannot start until the layer
before has read it, so the multiplications wait on the copies for a third of a long prompt. `STRATA_POLY_STAGE_RING=1`
(`--stage-ring 1`) splits the same buffer into two halves: each round is copied while the one before it is multiplied,
and the next layer's first rounds are copied under this layer's last. It takes no more VRAM, it is off by default, and
it works from `--stage-ahead` tokens (1,024) a batch. Where a layer's next batch finds its experts in the halves, as in a
prompt of several batches, it copies nothing.

Measured on an RTX 4060 (8 GB, PCIe 4.0 x8) with a Core i9-12900H and 30 GB of RAM, on Linux (CUDA 13.4, sm_89), UD-Q4_K_XL (1,001
of 3,072 experts on the card), the prompt read cold with one token written, in tokens/s (the same two tokens written each time):

| Prompt | `--prompt-batch` | Default | `--stage-ring 1` |
| --- | ---: | ---: | ---: |
| 512 tokens | 1,024 | 254-258 | 252-256 (not engaged under 1,024 a batch) |
| 2,048 tokens | 1,024 | 534-539 | 607-612 |
| 2,048 tokens | 2,048 | 616 | 745 |
| 7,580 tokens | 1,024 | 689-695 | 722 |
| 7,580 tokens | 2,048 | 840 | 885 |

A larger `--prompt-batch` reads a long prompt faster by itself (7,580 tokens: 695 to 840 at 2,048) but each token of it costs
1.4 MiB of VRAM, which the expert cache gives up (1,001 experts at 1,024, 842 at 2,048, 527 at 4,096), so the ring is the part
that costs nothing. With the experts' cache frozen (`--expert-swaps 0`) 40 tokens written after the 2,048-token prompt are the
same with and without it. Not measured: a card that holds every expert (nothing is staged there), a CPU share of the
experts, a Mac, an AMD card (the code is the same, not built), and `--layer-split`.

## Writing faster when the CPU computes experts: four NVFP4 rows at a time

The experts the card does not hold are computed on the CPU. UD-Q4_K_XL's are NVFP4 (layers 0 to 19), and the CPU's
NVFP4 dot product was bound by its instructions, not by the RAM: with 14 threads of an i9-12900H it read 42.2 GB/s of
weights where Q4_K and Q8_0 reach the RAM's 63-65 GB/s. The CPU now computes four NVFP4 weight rows against an
activation row at a time (AVX2, and AVX-VNNI where the CPU has it), which loads the activations once for the four
rows and puts a block's codes in order with fewer shuffles: 48.4 GB/s with 14 threads, 12.2 instead of 9.8 GB/s on
one performance core. Every value has the bits of the one-row kernel (`poly_cpu_x4_test`), so the answers do not change.

On an RTX 4060 Laptop (8 GB) with that i9-12900H, UD-Q4_K_XL, 14 threads, a short chat with the experts held still
(`STRATA_FREEZE_EXPERTS=1 --expert-swaps 0`, so the CPU computes the most): 21.3 instead of 19.7 tokens/s once the
runs settled (6 interleaved pairs, faster in each; CPU experts 27.9 instead of 30.8 ms a token), the same tokens in
all 12 runs. With the default settings the CPU experts took 9.0 instead of 9.6 ms a token and the speed was the same
within the noise (40.4 against 39.9 tokens/s, 4 runs each). `STRATA_QUANT_NVFP4_X4=0` turns it off.

## A new install starts from the experts the model picks most

On a card that holds only part of the experts, the engine fills the expert cache with the ones its profile counts as
used most (`--expert-profile`, a file of `layer expert count` lines that the engine adds to as it routes). Setup copies a
profile into the pack the first time it prepares one, and for Inkling 2 Mini there was none, so a new install began
with a cache chosen by no counts and learned its profile from the first answers. `terminal/data/expert-profile-inkling-mini.txt`
is now that first profile.

It was made on the Q4_K_XL file: 29 windows of 1,100 tokens, each read as a prompt with 96 tokens then written, from this
repository's own files, of different kinds: its English documentation (8 windows), CUDA and C++ sources (8), Python (4), the
README in seven other languages (6) and JSON data (3), 13.3 million picks in all. The files the measurements below read
are not among them: `docs/models/inkling.md`, `terminal/strata_control/`, the web pages of `terminal/` and the C++ of the
engine's `poly` directory.

Measured on an RTX 4060 8 GB (PCIe 4.0 x8), Core i9-12900H, 30 GB RAM, the Q4_K_XL file, the engine built from this
branch's parent, one run each, with the profile (`--expert-profile` on a copy of it) and without. Four of the prompts are 2,048 tokens, read cold, 200 tokens then written;
the fifth is the 20 tokens of a short chat turn, 300 then written. For comparison, the profile the engine learned on one
user's own answers:

| Prompt | Experts on the card, none / this / learned | Prompt, tokens/s: none / this / learned | Writing, tokens/s: none / this / learned |
| --- | --- | --- | --- |
| 2,048 tokens of `docs/models/inkling.md` | 1,001 / 1,129 / 1,123 | 463.6 / 524.9 / 525.8 | 38.4 / 38.4 / 38.0 |
| 2,048 tokens of Python (`strata_control`) | 1,001 / 1,129 / 1,123 | 468.3 / 523.8 / 526.3 | 37.4 / 37.5 / 37.4 |
| 2,048 tokens of HTML and JavaScript (`terminal/`) | 1,001 / 1,129 / 1,123 | 470.3 / 522.7 / 526.2 | 39.5 / 38.6 / 38.1 |
| 2,048 tokens of C++ (the engine's `poly` directory) | 1,001 / 1,129 / 1,123 | 468.5 / 526.9 / 529.2 | 37.4 / 38.1 / 37.5 |
| 20 tokens, a chat turn | 1,001 / 1,129 / 1,123 | 24.6 / 36.0 / 35.8 | 40.6 / 40.7 / 40.4 |

A long prompt reads about 12% faster, a short one about 46% (0.81 s to 0.56 s), and writing is the same within what one
run of 200 tokens varies (the share of picks served from the card went from 81.6% to 85.1% on the chat turn). The cache
holds more experts because the engine ranks them by picks a byte, which with a profile favours the 4.3 MiB NVFP4 experts
over the 8.1 MiB Q8_0 ones of the last four layers. Load took 1 to 3.5 s longer in the runs where I timed it (13.0 to 16.5
s with a profile). The 13.6 and 9.1 GB sizes read the same profile; it was not measured on them.

## Install

```sh
./setup.sh --family inkling
```

Add `--model IQ3_S`, `--model UD-Q3_K_XL` or `--model UD-Q2_K_XL` for a smaller size.

## Which model should I pick?

| Size | What it is | Download | RAM beside an 8 GB card |
| --- | --- | ---: | ---: |
| **UD-Q4_K_XL** | 4-bit experts, 8-bit where they write ([Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)) | 18.2 GB | about 21 GB |
| **IQ3_S** | 3.5-bit GSQ-RCO mixed quantization ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)): fits 12 and 16 GB cards whole | 12.0 GB | about 15 GB |
| **UD-Q3_K_XL** | 3- and 4-bit experts mixed ([Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)) | 14.2 GB | about 17 GB |
| **UD-Q2_K_XL** | 1- to 2-bit experts: the smallest ([Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)) | 9.7 GB | about 13 GB |

Each download includes the 0.55 GB DFlash2 draft model (`Inkling-2-Mini-DFlash2-mix.safetensors`). Existing DSpark GGUF
files (`dspark-Inkling-2-Mini-Q8_0.gguf`, both Unsloth's original layout and ISTA-DASLab's `markov_w2` layout) remain
supported via `--draft-model`. For the Unsloth sizes, the installer downloads the main files under the repository's `Mainline_Support`
folder, the layout llama.cpp runs (`inkling2_loop`); `IQ3_S` is fetched directly from ISTA-DASLab's repository (already
`inkling2_loop`, with a BF16 `token_embd` that stays memory-mapped on the host so only 9.52 GB of routed experts compete
for VRAM). The files at the top of Unsloth's repository (architecture `inkling2`, for example UD-IQ3_XXS) are
Unsloth's layout of the same weights: the engine reads them too. Setup takes them with `--gguf-dir` or
`--custom-gguf`; the engine run by hand takes the file as its `--model`.
`setup --custom-gguf <file>` also takes a quantization the installer does not offer (for example IQ4_NL) as a
size of its own: its experts' size and the RAM estimate are read from the file's header, and the VRAM before any
expert is the closest offered size's. `--custom-gguf` is not used on a Mac yet.

## Two or more cards

`--layer-split` puts the first layers on one card and the rest on the next, as for the other strata-poly models.
Each card keeps its layers' weights, attention caches and expert cache. The loop's twelve layers (6 to 17, which
run three times a token) stay on one card, so the second card starts at layer 1 to 6 or 18 to 22; a number inside
the loop is refused. `"auto"` shares the layers by each card's free VRAM and takes 6 or 18, whichever is nearer.
On two cards whose memory bandwidth differs by more than 5%, `"auto"` also estimates a token's time for every
place to start the second card and both card orders, counting the loop's layers three times, and takes the fastest
when it is at least 3% faster: the loop then goes to the faster card, whatever order the cards are listed in. The
log line `layer split auto: the loop ... on the faster card` says when it did. Equal cards get the plain layout.
`STRATA_POLY_CARD_GBS=a,b` gives the cards' bandwidths in GB/s where the driver's figure is wrong (on AMD cards it
is not read, so they get the plain layout unless it is set). This has not been run on two unequal cards yet. The
idea of keeping the loop on the faster card comes from cobra91 and kuraneko1 (the Strata project's PR #6506).
On two RTX 2070 Super 8 GB (IQ4_NL, a 302-token prompt, 256 tokens written, mean of 3 runs) one card wrote 37.0
tok/s, `--layer-split 18` 51.0 and `6` 48.5. Every split (3, 6, 18, 20, `6,18`, `"auto"`) gave one card's tokens and
top-20 probabilities with every expert on the CPU.
Once a token, a card hands the next one the token's residual streams and the loop's inputs, 64.5 KB. The DSpark
drafter (`--draft-model`) runs on one card only.

## How does it work?

A reply is a list of typed blocks: thinking, text, or a tool call with its arguments as JSON. The server turns
them into the same reasoning, content and tool calls as for the other models, so the OpenAI and Anthropic APIs work
as they do elsewhere. A request that asks for no thinking has its prompt end inside the text block, because the
model otherwise opens a thinking block now and then. More in
[BACKENDS.md](../BACKENDS.md#inkling-2-mini-one-card).

Thinking effort can be set per request (`reasoning_effort`) or in the run config using `none` (`0`), `minimal`
(`0.1`), `low` (`0.2`), `medium` (`0.4`), `high` (`0.9`), `xhigh` / `max` (`0.99`), or any explicit number from `0` to
`0.99` (for example `0.7`). When omitted, `UD-Q2_K_XL` defaults to `low` (`0.2`) and `UD-Q3_K_XL` / `UD-Q4_K_XL`
default to `0.4`, keeping thinking concise and avoiding long loops.

Optional LoopCD-Hidden extrapolation at the loop core exit can be enabled with `--loopcd-hidden F` (`0` to `1`,
default `0` = off; `STRATA_INK_LOOPCD_HIDDEN=F` overrides it). For example, `--loopcd-hidden 0.2` on `UD-Q2_K_XL` or
at `low` thinking effort extrapolates the final loop pass away from the first pass with negligible decode overhead and
stays compatible with DSpark speculative decoding across CUDA, HIP, and Metal.

## Checking a change to the engine

Two tools, built with `strata-poly` (CUDA and HIP), check that a change to Inkling 2's code keeps its output:

- `poly_inkling2_test` runs every kernel in `inkling2.cu` on random inputs with the model's shapes and compares them
  with the same math in double precision on the host. Where a fused launch is meant to give the same bits as the
  calls it replaces, it compares the two byte for byte. `--list` names the cases; name some to run only them. It exits
  0 when every check passes, 1 when one fails or none ran, 2 for an unknown case name and 77 with no card (ctest
  skips it).
- `poly_logits_dump MODEL.gguf --tokens @ids.txt --decode @dec.txt --vocab 200058 --out DIR` writes the logits of the
  prompt's last token to `DIR/prompt_logits.f32` and a row for each `--decode` token to `DIR/decode_logits.f32`
  (raw floats, `--vocab` scores a row). Run it with no arguments for the other options (`--greedy N`, `--kv`,
  `--no-graphs`, ...).

Which experts sit on the card changes which code computes them, so pin them for a comparison:
`STRATA_GPU_EXPERTS=N` (a test setting) caches exactly the first N experts of the cache's order and keeps that set
for the whole run (no expert is moved in or out). It is refused with `--layer-split` and `--expert-gpu`, and when
the card cannot hold the N experts. With it the load prints
`strata-poly: cache set N experts fnv HASH`, a hash of the cached (layer, expert) pairs; `N = 0` puts every expert on
the CPU and prints `cache set 0 experts fnv cbf29ce484222325`.

```
STRATA_GPU_EXPERTS=600 poly_logits_dump Inkling-2-Mini-IQ4_NL.gguf --tokens @ids.txt --decode @dec.txt \
    --max-context 4096 --vocab 200058 --out before      # then the same with the other build, --out after
cmp before/decode_logits.f32 after/decode_logits.f32    # and the two "cache set" lines
```
