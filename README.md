# freedom.ssm

Runs language models on your own computer, like [llama.cpp](https://github.com/ggml-org/llama.cpp), but written from scratch in x86-64 assembly.

It is one file of half a megabyte for Windows, Linux or macOS. There is no C compiler, no linker and no library behind it: [NASM](https://www.nasm.us) turns the source into the finished program, and even the headers of the file are written by hand. The chat page, the server, the downloads from Hugging Face and the calculation of the models are all inside.

![The chat page](docs/chat.png)

## Start

**Windows:** download `freedom.exe` from [Releases](https://github.com/maazi-ahmed/freedom.ssm/releases) and double-click it.

**Linux:**

```
curl -L -o freedom https://github.com/maazi-ahmed/freedom.ssm/releases/latest/download/freedom-linux-x64
chmod +x freedom
./freedom
```

**Linux on ARM64** (servers, Raspberry Pi 4 and 5): the same with `freedom-linux-arm64`.

**macOS:**

```
curl -L -o freedom https://github.com/maazi-ahmed/freedom.ssm/releases/latest/download/freedom-macos-x64
chmod +x freedom
./freedom
```

On a Mac with an Apple processor it runs with Rosetta 2, which macOS installs when it is asked: `softwareupdate --install-rosetta`.

The chat page opens in your browser. Choose a model: it is downloaded from Hugging Face, and then you can talk to it.

Models are kept in the folder `models` next to the program. You can also put `.gguf` files there yourself. After the download nothing leaves your computer.

Windows may warn that it does not know the program, because it is not signed. If you would rather not trust a file from the internet, [build it yourself](#build): that takes a few seconds.

## In the terminal

```
freedom                                        the chat page
freedom run                                    choose a model and talk in this window
freedom run unsloth/Qwen3.5-4B-GGUF            a model from Hugging Face, downloaded when it is not here
freedom run model.gguf -p "Why is the sky blue?"
freedom serve model.gguf --port 8137           chat page and API
freedom search qwen coder                      looks for models on Hugging Face
freedom pull unsloth/gemma-4-E2B-it-GGUF:Q4_K_M
freedom embed Qwen/Qwen3-Embedding-0.6B-GGUF -p "A text as a vector"
freedom list | rm | bench
freedom --help                                 all options
```

The options have the names they have in llama.cpp, so its command lines work here too: `freedom -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M -c 8192 --temp 0.7`. `-ngl` and `-dev` choose how many layers go to which [graphics processors](#graphics-processors).

The reply can be made to follow a form: `-j '{"type": "object", …}'` (a JSON schema) or `--grammar 'root ::= "yes" | "no"'` (GBNF, the grammars of llama.cpp).

## From other programs

`freedom serve` speaks the APIs of OpenAI and Anthropic and the one of llama-server, at `http://127.0.0.1:8137/v1`:

```
curl http://127.0.0.1:8137/v1/chat/completions -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}"
```

| Address | |
|---|---|
| `POST /v1/chat/completions` | a conversation, also as a stream |
| `POST /v1/responses` | the same in the newer form of OpenAI |
| `POST /v1/messages`, `/v1/messages/count_tokens` | the same in the form of Anthropic |
| `POST /v1/completions`, `/completion` | a text goes on |
| `POST /v1/embeddings`, `/embedding` | texts as vectors |
| `POST /v1/rerank` | how well documents fit a question |
| `GET /v1/models`, `POST /models`, `DELETE /models` | models here, download, delete |
| `POST /models/load`, `/models/unload` | change the model |
| `POST /tokenize`, `/detokenize`, `/apply-template` | tokens and chat templates |
| `POST /infill` | what stands between two texts, for models for code |
| `GET /v1/stream`, `POST /v1/streams/lookup` | a stream whose reader has lost it (requests with `X-Conversation-Id` go on without him) |
| `POST /v1/chat/completions/control` | ends the thoughts of a reply that is being written |
| `GET /models/sse` | news about models and downloads |
| `GET /props`, `/slots`, `/health` | settings and state |
| `POST /slots/0?action=save`, `restore`, `erase` | what the model remembers, in a file (with `--slot-save-path`) |
| `GET /metrics` | numbers for Prometheus, with the names of llama-server and vLLM |

Programs made for one of these services need only another address: `OPENAI_BASE_URL=http://127.0.0.1:8137/v1`, or `ANTHROPIC_BASE_URL=http://127.0.0.1:8137`.

A request can name another model that is on the computer; it is loaded for it. When a conversation goes on, only its new part is read; conversations that take turns are put aside in memory and taken up again (`--cache-ram`, an eighth of the memory). Several requests are answered at the same time (`--parallel`; without it 4, or up to 16 when the model is on a graphics processor, as many as the memory allows): the model calculates the tokens of all of them together, and a long prompt does not stop the others. With `--model-draft` a small model guesses the next tokens, or with `--spec-type ngram-simple` (and others) the text itself does; the model then checks several tokens in one calculation. The replies stay the same. LoRA adapters (`--lora`, `--lora-scaled`) are calculated beside the weights, which can be of any type; every request can say how much of each it wants (`"lora": [{"id": 0, "scale": 0.5}]`), also when several are answered at once. The server listens only to your own computer unless you say `--host 0.0.0.0`; then set `--api-key` too.

**Tools:** send `tools` as with OpenAI, and the calls of the model come back as `tool_calls`, in streams too. How a model writes its calls is learned from its chat template, so there is no list of models that work: if the template knows tools, they work. Names and arguments can only become what the tools allow, because a grammar is made from them; `tool_choice` (`required`, one tool, some tools) and `parallel_tool_calls` are obeyed in the same way.

**Replies in a given form:** `response_format` with `json_schema` or `json_object`, and `json_schema` and `grammar` as in llama-server.

**Several replies:** `n`, `best_of` and lists of prompts. The prompt is read only once for all of its replies.

**Probabilities:** `logprobs` with `top_logprobs`, or `n_probs` and `post_sampling_probs`; with `echo` in `/v1/completions` also those of the prompt.

**Embeddings:** with a model made for that, `/v1/embeddings` gives vectors as OpenAI does (`encoding_format`, texts or tokens, one or many), and `/v1/rerank` puts documents in the order in which they fit a question. How the vectors of the tokens become one is written in the model file; `--pooling` says it for models that are silent about it. Some of these models, like BERT, only make vectors: asked for a reply, the server says so.

The thoughts of models that think are in `reasoning_content`, apart from the answer. When the last message is one of the assistant, the reply goes on where it ends.

**The options of llama.cpp** work by the same names. Those that change something here do what they do there, among them `--logit-bias`, `--samplers` and `--sampling-seq`, `--api-key-file`, `--log-file` and `--log-disable`, `--override-kv`, `--rope-scaling`, `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale` and the `--yarn-*` options, `--cors-origins` and the other `--cors-*`, `--context-shift` with `--keep`, `--cache-reuse`, and `--main-gpu`. Those that have nothing to do here (`--mlock`, `--no-mmap`, `--flash-attn`, `--numa` and the like) are accepted; a few say in one line what does not exist (`--split-mode row`, `--grp-attn-n`, cache types other than BF16 and f32). An option that is not known gets the nearest one that is. Two differences: in `--samplers`, penalties, DRY and top-n-sigma always come first; and when none of the samplers sorts the candidates (top-k 0 and top-p 1), a seed picks other tokens than in llama.cpp, with the same probabilities. `--cache-reuse` moves what has moved down in the cache (text taken from the front or the middle of a prompt), on the processor and for models with rotary positions and no window; elsewhere a note says that it is read again.

## What it runs

**Models:** GGUF files of 174 architectures, among them Llama 2 to 4, Mistral, Qwen 2 to 4, Gemma 1 to 4 and 3n, Phi 2 to 4, DeepSeek V2 to V3.2, GLM 4 and 5, Granite 3 and 4, SmolLM, LFM 2 and 3, Kimi Linear, Raon 1, Ling 3, ZAYA1, Command R, OLMo, Falcon, Mamba, Jamba, RWKV 6 and 7, Nemotron, Hunyuan, MiniMax M2, Step 3.5, Grok, Inkling 2, NemoChonk, gpt-oss, Chameleon and the ternary Bonsai models. For embeddings and for judging documents: BERT and its relatives (BGE, E5, GTE, Nomic, Jina, ModernBERT, EuroBERT, NeoBERT), EmbeddingGemma, Qwen 3 Embedding and Reranker, LFM 2.5 Embedding. T5 and FLAN-T5 read a question with one half of the model and write the reply with the other; the reading half alone (`t5encoder`) makes vectors, and every token sees the whole text there, as T5 was trained (the embedding tool of llama.cpp lets it look backwards only: `--attention causal`). Dream, LLaDA and RND1 do not write from left to right, they fill in a whole text step by step: `freedom run MODEL -p TEXT -c 512`, with the `--diffusion-...` options of llama.cpp (not on the server yet). The [whole list](#architectures) is below. A model of another kind is refused with a message that says what is missing. Pictures are read by Gemma 3, Qwen2-VL, Qwen2.5-VL, Qwen3-VL (and Qwen3-VL-MoE) and Qwen3.5: `freedom run MODEL --mmproj PROJECTOR.gguf --image photo.jpg -p TEXT` (PNG, JPEG and BMP; the encoder runs on the processor, the text layers on graphics processors too), and in the chat window `/image photo.jpg` sends one with the next message. `freedom serve MODEL --mmproj PROJECTOR.gguf` takes pictures as `data:` URLs in chat requests (OpenAI, Responses and Anthropic forms), and from http(s) addresses only with `--image-urls`; it then answers one request at a time. No other picture models yet, no sound.

**Weights:** all types that llama.cpp has: Q2_K to Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ1_S to IQ4_XS, MXFP4 (gpt-oss), NVFP4, TQ1_0, TQ2_0, Q1_0, Q2_0, PTQ1_0, F8_E4M3, F16, BF16, F32, and PQ2_0, which only its makers have. Large models in several files (`...-00001-of-00003.gguf`) are read as they are.

**Computers:** 64-bit Windows 10 or newer (tested on Windows 11), Linux, and macOS 10.15 or newer (tested on macOS 15), on Intel and AMD processors; Linux also on 64-bit ARM processors; macOS also on Apple processors, with Rosetta 2. The program for Linux needs nothing but the kernel, so it runs on every distribution; only graphics processors need more. On Linux and macOS downloads need the program `curl`; macOS has it. It chooses between two versions of its inner loops: AVX2 (since about 2013), and SSSE3 for older processors. On ARM it has the second one, translated ([how](docs/arm64.md)). The model has to fit into memory: a model of 4 billion weights needs about 3 GB, one of 8 billion about 5 GB.

## Graphics processors

On Windows and Linux the layers of many models can be calculated by graphics processors, through Vulkan 1.2. The program looks for one with memory of its own by itself and gives it as many layers as fit. `freedom devices` shows which ones there are, `-dev 0,1` chooses, `-ngl 20` says how many layers, `-dev none` uses the processor only, and `--gpu-memory 6000` takes at most so many MiB of each one. Several of them share the layers of a model.

They calculate weights of these types: F32, F16, BF16, Q2_K to Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ1_S to IQ4_XS and MXFP4, packed as in the file. A layer with TQ1_0, TQ2_0, NVFP4, Q1_0, Q2_0, PTQ1_0 or F8_E4M3 weights stays on the processor.

Where the driver offers them (`VK_KHR_cooperative_matrix`; `freedom devices` then says "matrix units"), long prompts are read with the matrix units of the device. These calculate with floats of 16 bits, so scores differ from those of the processor by about a thousandth; `--no-coopmat` does without them.

What has been tested: a graphics processor of Intel, and a driver that plays one on the processor (lavapipe), also for the matrix units. Results from cards of NVIDIA and AMD are welcome as an issue.

On Linux this needs the library `libvulkan.so.1` and a driver:

| | |
|---|---|
| Debian, Ubuntu | `apt install libvulkan1 mesa-vulkan-drivers` |
| Fedora, RHEL | `dnf install vulkan-loader mesa-vulkan-drivers` |
| Arch | `pacman -S vulkan-icd-loader`, and `vulkan-radeon` or `vulkan-intel` |
| Alpine | `apk add vulkan-loader`, and `mesa-vulkan-ati` or `mesa-vulkan-intel` |
| NVIDIA | the driver of NVIDIA has its part of Vulkan, only the library is needed besides: `libvulkan1`, `vulkan-loader` |

The program itself stays one file without libraries. When there could be a graphics processor, it starts itself once more through the loader of the system (`ld-linux-x86-64.so.2` and the like, so `ps` shows that as its program); this takes about a millisecond. Without the library nothing of this happens. If the library is at an unusual place, `LD_LIBRARY_PATH` says where.

## Several computers

The layers of one model can be spread over computers in a network, so that a model runs that none of them has room for. Every computer gets the same program. All but one wait as workers; the one that you talk to names them:

```
# on 192.168.1.11, .12 and .13 (--host 0.0.0.0 lets the network in; without it only the same computer can)
freedom worker --host 0.0.0.0 --key "some long words"

# on the fourth: chat, or "freedom serve" for the web page and the API
freedom serve MODEL --workers 192.168.1.11:50052,192.168.1.12:50052,192.168.1.13:50052 --key "some long words"
```

The workers calculate the first layers, in the order in which they are named, and the computer that you talk to the last ones. Both say what they do (`layers 12-23 on 192.168.1.12:50052, ...`). Layers are given by the free memory of the graphics processors that each computer uses; what does not fit on those, and everything when there are none, goes by the free memory of the computers. A computer without a graphics processor gets no layers as long as the others have room on theirs. `-ts 3,3,3,1` says the parts instead, one for each worker and then the one for this computer. A worker with a copy of the same file (`-m FILE` or `-m FOLDER`) reads its layers from its own disk, otherwise the main program sends it their weights when a model is opened. `--rpc` is another name for `--workers`.

The network carries no single calculations, only what goes from one range of layers to the next: one round trip to every worker for each batch of tokens. For a model with vectors of 4096 numbers that is 16 KB for a token and a way; with three workers about 80 KB for a token in all, since what one worker gives to the next goes through the main program. Between programs on one computer a worker added about 0.3 ms to every written token (a model so small that nearly all of the time is the round trip). In a network of 1 Gbit/s the 80 KB of the example take another 0.6 ms, besides the delay of the network itself, and limit the reading of a prompt to some 1500 tokens a second; 10 Gbit/s has ten times that room. What is said about real networks is calculated: **this was only tested with all programs on one computer**, not with DGX Sparks and not over a real network.

Nothing is encrypted, and `--key` only keeps others from using a worker: use this in a network that you trust. Not yet possible with workers: encoders, embedding and diffusion models, adapters (`--lora`), `--override-kv`, putting conversations aside for later, and moving text in the cache (`--cache-reuse`: it is read again). When a worker goes away the reply ends with an error; the next request connects again. A worker serves one main program at a time. On a worker's graphics processor, `-ngl` counts from the end of the whole model, so leave it out.

## Does it calculate the same as llama.cpp?

Yes, as far as that can be said. Compared on a text of 400 tokens (English, Arabic, code and others), token by token, against all scores of the vocabulary. llama.cpp has two ways to multiply these weights, which round in a different order, so the last column shows how much it differs from itself:

| | this program and llama.cpp | llama.cpp and itself |
|---|---|---|
| Gemma 3 1B, Q4_K_M: same best token | 378 and 377 of 400 | 376 of 400 |
| Qwen 3.5 0.8B, Q4_K_M | 390 and 386 | 388 |
| SmolLM2 135M, Q4_K_M | 390 and 388 | 385 |
| Gemma 3 1B: mean KL divergence | 0.018 and 0.014 | 0.014 |
| Qwen 3.5 0.8B | 0.003 and 0.003 | 0.003 |
| SmolLM2 135M | 0.004 and 0.004 | 0.004 |

The larger part of the 174 architectures belongs to models that are too big or too many to try. Each of them is tested with small models with random weights: with weights that are not rounded, the scores agree with those of llama.cpp to about 1 part in 100,000. Tried with real files: Gemma 3 1B and 4B, Gemma 3n E2B, Gemma 4 12B, Qwen 3.5 0.8B and 4B, SmolLM2 135M, LFM3 1.7B, Nanbeige 4.3 3B, Ling 3.0 tiny, ZAYA1 8B, HRM-Text 1B, PLaMo 2 1B, RWKV 7 G1d 0.4B, Ternary Bonsai 2 2B; and for vectors and scores BGE small, BGE reranker v2 M3, Nomic Embed 1.5, EmbeddingGemma 300M, Qwen 3 Embedding and Reranker 0.6B, LFM 2.5 Embedding 350M, Jina reranker 1 tiny.

## Speed

Tokens per second on an Intel i7-8665U (a laptop with 4 cores) with 4 threads, both programs in turns, best of 3:

| | reading: this program | llama.cpp | writing: this program | llama.cpp |
|---|---|---|---|---|
| Gemma 3 1B, Q4_K_M | 213 | 56 | 23 | 20 |
| Qwen 3.5 0.8B, Q4_K_M | 370 | 161 | 32 | 24 |
| SmolLM2 135M, Q4_K_M | 1250 | 323 | 143 | 104 |

llama.cpp was built with MSVC, for the processor only. Writing is limited by the speed of the memory, because every token needs all weights of the model once, so no program can be much faster there.

**Measuring:** `freedom bench MODEL` shows how fast the model reads a prompt (pp) and writes (tg), with the tests and the table of `llama-bench`: `-p`, `-n`, `-ngl`, `-t` and `-b` take several values with commas between them, `-r` says how often each test runs (5), and `-o` gives `csv`, `json` or `jsonl` in place of markdown.

```
freedom bench MODEL -p 128,512 -n 64 -ngl 0,99 -r 3
```

`freedom bench MODEL --serve own --clients 1,4,16,64` measures the server under load: that many clients send requests with prompts of `-p` tokens and ask for replies of `-n` tokens (to `/v1/completions`, streamed). It reports requests and tokens a second, the time to the first piece of a reply and the time between pieces (mean, median, 99th of 100). With `--serve http://ADDRESS:PORT` it asks a server that runs already, ours or another one with that API, so both can be measured in the same way (`--api-key`, `--requests` for how many).

## Build

Install NASM (`winget install NASM.NASM`, `apt install nasm`, `brew install nasm`), then run `build.bat` on Windows or `./build.sh` on Linux and macOS. The result is in the folder `bin`.

The program for ARM64 is made from the same source: a tool translates it, instruction by instruction, when the program is built. It needs Python too: [docs/arm64.md](docs/arm64.md).

## How it is made

| File in `src/` | |
|---|---|
| `pe64.inc`, `win64.asm` | the headers of the `.exe`, and everything the program asks from Windows |
| `elf64.inc`, `linux.asm` | the same for Linux; it calls the kernel directly |
| `macho64.inc`, `macos.asm` | the same for macOS, which wants to be asked through its system library |
| `unix.asm` | what these two have in common |
| `../tools/arm64.py`, `../tools/arm64_enc.py` | makes the program for ARM64 out of the one for x86-64 |
| `parts.inc` | gives the code of each file a section of its own, so that NASM needs seconds and not minutes |
| `gguf.asm`, `load.asm` | opens a model file and checks it |
| `vocab.asm`, `split.asm`, `pieces.asm` | text to tokens and back; the rules for where words begin; WordPiece, Unigram, RWKV and PLaMo |
| `jinja.asm`, `jfuncs.asm` | an interpreter for chat templates |
| `arch.asm` | what makes each architecture different: a table and small functions |
| `build.asm`, `plan.asm` | the calculation as a list of operations, made when a model is loaded, and its execution |
| `mul.asm`, `kernels.inc`, `formats.inc`, `panels.inc`, `rows.inc`, `gridrows.inc` | matrices of weights; the inner loops are assembled twice, for AVX2 and for SSSE3 |
| `grids.asm` | the tables of the weight types IQ1, IQ2 and IQ3 |
| `attn.asm`, `mla.asm`, `moe.asm`, `recur.asm`, `mamba.asm`, `rwkv.asm` | attention, experts, short convolutions, state space layers, RWKV |
| `gemma.asm`, `gemma3n.asm`, `qwen4.asm`, `deepseek.asm`, `large4.asm`, `hunyuan4.asm`, `kimi.asm`, `kimi3.asm`, `minimax.asm`, `inkling.asm`, `nemochonk.asm`, `hyper.asm`, `deepseek4.asm`, `deepseek41.asm`, `engram.asm`, `steer.asm`, `plamo2.asm`, `hrm.asm`, `chameleon.asm`, `graniteswitch.asm`, `metis.asm`, `zaya1.asm`, `variants.asm` | what only some families have |
| `sparse.asm`, `turn.asm` | attention that chooses what it looks at; matrices that were turned before they were rounded |
| `vulkan.asm`, `spirv.asm`, `shaders.asm`, `gpu.inc`, `offload.asm`, `devices.asm` | graphics processors: Vulkan, the programs for them and how they are made, which layers go there |
| `net.asm`, `worker.asm` | several computers sharing the layers of one model |
| `image.asm`, `jpeg.inc`, `bmp.inc`, `resize.inc`, `vision.asm`, `qwenvl.asm` | pictures: reading files, resizing, encoders and projectors (Gemma 3, Qwen-VL) |
| `bench.asm`, `loadgen.asm` | measuring speed, alone and on the server under load |
| `threads.asm`, `engine.asm` | the processor cores, the memory |
| `sample.asm`, `probs.asm` | the choice of the next token, and how likely it was |
| `chat.asm`, `request.asm` | conversations and requests |
| `prefill.asm` | replies that go on with a message of the assistant |
| `calls.asm`, `shapes.asm` | tool calls: how a model writes them, finding them in replies, the grammar for them |
| `grammar.asm`, `schema.asm`, `forms.asm` | grammars, JSON schemas, replies in a given form |
| `http.asm`, `server.asm`, `json.asm` | the server |
| `seats.asm`, `batch.asm` | several replies at the same time: who waits for whom; tokens of several texts in one calculation |
| `draft.asm` | tokens that a small model or the text itself guesses, checked together |
| `lora.asm` | LoRA adapters: small matrices beside the large ones |
| `many.asm` | requests for several replies (`n`, `best_of`, lists of prompts), `echo` |
| `tape.asm` | streams that outlive their connection, orders for replies, news about models |
| `apis.asm` | the forms of Anthropic (Messages) and OpenAI (Responses) |
| `keep.asm` | conversations that are put aside and taken up again |
| `infill.asm`, `meters.asm` | text between two others; numbers for Prometheus |
| `embed.asm`, `encoder.asm` | texts as vectors, documents in order; models whose tokens see the whole text (BERT and its relatives) |
| `diffuse.asm` | models that fill in a whole text at once |
| `t5.asm` | T5: one half reads, the other one writes |
| `float.asm` | decimal numbers, exactly |
| `hub.asm`, `sha256.asm` | models on this computer and on Hugging Face, downloads and their checksums |
| `command.asm`, `options.asm`, `main.asm` | the command line |
| `chat.html` | the chat page |

The program is assembly without exception. The page it shows is HTML, CSS and JavaScript, because that is what a browser understands. The tests are written in Python and C; they are not needed to build or to use the program.

## Tests

```
python tests/server.py      downloads, the terminal, the server       (no internet needed: it plays Hugging Face itself)
python tests/program.py     options, Ctrl+C, damaged model files
python tests/decimals.py    decimal numbers, compared with Python
python tests/gpu.py         layers on graphics processors, compared with the processor
python tests/workers.py     one model on several computers
python tests/lint.py        a mistake that NASM does not find
```

They need Python with numpy, and make their own small models. The others compare with llama.cpp and need its libraries; how to use them is written at their beginning: `archs.py` (all architectures), `weights.py` (all types of weights), `vision.py` (pictures), `ref_embed.c` (vectors), `tokens.py`, `templates.py`, `replies.py` (thoughts and tool calls, with the chat templates of real models), `grammars.py`, `sampling.py`, `diffuse.py` (models that fill in blanks), `accuracy.py` and `speed.py` (real models), `kernel_check.c` (every inner loop against plain C). `trace.py` shows the first step that differs, for whoever adds an architecture.

## What is missing

- Inner loops made for ARM processors. The program for them works, but it could be faster.
- Graphics processors on macOS; other picture models besides Gemma 3 and Qwen-VL; sound.

## Architectures

`afmoe` `aion` `apertus` `arcee` `arctic` `arwkv7` `baichuan` `bailingmoe` `bailingmoe2` `bailingmoe3` `beam` `bert` `bienenelfe1` `bitnet` `bloom` `chameleon` `chatglm` `clover_moe` `codeshell` `cogvlm` `cohere2` `cohere2moe` `command-r` `dbrx` `deci` `deepseek` `deepseek2` `deepseek2-ocr` `deepseek32` `deepseek4` `deepseek41` `domynedge` `dots1` `dots3note` `dream` `ergo` `ernie4_5` `ernie4_5-moe` `eurobert` `exaone` `exaone-moe` `exaone4` `falcon` `falcon-h1` `flint` `gemma` `gemma-embedding` `gemma-embedding2` `gemma2` `gemma3` `gemma3n` `gemma4` `glm-dsa` `glm4` `glm4moe` `glm5-next` `gpt-oss` `gpt2` `gptneox` `granite` `granite_swa` `granitehybrid` `granitemoe` `graniteswitch` `grok` `grovemoe` `hrm_text` `hunyuan-dense` `hunyuan-moe` `hunyuan_vl` `hy_v3` `hy_v4` `hy_v4_flash` `inkling2` `inkling2_loop` `internlm2` `jais` `jais2` `jamba` `jina-bert-v2` `jina-bert-v3` `k2-horizon` `kimi-k3` `kimi-k31` `kimi-linear` `kolibri1` `laguna` `lfm2` `lfm2moe` `lfm3` `limite` `llada` `llada-moe` `llama` `llama-embed` `llama4` `maincoder` `maion-coder` `mamba` `mamba2` `maple` `mellum` `metis16` `mimo2` `minicpm` `minicpm3` `minicpm5_moe` `minimax-01` `minimax-m2` `minimax-m3` `mistral-large4` `mistral3` `mistral4` `modern-bert` `mpt` `muse-glimmer` `muse-spark` `nanbeige` `nemochonk` `nemotron` `nemotron_h` `nemotron_h_moe` `neo-bert` `nomic-bert` `nomic-bert-moe` `olmo` `olmo2` `olmoe` `openelm` `orion` `paddleocr` `pangu-embedded` `phi2` `phi3` `phimoe` `plamo` `plamo2` `plamo3` `plm` `quark` `qwen` `qwen2` `qwen2moe` `qwen2vl` `qwen3` `qwen35` `qwen35moe` `qwen3moe` `qwen3next` `qwen3vl` `qwen3vlmoe` `qwen4exp` `raon1` `refact` `ricursive` `rnd1` `rwkv6` `rwkv6qwen2` `rwkv7` `seed_oss` `sensenova_u1` `smallthinker` `smollm3` `spark2_5` `stablelm` `starcoder` `starcoder2` `step35` `t5` `t5encoder` `talkie` `xing4_0` `xverse` `zaya1`

## Thanks

To the authors of [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp). They made the GGUF format and the quantized weights, and their program is what all tests here compare with. The formats and the behaviour are theirs; the code here was written anew, except for the tables in `src/grids.asm`, which belong to the format of the IQ weights: they are ggml's, under the MIT License too.

## License

[MIT](LICENSE)
