# papers-from-scratch

Hard research papers, implemented from scratch. No framework shortcuts — build the actual mechanism (autograd, attention, tokenizer, optimizer, etc.), not a wrapper around an existing library. This list is not capped; more papers get added over time.

**Browse: [papers-from-scratch.vercel.app](https://papers-from-scratch.vercel.app)** (also mirrored at [codersacademy006.github.io/papers-from-scratch](https://codersacademy006.github.io/papers-from-scratch/)) — clickable index into every journal, one paper at a time.

To redeploy after editing `docs/index.html`: `cd docs && vercel deploy --prod --yes`. Project is already linked (`codersacademy006s-projects/papers-from-scratch`), so this is the only command needed — no new setup.

Implemented so far: 11

## A. Core autodiff & training infra
- [x] 01 [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) (Rumelhart, Hinton, Williams 1986) — `01_backprop_autograd/` ([journal](01_backprop_autograd/JOURNAL.md))
- [x] 02 [Dropout](https://arxiv.org/abs/1207.0580) (Hinton et al 2012) — `02_dropout/` ([journal](02_dropout/JOURNAL.md))
- [x] 03 [Batch Normalization](https://arxiv.org/abs/1502.03167) (2015) — `03_batchnorm/` ([journal](03_batchnorm/JOURNAL.md))
- [x] 04 [Adam](https://arxiv.org/abs/1412.6980) (2014) — `04_adam/` ([journal](04_adam/JOURNAL.md))
- [x] 05 [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016) — `05_layernorm/` ([journal](05_layernorm/JOURNAL.md))

## B. CNN / vision classics
- [x] 06 [LeNet-5](https://ieeexplore.ieee.org/document/726791) (LeCun et al 1998) — `06_lenet5/` ([journal](06_lenet5/JOURNAL.md))
- [x] 07 [AlexNet](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks) (2012) — `07_alexnet/`
- [x] 08 [VGGNet](https://arxiv.org/abs/1409.1556) (2014) — `08_vggnet/`
- [x] 09 [ResNet](https://arxiv.org/abs/1512.03385) (2015) — `09_resnet/`
- [x] 10 [U-Net](https://arxiv.org/abs/1505.04597) (2015) — `10_unet/`
- [x] 11 [Vision Transformer (ViT)](https://arxiv.org/abs/2010.11929) (2020) — `11_vit/`

## C. Detection
- [ ] 12 [YOLO](https://arxiv.org/abs/1506.02640) (2015) — `12_yolo/` ([journal](12_yolo/JOURNAL.md)); ran, detects poorly: val mAP@0.5 about 2% (0.0212 after a longer run, 0.0098 before), not a reproduction
- [x] 13 [Faster R-CNN](https://arxiv.org/abs/1506.01497) (2015) — `13_faster_rcnn/` ([journal](13_faster_rcnn/JOURNAL.md)) *(ran, detects poorly: mAP 0.5 percent alternating, 2.9 percent joint; not a reproduction, see journal)*

## D. RNN / sequence models
- [ ] 14 [LSTM](https://www.bioinf.jku.at/publications/older/2604.pdf) (Hochreiter & Schmidhuber 1997) — `14_lstm/` (ran on Kaggle, solved in 1 of 16 finished Reber trials (paper 97 to 100%), not a reproduction, [journal](14_lstm/JOURNAL.md))
- [x] 15 [GRU (RNN Encoder-Decoder)](https://arxiv.org/abs/1406.1078) (Cho et al 2014) — `15_gru/` ([journal](15_gru/JOURNAL.md))
- [x] 16 [Sequence to Sequence Learning](https://arxiv.org/abs/1409.3215) (2014) — `16_seq2seq/`
- [x] 17 [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (Bahdanau attention, 2014) — `17_bahdanau_attention/`

## E. Transformer / LLM core
- [x] 18 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) — `18_transformer/` ([journal](18_transformer/JOURNAL.md))
- [x] 19 [BERT](https://arxiv.org/abs/1810.04805) (2018) — `19_bert/`
- [x] 20 [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019) — `20_gpt2/` ([journal](20_gpt2/JOURNAL.md)) *(long rerun 12-25: full 5000 steps; final context-sweep stage timed out, see journal)*
- [x] 21 [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3, 2020) — `21_gpt3/`
- [x] 22 [LoRA](https://arxiv.org/abs/2106.09685) (2021) — `22_lora/`
- [x] 23 [Outrageously Large Neural Networks (Sparsely-Gated MoE)](https://arxiv.org/abs/1701.06538) (2017) — `23_moe_sparse/` ([journal](23_moe_sparse/JOURNAL.md))

## F. Tokenization / embeddings
- [x] 24 [Word2Vec](https://arxiv.org/abs/1301.3781) (2013) — `24_word2vec/` ([journal](24_word2vec/JOURNAL.md))
- [x] 25 [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://arxiv.org/abs/1508.07909) (2015) — `25_bpe_tokenizer/`

## G. Generative models
- [x] 26 [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) (2014) — `26_gan/`
- [x] 27 [DCGAN](https://arxiv.org/abs/1511.06434) (2015) — `27_dcgan/` ([journal](27_dcgan/JOURNAL.md))
- [x] 28 [Auto-Encoding Variational Bayes (VAE)](https://arxiv.org/abs/1312.6114) (2013) — `28_vae/`
- [x] 29 [StyleGAN](https://arxiv.org/abs/1812.04948) (2018) — `29_stylegan/` ([journal](29_stylegan/JOURNAL.md))
- [x] 30 [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (2020) — `30_ddpm/`
- [x] 31 [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (2020) — `31_ddim/` ([journal](31_ddim/JOURNAL.md))
- [x] 32 [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) (Stable Diffusion, 2021) — `32_latent_diffusion/`
- [x] 33 [A Neural Algorithm of Artistic Style](https://arxiv.org/abs/1508.06576) (2015) — `33_neural_style_transfer/` ([journal](33_neural_style_transfer/JOURNAL.md))

## H. Reinforcement learning
- [x] 34 [Playing Atari with Deep Reinforcement Learning (DQN)](https://arxiv.org/abs/1312.5602) (2013) — `34_dqn/` ([journal](34_dqn/JOURNAL.md))
- [x] 35 [Asynchronous Methods for Deep RL (A3C)](https://arxiv.org/abs/1602.01783) (2016) — `35_a3c/`
- [x] 36 [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) (2017) — `36_ppo/` ([journal](36_ppo/JOURNAL.md)) *(Pendulum: 3 seeds, not 5, for clip0.1, clip0.3 and fixed-beta KL by grid design; see journal)*
- [x] 37 [Mastering Chess and Shogi by Self-Play (AlphaZero)](https://arxiv.org/abs/1712.01815) (2017) — `37_alphazero/` *(toy scale: 20 iterations, see journal)*
- [x] 38 [Deep RL with Double Q-learning](https://arxiv.org/abs/1509.06461) (2015) — `38_double_dqn/` ([journal](38_double_dqn/JOURNAL.md))
- [x] 39 [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (2015) — `39_gae/`

## I. Memory / graph / structured
- [x] 40 [Neural Turing Machines](https://arxiv.org/abs/1410.5401) (2014) — `40_neural_turing_machine/` ([journal](40_neural_turing_machine/JOURNAL.md)) *(Kaggle results in, seed 0 only; repeat copy not solved, see journal entry 5)*
- [x] 41 [Pointer Networks](https://arxiv.org/abs/1506.03134) (2015) — `41_pointer_networks/`
- [x] 42 [Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) (2016) — `42_gcn/` ([journal](42_gcn/JOURNAL.md))
- [x] 43 [Graph Attention Networks](https://arxiv.org/abs/1710.10903) (2017) — `43_gat/` ([journal](43_gat/JOURNAL.md)) *(Kaggle, 10 seeds: Cora 82.66, Citeseer 71.65; see journal entry 7)*
- [x] 44 [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366) (2018) — `44_neural_ode/`

## J. Multimodal / speech / representation learning
- [x] 45 [CLIP](https://arxiv.org/abs/2103.00020) (2021) — `45_clip/` ([journal](45_clip/JOURNAL.md)) *(1 seed, 700 steps; zero-shot 55 percent vs 10 percent chance, see journal)*
- [x] 46 [WaveNet](https://arxiv.org/abs/1609.03499) (2016) — `46_wavenet/`
- [x] 47 [Tacotron 2](https://arxiv.org/abs/1712.05884) (2017) — `47_tacotron2/` ([journal](47_tacotron2/JOURNAL.md)) *(attention alignment did NOT form: align_corr -0.13, val loss overfits; not a reproduction, see journal)*
- [x] 48 [wav2vec 2.0](https://arxiv.org/abs/2006.11477) (2020) — `48_wav2vec2/`
- [x] 49 [SimCLR](https://arxiv.org/abs/2002.05709) (2020) — `49_simclr/` ([journal](49_simclr/JOURNAL.md)) *(long rerun 12-25: full 1200 steps, 2 seeds, see journal)*
- [x] 50 [Masked Autoencoders (MAE)](https://arxiv.org/abs/2111.06377) (2021) — `50_mae/` ([journal](50_mae/JOURNAL.md)) *(long rerun 12-25: all 5 configs, 6 epochs each, see journal)*

## Rules
- Each folder holds one paper's from-scratch implementation + a short note on what broke/what the paper glossed over.
- No pulling in a library that already implements the thing you're building (e.g. no `torch.nn.MultiheadAttention` inside `18_transformer/`). Framework for tensors/autograd is fine; the mechanism itself is not.
- Check a box in this README when a folder's implementation runs and the note is written.

## Hardware

Every script in this repo runs on CPU only, pure numpy, no GPU/MPS
acceleration — there's no `.cuda()`/`.to(device)` anywhere to even flip.
Dev machine: MacBook Air, Apple M5, 16GB RAM, macOS 26.4, numpy 2.1.0.
Every wall-clock timing quoted in any `JOURNAL.md` (epoch durations,
smoke-test timings, "X minutes for the full run") is specific to this
machine, not a performance claim about the algorithm — different
hardware will give different numbers for the same code.
