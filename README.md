# papers-from-scratch

Hard research papers, implemented from scratch. No framework shortcuts — build the actual mechanism (autograd, attention, tokenizer, optimizer, etc.), not a wrapper around an existing library. This list is not capped; more papers get added over time.

**Browse: [papers-from-scratch.vercel.app](https://papers-from-scratch.vercel.app)** (also mirrored at [codersacademy006.github.io/papers-from-scratch](https://codersacademy006.github.io/papers-from-scratch/)) — clickable index into every journal, one paper at a time.

To redeploy after editing `docs/index.html`: `cd docs && vercel deploy --prod --yes`. Project is already linked (`codersacademy006s-projects/papers-from-scratch`), so this is the only command needed — no new setup.

Reproduced: 12 of 50. Reports: 50 of 50.

Every paper folder has the code and a written report (`report.pdf`), most also a journal. A ticked box means reproduced: the paper's central claim is shown with evidence, usually at a much smaller scale that the report states. An unticked box means partial or failed, even where the code runs and is written up. An [audit of all 50](docs/audit/README.md) grades which ones reproduce the paper.

## Selected results

| Paper | Measured | Reference | Scale of the run |
|---|---|---|---|
| [Batch Normalization](03_batchnorm/report.pdf) | 97.57% test, 96.62% without | paper's MNIST setup | 50,000 steps |
| [LeNet-5](06_lenet5/report.pdf) | 1.17% test error | paper 0.95% | one run, Adam |
| [GCN](42_gcn/report.pdf) | 81.67 +/- 0.62% (Cora) | paper 81.5% | 10 seeds |
| [GAT](43_gat/report.pdf) | 82.66% Cora, 71.65% Citeseer | paper 83.0%, 72.5% | 10 seeds, Citeseer falls short |

Negative results are kept: [YOLO](12_yolo/report.pdf), [Faster R-CNN](13_faster_rcnn/report.pdf), [LSTM](14_lstm/report.pdf), [VGG](08_vggnet/report.pdf), [Tacotron 2](47_tacotron2/report.pdf) and [DQN on Atari](34_dqn/report.pdf) did not reach the paper's behaviour at this scale.


## A. Core autodiff & training infra
- [ ] 01 [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) (Rumelhart, Hinton, Williams 1986) — `01_backprop_autograd/` ([report](01_backprop_autograd/report.pdf)) ([journal](01_backprop_autograd/JOURNAL.md))
- [ ] 02 [Dropout](https://arxiv.org/abs/1207.0580) (Hinton et al 2012) — `02_dropout/` ([report](02_dropout/report.pdf)) ([journal](02_dropout/JOURNAL.md))
- [x] 03 [Batch Normalization](https://arxiv.org/abs/1502.03167) (2015) — `03_batchnorm/` ([report](03_batchnorm/report.pdf)) ([journal](03_batchnorm/JOURNAL.md))
- [ ] 04 [Adam](https://arxiv.org/abs/1412.6980) (2014) — `04_adam/` ([report](04_adam/report.pdf)) ([journal](04_adam/JOURNAL.md))
- [ ] 05 [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016) — `05_layernorm/` ([report](05_layernorm/report.pdf)) ([journal](05_layernorm/JOURNAL.md))

## B. CNN / vision classics
- [ ] 06 [LeNet-5](https://ieeexplore.ieee.org/document/726791) (LeCun et al 1998) — `06_lenet5/` ([report](06_lenet5/report.pdf)) ([journal](06_lenet5/JOURNAL.md))
- [ ] 07 [AlexNet](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks) (2012) — `07_alexnet/` ([report](07_alexnet/report.pdf))
- [ ] 08 [VGGNet](https://arxiv.org/abs/1409.1556) (2014) — `08_vggnet/` ([report](08_vggnet/report.pdf))
- [ ] 09 [ResNet](https://arxiv.org/abs/1512.03385) (2015) — `09_resnet/` ([report](09_resnet/report.pdf))
- [ ] 10 [U-Net](https://arxiv.org/abs/1505.04597) (2015) — `10_unet/` ([report](10_unet/report.pdf))
- [ ] 11 [Vision Transformer (ViT)](https://arxiv.org/abs/2010.11929) (2020) — `11_vit/` ([report](11_vit/report.pdf))

## C. Detection
- [ ] 12 [YOLO](https://arxiv.org/abs/1506.02640) (2015) — `12_yolo/` ([report](12_yolo/report.pdf)) ([journal](12_yolo/JOURNAL.md)); ran, detects poorly: val mAP@0.5 about 2% (0.0212 after a longer run, 0.0098 before), not a reproduction
- [ ] 13 [Faster R-CNN](https://arxiv.org/abs/1506.01497) (2015) — `13_faster_rcnn/` ([report](13_faster_rcnn/report.pdf)) ([journal](13_faster_rcnn/JOURNAL.md)) *(ran, detects poorly: mAP 0.5 percent alternating, 2.9 percent joint; not a reproduction, see journal)*

## D. RNN / sequence models
- [ ] 14 [LSTM](https://www.bioinf.jku.at/publications/older/2604.pdf) (Hochreiter & Schmidhuber 1997) — `14_lstm/` ([report](14_lstm/report.pdf)) (best setting solves embedded Reber in 18 of 30 trials, paper 97 to 100%; partial, [journal](14_lstm/JOURNAL.md))
- [ ] 15 [GRU (RNN Encoder-Decoder)](https://arxiv.org/abs/1406.1078) (Cho et al 2014) — `15_gru/` ([report](15_gru/report.pdf)) ([journal](15_gru/JOURNAL.md))
- [ ] 16 [Sequence to Sequence Learning](https://arxiv.org/abs/1409.3215) (2014) — `16_seq2seq/` ([report](16_seq2seq/report.pdf))
- [ ] 17 [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (Bahdanau attention, 2014) — `17_bahdanau_attention/` ([report](17_bahdanau_attention/report.pdf))

## E. Transformer / LLM core
- [ ] 18 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) — `18_transformer/` ([report](18_transformer/report.pdf)) ([journal](18_transformer/JOURNAL.md))
- [ ] 19 [BERT](https://arxiv.org/abs/1810.04805) (2018) — `19_bert/` ([report](19_bert/report.pdf))
- [ ] 20 [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019) — `20_gpt2/` ([report](20_gpt2/report.pdf)) ([journal](20_gpt2/JOURNAL.md)) *(long rerun 12-25: full 5000 steps; final context-sweep stage timed out, see journal)*
- [ ] 21 [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3, 2020) — `21_gpt3/` ([report](21_gpt3/report.pdf))
- [ ] 22 [LoRA](https://arxiv.org/abs/2106.09685) (2021) — `22_lora/` ([report](22_lora/report.pdf))
- [x] 23 [Outrageously Large Neural Networks (Sparsely-Gated MoE)](https://arxiv.org/abs/1701.06538) (2017) — `23_moe_sparse/` ([report](23_moe_sparse/report.pdf)) ([journal](23_moe_sparse/JOURNAL.md))

## F. Tokenization / embeddings
- [x] 24 [Word2Vec](https://arxiv.org/abs/1301.3781) (2013) — `24_word2vec/` ([report](24_word2vec/report.pdf)) ([journal](24_word2vec/JOURNAL.md))
- [ ] 25 [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://arxiv.org/abs/1508.07909) (2015) — `25_bpe_tokenizer/` ([report](25_bpe_tokenizer/report.pdf))

## G. Generative models
- [ ] 26 [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) (2014) — `26_gan/` ([report](26_gan/report.pdf))
- [ ] 27 [DCGAN](https://arxiv.org/abs/1511.06434) (2015) — `27_dcgan/` ([report](27_dcgan/report.pdf)) ([journal](27_dcgan/JOURNAL.md))
- [x] 28 [Auto-Encoding Variational Bayes (VAE)](https://arxiv.org/abs/1312.6114) (2013) — `28_vae/` ([report](28_vae/report.pdf))
- [ ] 29 [StyleGAN](https://arxiv.org/abs/1812.04948) (2018) — `29_stylegan/` ([report](29_stylegan/report.pdf)) ([journal](29_stylegan/JOURNAL.md))
- [ ] 30 [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (2020) — `30_ddpm/` ([report](30_ddpm/report.pdf))
- [ ] 31 [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (2020) — `31_ddim/` ([report](31_ddim/report.pdf)) ([journal](31_ddim/JOURNAL.md))
- [ ] 32 [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) (Stable Diffusion, 2021) — `32_latent_diffusion/` ([report](32_latent_diffusion/report.pdf))
- [x] 33 [A Neural Algorithm of Artistic Style](https://arxiv.org/abs/1508.06576) (2015) — `33_neural_style_transfer/` ([report](33_neural_style_transfer/report.pdf)) ([journal](33_neural_style_transfer/JOURNAL.md))

## H. Reinforcement learning
- [ ] 34 [Playing Atari with Deep Reinforcement Learning (DQN)](https://arxiv.org/abs/1312.5602) (2013) — `34_dqn/` ([report](34_dqn/report.pdf)) ([journal](34_dqn/JOURNAL.md))
- [ ] 35 [Asynchronous Methods for Deep RL (A3C)](https://arxiv.org/abs/1602.01783) (2016) — `35_a3c/` ([report](35_a3c/report.pdf))
- [ ] 36 [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) (2017) — `36_ppo/` ([report](36_ppo/report.pdf)) ([journal](36_ppo/JOURNAL.md)) *(Pendulum: 3 seeds, not 5, for clip0.1, clip0.3 and fixed-beta KL by grid design; see journal)*
- [ ] 37 [Mastering Chess and Shogi by Self-Play (AlphaZero)](https://arxiv.org/abs/1712.01815) (2017) — `37_alphazero/` ([report](37_alphazero/report.pdf)) *(toy scale: 20 iterations, see journal)*
- [x] 38 [Deep RL with Double Q-learning](https://arxiv.org/abs/1509.06461) (2015) — `38_double_dqn/` ([report](38_double_dqn/report.pdf)) ([journal](38_double_dqn/JOURNAL.md))
- [ ] 39 [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (2015) — `39_gae/` ([report](39_gae/report.pdf))

## I. Memory / graph / structured
- [x] 40 [Neural Turing Machines](https://arxiv.org/abs/1410.5401) (2014) — `40_neural_turing_machine/` ([report](40_neural_turing_machine/report.pdf)) ([journal](40_neural_turing_machine/JOURNAL.md)) *(Kaggle results in, seed 0 only; repeat copy not solved, see journal entry 5)*
- [x] 41 [Pointer Networks](https://arxiv.org/abs/1506.03134) (2015) — `41_pointer_networks/` ([report](41_pointer_networks/report.pdf))
- [x] 42 [Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) (2016) — `42_gcn/` ([report](42_gcn/report.pdf)) ([journal](42_gcn/JOURNAL.md))
- [ ] 43 [Graph Attention Networks](https://arxiv.org/abs/1710.10903) (2017) — `43_gat/` ([report](43_gat/report.pdf)) ([journal](43_gat/JOURNAL.md)) *(Kaggle, 10 seeds: Cora 82.66, Citeseer 71.65; see journal entry 7)*
- [x] 44 [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366) (2018) — `44_neural_ode/` ([report](44_neural_ode/report.pdf))

## J. Multimodal / speech / representation learning
- [ ] 45 [CLIP](https://arxiv.org/abs/2103.00020) (2021) — `45_clip/` ([report](45_clip/report.pdf)) ([journal](45_clip/JOURNAL.md)) *(1 seed, 700 steps; zero-shot 55 percent vs 10 percent chance, see journal)*
- [x] 46 [WaveNet](https://arxiv.org/abs/1609.03499) (2016) — `46_wavenet/` ([report](46_wavenet/report.pdf)) *(narrow: dilation claim only, 2 seeds, no listening test)*
- [ ] 47 [Tacotron 2](https://arxiv.org/abs/1712.05884) (2017) — `47_tacotron2/` ([report](47_tacotron2/report.pdf)) ([journal](47_tacotron2/JOURNAL.md)) *(attention alignment did NOT form: align_corr -0.13, val loss overfits; not a reproduction, see journal)*
- [ ] 48 [wav2vec 2.0](https://arxiv.org/abs/2006.11477) (2020) — `48_wav2vec2/` ([report](48_wav2vec2/report.pdf))
- [x] 49 [SimCLR](https://arxiv.org/abs/2002.05709) (2020) — `49_simclr/` ([report](49_simclr/report.pdf)) ([journal](49_simclr/JOURNAL.md)) *(long rerun 12-25: full 1200 steps, 2 seeds, see journal)*
- [ ] 50 [Masked Autoencoders (MAE)](https://arxiv.org/abs/2111.06377) (2021) — `50_mae/` ([report](50_mae/report.pdf)) ([journal](50_mae/JOURNAL.md)) *(long rerun 12-25: all 5 configs, 6 epochs each, see journal)*

## Rules
- Each folder holds one paper's from-scratch implementation + a short note on what broke/what the paper glossed over.
- No pulling in a library that already implements the thing you're building (e.g. no `torch.nn.MultiheadAttention` inside `18_transformer/`). Framework for tensors/autograd is fine; the mechanism itself is not.
- Check a box in this README when a folder's implementation runs and the note is written.

## Hardware

Pure NumPy, no deep-learning framework. Development on an Apple M5 MacBook Air, longer runs on Kaggle CPU kernels. Timings quoted in a journal or report are specific to the machine named there.
