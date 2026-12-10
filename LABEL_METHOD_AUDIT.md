# Literature labeling audit and training contract

Latest [common-observation pilot](COMMON_ONSET_JUDGE_PILOT.md) caches all45,915 training windows without reading MIDI/labelNPZ or changing original literature-label SFT. It aligns the frozen audio observation on real and64 reference continuations. Zero notification is not human silence; bass pitch,release,velocity remain unknown. Two causal onset judges improve heldout conditional NLL but their ratio still fails bass-removal controls; no reward adoption or MusicGenRL.

The [real reference-policy pilot](EVENT_REFERENCE_PILOT.md) verifies16 zero-update MusicGen continuations and exposes a distinction between source musical-event labels and a deterministic observer's output law. Refractory periods,class support,unknown fields,window initialization and final unobservable bins must match when comparing data/reference densities. This does not impose detector caps on true musical events or make onset candidates human truth. Original literature labels and SFT4000 stay unchanged; no event reward is adopted.

The [partial-observation forecast pilot](PARTIAL_EVENT_FORECAST.md) implements exact marginalization for unknown groups/mark fields under an explicit independent marked-Poisson model, with history supplied only by lagged acoustics. Its512-step fit uses human-checked bass and captured drum onsets, not AMI bass negatives. Source timing/ghost-note limits, unobserved releases and bass velocity remain explicit. Both raw and selected event rewards fail fixed-seed removal controls; the completed literature-label SFT is unchanged and the reward remains unadopted.

## Latest source-completeness finding

The later [bass coverage and mixed-observer audit](BASS_MIX_OBSERVER.md) examines all136 training/validation bass takes. At one native128ms frame per second,39.84%/40.28% of high-correlation train/validation frames overlap no MIDI gate. This is not human note recall, but it demonstrates that readable, nonempty AMT files must not be assumed complete. Raw note-on versus paired-note counts match across181 MIDI files; no note-pairing omission was found. Prior density checks did not address this coverage failure mode.

In frozen v4 exports, `rhythm_annotation_available` means both files exist and parse, **not complete acoustic annotation**. `observed` refers to stored MIDI onsets, not confirmed physical absence in other bins. The causal Desain/CWT/PIPPET implementation tests remain valid; their input quality is a distinct question. Historical v4 labels and the completed4000-step audio SFT stay unchanged, with base CE on all audio targets.

Future event-judge supervision must distinguish positive AMT observations from unknown missing events, preserve source/field provenance, and avoid treating missing bass as true silence. Simply masking a bass loss inside the current coupled grammar would not prove correct marginalization of missing event counts or histories. The new human-reference/mixed-audio onset observer improves observation but does not automatically promote its predictions to ground truth or supply velocity/releases. Full eventRL remains unadopted.

## What was wrong with the pilot

The original `label_data.py` supplied useful event fields and annotated metrical divisions, but its expectancy was one seed-only Gaussian extrapolation, based on consecutive IOIs. It did not update after continuation events, did not implement the published CWT model, and was not consumed by the MusicGen pilot trainer. Its attribution was an interval-heuristic contribution, not model attention. That run is an audio-SFT control, not evidence of training the proposed literature labels.

## Version `literature-rhythm-v4`

| Label | Literature basis | Implemented computation | Explicit task adaptation |
|---|---|---|---|
| Basic expectancy and attribution | Desain, 1992, doi:10.2307/40285564; author's 1991 thesis, chapter draft equations 1–5 | Ratio Gaussian peaks at 1/4,1/3,1/2,1,2,3,4; sum all implicit pairs among recent onset groups; normalize each interval's contribution at a candidate future onset | Context capped at 12 onset groups and interval .02–4 s. The article specifies a family C(R,S),D(R,S), not universal fitted constants. We choose C=exp(-log2(S)^2/2)/max(R,1/R), D=1/(2(.12R)^2), S=(A+B)/.6. These constants are not listener ratings or a claimed exact numerical reproduction. Top four interval contributions plus residual mass sum to one. |
| Division / microtiming / tempo | Metrical subdivision as project supervision; source bar annotations | Interpolate each annotated bar using its catalog numerator/denominator; label downbeat, denominator-unit beat, eighth, triplet, sixteenth, off-grid; retain original signed seconds offset; quarter-note BPM from notated pulse | This is chart-derived ground truth, not Desain's inferred meter. Arbitrary one-second window starts replace the old downbeat-aligned extraction. Full-chart values are never policy input. |
| CWT seed structure | Smith & Honing 2008b, doi:10.1080/17459730802305336, equations 1,4,6; 2008a pp.360–361, ridge presence and tempo preference | Isolated five-second onset impulse train at 200 Hz; Morlet angular omega0=6.2; 16 voices/octave; scale maxima normalized across scales/time-column; ridge presence; split Gaussian tempo preference around .72 s with a one-octave standard deviation below .72 s and a two-octave standard deviation above it | Use 2008b's angular kernel convention explicitly. The conference paper prints a different omega convention, so this is a documented combination, not an exact duplicate of all conference figures. Restrict candidate tactus to .25–1.2 s for task initialization. No target onsets enter the CWT. |
| Dynamic next-event timing | Cannon 2021, *Expectancy-based rhythmic entrainment as continuous Bayesian inference*, doi:10.1371/journal.pcbi.1009025, PIPPET equations 2–3 and author's implementation | Propagate posterior phase and uncertainty between events, update at new onset groups, include absence-of-event corrections; output pre-observation hazard and a 20 ms bin probability | Estimate a periodic Gaussian expectation template from the five-second seed only; 12 phase bins allow binary/triplet patterns; use deterministic 1 ms Euler integration, sigma_phi=.02; quantize observation forward, never backward. p=1-exp(-Lambda*.02) uses a local constant-hazard approximation. This is PIPPET, not PATIPPET or a joint pitch/instrument model. |

Sources: [Desain author thesis](https://openaccess.city.ac.uk/id/eprint/28495/), [Smith & Honing 2008a](https://pure.uva.nl/ws/files/4349178/62444_297302.pdf), [Smith & Honing 2008b](https://www.math.ucdavis.edu/~saito/data/synchrosqueezing/smith-honing_tf-cwt-musical-rhythm.pdf), [Cannon paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8216548/), [author PIPPET code](https://github.com/joncannon/PIPPET).

Large & Kolen (1994) remains a supporting reference for entrainment, not an implemented labeler. The Rhythmicon reference remains historical context, not a training algorithm.

## Corpus contract

Enumerate all 76 catalog compositions, both protocols and preferred/alternate takes. First freeze the official composition-level splits (60 training, 8 validation, 8 test), checking normalized composition titles across protocols. Then create every complete 15-second window starting at 0,1,2,... seconds. Adjacent windows overlap by fourteen seconds and are correlated; none may cross a split. Window manifests reference FLAC sample offsets so overlapping audio is not duplicated as PCM files.

Async drums use captured MIDI. Bass and sync drum MIDI use corpus automatic transcriptions; these are noisy labels, not hand-verified truth. Sync drum audio uses the corpus debleeded stems. Missing MIDI is explicitly recorded and masks rhythm weighting; it does not remove otherwise usable audio or imply silence. Retain note pitch/instrument, onset, boundary-clipped duration, velocity, division, signed microtiming, quarter BPM and provenance. Preserve notes beginning before a window as source carry-in rather than inventing a new onset.

## Causal contract

CWT/template construction receives only onsets strictly before five seconds. At a continuation time t, dynamic state and Desain attribution may use only realized onset groups strictly before t. An event exactly at the prediction boundary is a target, not prior context. Onsets in the same 1 ms observation interval are treated as one timing observation; original note times and marks are retained separately. Future bar/tempo labels, target outcomes and note tails are supervision only. Prefix audio is read, resampled and encoded independently; resampling the full fifteen seconds and clipping afterwards would leak through the resampling filter and is forbidden.

Synthetic tests check closed-form Gaussian updating, future-event invariance, exact-boundary exclusion, history-dependent updates, normalized interval attribution and one-second window bounds. A real-data audit repeats future-event removal on twelve sampled windows before training is allowed. These checks establish computational causality, not psychological validity or transcription accuracy.

## How labels actually affect this training

`train_musicgen_full.py` reads each example's versioned NPZ label file and uses `codec_loss_weight` on the 4×500 continuation targets. Every token retains a nonzero base CE weight; onset frames receive a bounded task-specific emphasis based on online timing surprise proxy (1 minus predicted bin probability), the top-four interval contribution share and division microtiming. This weighting rule is our experiment, not a training objective claimed by the cited cognitive papers. A gradient test verifies that changing weights changes actual trainable gradients, while seed positions remain excluded.

The original model with adapters disabled supplies an exact codec-distribution reference KL on the same contexts. The objective is weighted continuation CE + .1 reference KL, rank-8 LoRA, lr 1e-5, BF16, native dropout zero and adapter dropout .05. The target is 4,000 optimizer updates, a GPU-verified microbatch of eight and accumulation one (raised only if required to cover a full corpus pass). Validation checks all eight independent validation compositions, reporting paired per-composition NLL against the original. A candidate is eligible only if none of these composition means increases; original-equivalent step zero remains a fallback. Audio listening is still required before activation. Test data is excluded from tuning and checkpoint selection.

This stage is **label-weighted SFT**, not RL. A genuine musical-event RL stage still needs calibrated timing/mark judgments, on-policy samples and matching action probabilities. Neither a timing label nor a codec token is automatically a complete musical event.

The NPZ additionally stores observed-bin information content in nats: minus log(p) for an onset and minus log(1-p) for no onset. This is distinct from the bounded surprise proxy used in loss weighting. It includes silence observations, so it is not a variable-length sum that rewards ending early. It remains an uncalibrated timing-model diagnostic, not a complete musical reward.

## Empirical timing-probability diagnostic

A frozen selection of 102 windows from 34 training compositions was replayed with `training/audit_expectancy_predictions.py`. Composition-macro NLL per 20 ms bin was 0.357510 for raw PIPPET, 0.355391 for a seed-only occupancy-rate baseline and 0.327939 for an online occupancy-rate baseline. The online baseline uses only seed counts and strictly previous bins, with Jeffreys smoothing; it does not observe its own target bin. Brier scores were 0.095325 / 0.095103 / 0.091429 respectively.

This is a partial-training diagnostic against noisy MIDI, not held-out evidence or human expectancy ratings. It does not demonstrate a forecasting advantage for raw PIPPET, and its probabilities are not approved as a complete event reward. The bounded SFT weighting remains an explicit experimental design; this diagnostic changes neither source labels nor the current 4,000-step recipe. Full train/validation diagnostics and calibrated joint timing/mark evaluation remain necessary before event RL. Test results are excluded from this audit. Saved selection IDs and source/manifest hashes make the comparison replayable.

## Full-corpus numerical correction

The first full-label attempt failed explicitly at `01-a_sunday_kind_of_love-preferred-000599` (188 distinct onsets): 200 Hz Euler integration required 246 variance clamps. The same window at 1,000, 2,000 and 4,000 Hz required zero clamps. Mean / maximum predicted-bin-probability differences were 0.0001703 / 0.0010472 for 1,000 versus 2,000 Hz, and 0.00006389 / 0.0002742 for 2,000 versus 4,000 Hz. Version v3 fixes internal integration at 1,000 Hz, retains 50 Hz outputs and rejects any variance clamp. The first attempt and its partial labels are preserved separately; all labels are regenerated under the new source hash. No difficult windows are dropped.

## Undefined-attribution correction (v4)

With no eligible interval contribution, v3 left both attribution weights and residual at zero. The downstream expression `1 - residual` incorrectly interpreted this as full attribution confidence. Version v4 stores residual mass one in this case and computes the loss emphasis directly from the sum of the four stored contributions. The raw Desain curve may underflow when cast to float32 while normalized contributions remain nonzero, so migration detects absence from the contribution weights, not from `desain_raw == 0`.

All complete v3 labels, manifests and exact hash-verified source are retained in `archived-labels-v3-confidence`. Migration copies observations, CWT and PIPPET fields unchanged, recomputes the residual and loss weights, and updates version/source hashes. It must compare migrated fields with fresh actual-data exports and repeat the twelve-window future-invariance audit before publishing the new `label_audit.json`. Both parent queues were held before any full-corpus optimizer updates; no v3 confidence error entered the formal model.

The actual v4 migration completed with 70 materially changed windows / 129 onset bins and maximum weight correction 0.1998003. Fifteen real windows matched fresh exports exactly across all NPZ fields; twelve causal-prefix comparisons passed. The first formal optimizer update occurred only after these gates and corrected-data GPU checks passed.

## Timing-only calibration experiment (not adopted)

The independent `training/calibrate_timing.py` experiment uses only the fixed training diagnostic selection (177 windows, 59 compositions) to fit an intercept, PIPPET-logit coefficient and causal online-rate-logit coefficient. The held-out diagnostic selection contains 24 windows / eight compositions, separately selected from MusicGen tuning windows. Validation macro timing NLL changed from online baseline 0.2790097229 to 0.2776909261, but four compositions regressed (5, 20, 60, 67). The fitted PIPPET coefficient was only 0.00609489085; this result does not establish a useful independent PIPPET contribution. The candidate failed its per-composition gate and is not used as an RL reward or to change any current SFT label. Test data were not loaded. Joint event marks and transcription still need independent validation.


## 力度监督的实际限制

逐文件审计确认，训练/验证的134个贝斯AMI文件、46个鼓AMI文件及47个FiloBass人工核验音符参考的velocity全部为100；采集鼓MIDI则包含125种velocity值。保留源字段不等于获得真实力度监督，人工核验音符也不自动验证所有数值属性。完整事件判断器不得把这些常数当作演奏力度真值。当前v4时间预期和音频SFT未改写，新鼓观察器没有使用velocity目标。已用现有FluidSynth实际渲染48个已知力度控制的贝斯事件，声音随控制改变，但真实录音迁移仍待验证。见 [VELOCITY_SUPERVISION_AUDIT.md](VELOCITY_SUPERVISION_AUDIT.md)。

## 后续发现：事件代理标注的声学可靠性仍待验证

完整4,000步SFT之后，联合事件序列化检查发现 `28-moonglow-preferred-000490` 的一个20ms格内有45个贝斯起音、36个释放，来自单个自动转录轨。随后对全部训练/验证270个MIDI文件（贝斯134个）做描述性密度审计，6个训练贝斯文件触发“至少8起音/20ms”的诊断规则；未读取测试MIDI。该规则没有自动删除或修正任何源数据/标签。当前Desain/CWT/PIPPET的实现与因果检查，不等于输入AMT标注已通过声学真值验证；SFT音频NLL通过也不能证明事件奖励可靠。现有SFT输入、标签与权重保持原样。判断器拟合和采用之前应完成独立事件提取与异常处理验证，见 [JOINT_EVENT_JUDGE.md](JOINT_EVENT_JUDGE.md)。
