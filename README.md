# Attention runs ahead of the eyes: rapid invisible frequency tagging during natural reading

Does covert attention to the next word rise before the eyes move to it, and is
that rise tied to the eye movement itself? This repository reanalyses an open
MEG + eye-tracking dataset in which the target word of each sentence flickered
invisibly at 60 Hz while people read naturally (Pan, Frisson, Federmeier &
Jensen, 2024). The 60 Hz tagging response gives a continuous, time-resolved
measure of how much the visual system processes that word, before, during
and after it is fixated.

**Summary**

- **Replication.** A Python reimplementation of the published MATLAB/FieldTrip
  pipeline reproduces the original result: tagging sensors in 29 of 34
  participants (7.7 ± 4.2 sensors; published 7.9 ± 4.5), and a weaker
  tagging response to semantically incongruent upcoming words,
  t(28) = −2.91, p = .007, d<sub>z</sub> = −0.54.
- **Attention runs ahead of the eyes.** In the 150 ms before a saccade, the
  tagging response to the target is about 2.5 times stronger when it is the
  next word than when it is the previous word, at similar distance from
  fixation: coherence 0.043 vs 0.017, t(29) = 4.14, p = .0003.
- **Anchored to landing, not to the next saccade.** A cross-validated test of
  which clock predicts the tagging response, time since the eyes landed or time
  until they next move, favours the landing clock early in the fixation and
  neither clock later on (dR² from −0.011, p = .03, at 80 ms to −0.003,
  p = .69, at 140 ms after landing). There is no detectable presaccadic shift
  of attention to the next word: at the main setting, the 95% confidence
  interval for a saccade-clock advantage is −0.020 to +0.006.

<p align="center">
  <img src="figures/fig1_ahead_of_the_eyes.png" width="100%">
</p>

**Figure 1. Attention goes where the eyes are heading.** The brain's response
to the invisibly flickering target word in the last ~140 ms before the eyes
move. When the target is the next word (blue), the response is two to three
times stronger than when it is the word just left behind (orange), and it
keeps rising until the eyes move. Right: each participant's average.

<p align="center">
  <img src="figures/fig2_which_clock.png" width="80%">
</p>

**Figure 2. What sets the timing?** For each participant, a cross-validated
test of which "clock" better predicts the response to the next word: time
since the eyes landed (below zero) or time left until they move (above zero).
The analysis skips the first 80–140 ms after landing, when the brain is still
reacting to the target appearing closer. Early on, the landing clock wins;
later, neither does. Nothing favours the eye-movement clock.

<p align="center">
  <img src="figures/fig0_replication.png" width="75%">
</p>

**Figure 0. Replication of Pan et al.** 60 Hz coherence at fixations on the
word before the target, for congruent and incongruent targets. Right: each
line is one participant (0 ms to the participant's shortest fixation).

## Question

Attention samples the visual world in rhythmic cycles. With two locations to
monitor, detection fluctuates at about 4 Hz at each, in antiphase (Landau &
Fries, 2012), consistent with a single ~8 Hz sampler shared between
locations (Re, Inbar, Richter & Landau, 2019). The rhythmic theory of
attention (Fiebelkorn & Kastner, 2019) links these cycles to exploration:
theta rhythms alternately favour sampling the current location and shifting
to the next one, the motor side of which is the saccade.

Natural reading is an exploration behaviour with its own rhythm: a saccade
every 200–250 ms. Rapid invisible frequency tagging (RIFT) can follow
attention to the upcoming word continuously, without any task beyond
reading. This makes it possible to ask whether the shift of attention to the
next location within each sampling cycle is tied to the eye movement, or
unfolds on its own schedule from the moment the eyes land.

## Data

Pan, Frisson, Federmeier & Jensen (2024), *Early parafoveal semantic
integration in natural reading*, eLife. 34 participants read 277 sentences
(160 experimental, 117 fillers) silently while MEG (MEGIN, 306 channels) and
eye movements were recorded. The target word in experimental sentences
flickered at 60 Hz; a photodiode (MISC004) recorded the flicker.

- Pre-processed epochs: figshare, doi:10.6084/m9.figshare.21206990.v4
  (FieldTrip structures, −0.5 to 0.5 s around fixation onset on the
  pre-target, target and post-target words, plus a 1 s no-flicker baseline
  before each sentence)
- Original analysis code: github.com/yalipan666/Semantic (sensor list
  `OccipSens_full.mat` and `TaggingResponse_Coh_sv.m` were used to match the
  replication to the published method)

Note that the participant code is not unique: three sessions share the code
`b4bb`. Participants are identified here by the full file prefix
(`date_code`).

## Pipeline

| Script | What it does | Output |
|---|---|---|
| `01_replicate_pan2023.py` | Replicates the published analysis step by step: photodiode cleaning; sensor selection by Fisher-z coherence permutation test (pre-target vs baseline, 52 occipital gradiometers, p < .01); incongruent vs congruent coherence over 0 ms to the shortest fixation; exclusion rules; quality report per participant. | Figure 0, `group_stats.txt`, `qc_subjects.csv`, `poor_subjects.txt` |
| `02_saccade_locking.py` | Pre-target fixations followed by a saccade to the target, split into short and long. Coherence computed only within the current fixation, aligned to fixation onset and to the next saccade. Target ahead vs behind before the saccade. | first-version figure, `group_stats.txt` |
| `03_alignment_checks.py` | The clock test (below), its sensitivity to analysis choices, a shuffle null for script 02's alignment index, robustness without weakly tagged participants, and Figure S1. | `summary.txt`, `fig2_clean.png` |
| `04_collect_outputs.py` | Copies figures and result files from `derivatives/` into the repository. | `figures/`, `results/` |
| `05_readme_figures.py` | Draws Figures 1 and 2 from the saved results, without rerunning any analysis. | `figures/fig1_*.png`, `figures/fig2_which_clock.png` |

Shared code is in `src/riftlib/`: loading (`io.py`), coherence and the
FieldTrip-equivalent statistics (`coherence.py`), sensor sets
(`sensors.py`), and the fixation/saccade analyses (`saccade.py`).

## Methods and decisions

**Coherence.** As in the original study: photodiode z-scored per trial,
4th-order zero-phase Butterworth band-pass at 55–65 Hz, Hilbert transform,
magnitude-squared coherence between each sensor and the photodiode across
trials at each time point.

**Sensor selection without bias toward a condition.** For the new analyses,
sensors are selected by comparing *all* first-pass word fixations (pre-target,
target and post-target pooled) with the no-flicker baseline. Selecting on
pre-target fixations, as the replication does, would favour the pre-target
condition in later comparisons with post-target fixations. Pooled selection
finds tagging sensors in 30 of 34 participants.

**Only the current fixation.** Samples before fixation onset and after the
next saccade are excluded, trial by trial. Within a fixation the eyes are
still, so changes in the tagging response reflect processing of the target,
not its position on the retina. Because each time point then has its own
number of contributing trials, coherence is bias-corrected per time point,
(N·coh − 1)/(N − 1).

**The landing response.** When the eyes land on the pre-target word, the
target jumps from two words to one word away. The visual response to that
change unfolds over the following ~100 ms and is locked to fixation onset
by definition, so the timing tests start after it (skip of 80–140 ms after
fixation onset; main analysis 120 ms).

**The clock test.** For every sample from the skip to the next saccade, a
single-trial tagging response is computed: the MEG–photodiode phase
difference projected onto each sensor's mean phase difference (a phase
consistency measure whose trial average behaves like coherence). Under
5-fold cross-validation over trials, the mean response per 10 ms bin is
learned on training trials either as a function of time since fixation onset
or of time until the next saccade, and used to predict held-out trials.
dR² = (SSE<sub>fixation clock</sub> − SSE<sub>saccade clock</sub>) / SST is
positive when the saccade clock predicts better.

Validation on synthetic data with a landing response (15 participants each):

| Ground truth | dR², skip 120 ms | Participants > 0 |
|---|---|---|
| Rise locked to the saccade | +0.124 | 15 of 15 |
| Rise locked to fixation onset | −0.124 | 0 of 15 |
| No rise | −0.004, p = .29 | 5 of 15 |
| Level difference between short and long fixations only | +0.007, p = .42 | 9 of 15 |

With an earlier start (80 ms), the tail of the landing response is still
present and is correctly detected as fixation-locked. Results are therefore
reported across start points: a presaccadic effect stays positive or grows
as the start moves later; the landing response gives negatives that shrink
toward zero.

The first test written for this question (script 02's alignment index:
spread between duration bins under each alignment, over shared time points)
was abandoned as the main test: after the landing response is skipped, short
and long fixations share only a few tens of milliseconds, and a constant
difference in tagging strength between bins counts as misalignment. It is
kept for transparency, with a within-participant shuffle null, in script 03.

## Results

### Replication (script 01)

| | This reanalysis | Pan et al. |
|---|---|---|
| Participants with tagging sensors | 29 of 34 | 29 of 34 |
| Sensors per participant | 7.7 ± 4.2 | 7.9 ± 4.5 |
| Incongruent vs congruent (pre-target) | 0.036 vs 0.042, t(28) = −2.91, p = .007 | incongruent < congruent |

All five excluded participants show no tagging response (best-sensor
coherence 1.8–3.4 times the no-flicker baseline). One included participant is
weakly tagged (ratio 2.8) and three were tagged on a single sensor.

### Attention ahead of the eyes (script 02)

In the 150 ms before the saccade, coherence with the target is 0.043 when it
is the next word and 0.017 when it is the previous word, t(29) = 4.14,
p = .0003 (30 participants). The gap opens and grows toward the saccade
(Figure 1).

### Tied to the saccade or to fixation onset? (script 03)

Clock test, 30 participants (dR² > 0: time until the next saccade predicts
the tagging response better than time since landing):

| Start after landing | dR², 10 ms bins | > 0 | p | dR², 20 ms bins | p |
|---|---|---|---|---|---|
| 80 ms | −0.011 | 9 of 30 | .03 | −0.015 | .005 |
| 100 ms | −0.010 | 10 of 30 | .07 | −0.016 | .010 |
| **120 ms (main)** | **−0.007** | **13 of 30** | **.28** | −0.015 | .055 |
| 140 ms | −0.003 | 16 of 30 | .69 | −0.009 | .33 |

The values are negative at every start point and shrink toward zero as the
start moves later: the pattern expected from the landing response fading
out, not from a presaccadic shift (which would be positive and stay positive;
see the validation table above). Without the three participants tagged on
≤ 2 sensors, the main result is unchanged (−0.011, 10 of 27 > 0, p = .08).

Script 02's alignment index points the same way: −1.03 (9 of 30 > 0,
p = .017), and −0.83 beyond each participant's own shuffle null (p = .051;
without weakly tagged participants −1.20, p = .004). It is reported as
supporting evidence only, because it also counts differences in overall
tagging strength between short and long fixations as misalignment.

Participants differ: some are clearly landing-locked (for example
20210702_b4bb, dR² −0.09), a few lean toward the saccade clock (for example
20210910_b4bb, +0.04). With about 90 trials per participant, these
individual estimates are not interpreted further.

The averaged time courses behind the test:

<p align="center">
  <img src="figures/fig2_clean.png" width="100%">
</p>

**Figure S1.** Response to the next word during the fixation before it,
using only samples from the current fixation. **A**, aligned to landing, for
short and long fixations. **B**, the same data aligned to the next eye
movement. **C**, next vs previous word (as Figure 1). Each curve is drawn only
while at least 90% of its fixations are still in progress (and at least 80%
of participants contribute), so curves stop at about the shortest tenth of
fixations, before the average fixation length (dotted lines). If the eye
movement set the timing, the curves would overlap in B and fan out in A;
they do not overlap better in B.

**Interpretation.** In natural reading, attention to the upcoming word builds
up across the fixation, but its time course is set by when the eyes landed
rather than by when they will next move. Within this dataset's sensitivity,
the sampling cycle appears anchored to the sensory event that starts it, not
to the motor event that ends it.

## Limitations

- **Epoch length.** Epochs are ±0.5 s around fixation onset, so rhythms in
  the brain signal itself cannot be resolved; the analysis is framed within
  one fixation–saccade cycle, not as theta oscillations.
- **Word length.** Longer pre-target words probably lengthen fixations and
  move the target further from fixation. Word lengths are not in the shared
  trial information; they could be recovered from the sentence lists in the
  original code.
- **Saccade-related MEG activity.** Saccades produce brief broadband activity
  in MEG. It is not phase-locked to the flicker, so it adds noise rather than
  coherence, and the post-target condition (same eye movements, target behind)
  controls for it.
- **Weak tagging in some participants.** Three participants were tagged on a
  single sensor; results are reported with and without participants tagged on
  ≤ 2 sensors.
- **Sensor-selection statistic.** The baseline photodiode carries no flicker,
  so baseline and reading trials are not fully exchangeable in the
  permutation test. In simulations with no signal this gives about 2% false
  positives at α = .01 instead of 1%. This is part of the published method
  and is kept for the replication.

- **Sensitivity of the clock test.** It relies on natural variation in
  fixation duration and on about 90 pre-target fixations per participant,
  with a weak signal (coherence about 0.03–0.07). A small saccade-locked
  component on top of the landing-locked build-up cannot be ruled out
  (upper 95% bound: dR² +0.006).

## Next steps

The design separates the two clocks only through natural variation in
fixation duration, and finds the landing clock. Experiments that control the
eye movement would give a causal test:

1. **Manipulate saccade timing.** A gaze-contingent go signal that delays the
   next saccade by a variable amount, while the upcoming word is tagged. If
   the attention shift is tied to the saccade, the tagging rise should move
   with the delay.
2. **Tag the current and the next word at once** (two frequencies). Rhythmic
   sampling predicts alternation between the two: the response to one should
   rise as the other falls, within each fixation.
3. **Covert vs overt.** The same tagged display with the eyes held still,
   to compare the covert sampling rhythm with the rhythm imposed by saccades.
4. **EEG.** RIFT can be measured with EEG on high-refresh displays, which
   would make these paradigms easier to run at scale.

## Reproduce

Requires Python 3.12 (3.15 lacks prebuilt `h5py` wheels on macOS). Works on
macOS, Linux and Windows.

1. Create an environment and install the package with its dependencies:
   ```bash
   python -m venv .venv              # or: uv venv --python 3.12
   source .venv/bin/activate         # Windows: .venv\Scripts\activate
   pip install -e .
   ```
2. Copy `config.example.yaml` to `config.yaml` and set `paths.raw` to the
   folder with the epoch files.
3. Run the analyses in order:
   ```bash
   python scripts/01_replicate_pan2023.py
   python scripts/02_saccade_locking.py
   python scripts/03_alignment_checks.py
   python scripts/04_collect_outputs.py    # copies figures and results into the repo
   python scripts/05_readme_figures.py     # draws Figures 1 and 2 from the saved results
   ```

For a quick test on one participant, add `--subjects b4be --n-perm 500` to
scripts 01–03. Each script's defaults can be overridden in `config.yaml`
under `replication:`, `saccade_locking:` or `alignment_checks:`. After
changing only the look of Figure S1, `python scripts/03_alignment_checks.py
--figure-only` redraws it without rerunning the analysis.

Group statistics and per-participant values behind every number in this
README are in `results/`; the figures are in `figures/`.

```
config.example.yaml    paths and analysis settings
pyproject.toml         package and dependencies
scripts/               01 replication, 02 saccade locking, 03 checks,
                       04 collect outputs, 05 README figures
src/riftlib/           io, coherence, sensors, saccade
figures/               figures used in this README
results/               group statistics and per-participant values
derivatives/           all outputs (not tracked)
```

## References

- Fiebelkorn, I. C., & Kastner, S. (2019). A rhythmic theory of attention. *Trends in Cognitive Sciences*, 23(2), 87–101.
- Landau, A. N., & Fries, P. (2012). Attention samples stimuli rhythmically. *Current Biology*, 22(11), 1000–1004.
- Landau, A. N., Schreyer, H. M., van Pelt, S., & Fries, P. (2015). Distributed attention is implemented through theta-rhythmic gamma modulation. *Current Biology*, 25(17), 2332–2337.
- Pan, Y., Frisson, S., Federmeier, K. D., & Jensen, O. (2024). Early parafoveal semantic integration in natural reading. *eLife*.
- Re, D., Inbar, M., Richter, C. G., & Landau, A. N. (2019). Feature-based attention samples stimuli rhythmically. *Current Biology*, 29(4), 693–699.
