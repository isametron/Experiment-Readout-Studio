# Peeking replay: ASOS experiments

**Question.** If a team had checked these experiments at every checkpoint and stopped at the first p < 0.05, how many calls would they have made that the full-length test does not support? What do sequential tests change?

**Data.** 354 series (treatment × metric) from 76 real experiments, each read once or twice a day as it ran (Liu et al., NeurIPS 2021). 42 further series could not be replayed:
- 34: variance not recorded (data capture issue noted in the ASOS datasheet)
- 8: cumulative user counts decrease between looks

## Findings

1. **Peeking makes 2.2 times as many calls as reading once.** Stopping at the first p < 0.05 declares 206 results; reading once at the end finds 93. 116 of the 206 peeking calls (56%) are not supported by the full-length read. Peeking calls also come very early: half are made in the first 15% of the run.
2. **A group sequential test (O'Brien-Fleming) allows early stopping with error control.** It declares 128 results, at a median of 50% of the run. 40 are not supported at the end, mostly from the data glitches and fading effects described below. In simulation (`tests/test_sequential.py`) it keeps false positives at 5% with 20 looks, against about 23% for peeking, and keeps nearly all of the fixed test's power.
3. **mSPRT (always-valid p-values) is the most cautious.** It declares 94 results at a median of 27% of the run. It needs no planned end date, but in simulation it detects far fewer real effects of the size the test was planned for.
4. **Single bad checkpoints trigger stops.** Some series jump by 5+ standard errors for one checkpoint and fall back at the next, which a cumulative statistic cannot do honestly; the datasheet names telemetry loss as a likely cause of such spikes. Requiring the boundary to hold for one more look cuts unsupported GST calls from 40 to 21 (and peeking calls from 206 to 160). This can only reject less often, so the 5% guarantee still holds.

## By method

| Method | Confirmation look | Results declared | Not supported at the end | Median stop (share of run) |
|---|---|---:|---:|---:|
| Naive peeking | no | 206 of 354 | 116 | 15% |
| GST (O'Brien-Fleming) | no | 128 of 354 | 40 | 50% |
| mSPRT | no | 94 of 354 | 33 | 27% |
| Single read at the end | n/a | 93 of 354 | 0 | 100% |
| Naive peeking | yes | 160 of 354 | 75 | 23% |
| GST (O'Brien-Fleming) | yes | 96 of 354 | 21 | 43% |
| mSPRT | yes | 92 of 354 | 32 | 28% |

## Recommendation

- Never stop on a fixed-horizon p-value read daily.
- When the end date and sample size are planned, use a group sequential test: early stops for big effects at almost no cost in power.
- When results must be watchable at any time with no plan, use always-valid inference (mSPRT) and accept lower power.
- On real pipelines, require the boundary to hold at one more checkpoint before acting.

## Caveats

- There is no ground truth. "Not supported at the end" is not the same as a false positive: some effects are real early and fade (novelty or primacy effects; the datasheet flags experiment 54a85a), which a sequential test correctly detects at the time.
- The last checkpoint is treated as the planned end, and information fractions use sample size.
- The intended traffic split is not published, so the sample ratio check is not applicable; some tests clearly used unequal splits by design.
- The mSPRT mixing variance is set to the squared MDE of the full-length test, following Johari et al. (2022, Sec. 5.4).
- All four metrics of each experiment are counted separately; they are correlated.